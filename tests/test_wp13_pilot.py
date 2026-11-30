"""End-to-end tests for the WP13 Stage 0 pilot CLI on a tiny Qwen3."""

from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np
import pytest

from llm_fear import (
    loading,
    main_pass,
    models,
    wp13_pilot,
    wp13_readers,
    wp13_readout,
)

_KEY = "qwen3-8b"
_TINY_FLAGS = (
    "--k-values",
    "-1",
    "2",
    "--random-k-values",
    "2",
    "--n-random",
    "1",
    "--band",
    "2",
    "3",
    "--ablation-start",
    "3",
    "--max-new-tokens",
    "3",
    "--batch-size",
    "64",
)


@pytest.fixture
def pilot_env(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, object]:
    from conftest import build_wp13_model, build_wp13_tokenizer
    from test_main_pass import _write_tiny_datasets

    (tmp_path / "inputs").mkdir()
    paths = _write_tiny_datasets(tmp_path / "inputs", n_core=34)
    model = build_wp13_model()
    tokenizer = build_wp13_tokenizer()
    recon = wp13_readers.reconstruct_readers(
        model, tokenizer, models.CHECKPOINTS[_KEY], paths, batch_size=64
    )
    _, items = main_pass.load_frozen_items(paths.frozen_stimuli)
    raw = np.zeros((1, len(items), 4), dtype=np.float32)
    index = {it.item_id: i for i, it in enumerate(items)}
    for row, item_id in enumerate(recon.core_item_ids):
        raw[0, index[item_id]] = (
            recon.core_proj_valsd[row] * recon.fear_val_sds
            + recon.fear_val_means
        )
    npz_path = tmp_path / "inputs" / "projections.npz"
    np.savez(
        npz_path,
        frozen_item_ids=np.asarray([it.item_id for it in items]),
        pos_fear_all_layers=raw,
        pos_fear_val_means=recon.fear_val_means[None, :],
        pos_fear_val_sds=recon.fear_val_sds[None, :],
    )
    summary_path = tmp_path / "inputs" / "summary.json"
    summary_path.write_text(
        json.dumps({"batch_size": 64, "num_layers": 4}), encoding="utf-8"
    )
    calls: list[dict[str, object]] = []
    events: list[str] = []

    def fake_guard() -> int | None:
        events.append("guard")
        return None

    def fake_load(
        checkpoint: models.Checkpoint,
        allow_download: bool,
        max_memory: dict[int | str, str],
    ) -> tuple[object, object]:
        events.append("load")
        calls.append(
            {
                "key": checkpoint.key,
                "allow_download": allow_download,
                "max_memory": dict(max_memory),
            }
        )
        return model, tokenizer

    monkeypatch.setattr(loading, "check_resource_guard", fake_guard)
    monkeypatch.setattr(loading, "load_checkpoint", fake_load)
    out_dir = tmp_path / "pilot"
    argv = [
        "--model",
        _KEY,
        "--out-dir",
        str(out_dir),
        "--allow-download",
        "--gpu-memory",
        "21GiB",
        "--cpu-memory",
        "40GiB",
        "--scenarios",
        str(paths.scenarios),
        "--frozen-stimuli",
        str(paths.frozen_stimuli),
        "--emobank",
        str(paths.emobank),
        "--projections",
        str(npz_path),
        "--frame-split",
        str(tmp_path / "wp13" / "frame_split.json"),
        *_TINY_FLAGS,
    ]
    return {
        "argv": argv,
        "out_dir": out_dir,
        "npz_path": npz_path,
        "summary_path": summary_path,
        "paths": paths,
        "calls": calls,
        "events": events,
        "split_path": tmp_path / "wp13" / "frame_split.json",
    }


def _corrupt_projections(npz_path: pathlib.Path) -> None:
    with np.load(npz_path) as npz:
        payload = {key: npz[key] for key in npz.files}
    noise = np.random.default_rng(0).standard_normal(
        payload["pos_fear_all_layers"].shape
    )
    payload["pos_fear_all_layers"] = (
        payload["pos_fear_all_layers"] + 50.0 * noise
    ).astype(np.float32)
    np.savez(npz_path, **payload)


_EXPECTED_CONDITIONS = [
    "baseline",
    "fear_k-1",
    "fear_k+2",
    "fear_ablate",
    "random0_k+2",
]


def test_pilot_cli_writes_all_outputs_on_tiny_model(
    pilot_env: dict[str, object],
) -> None:
    assert wp13_pilot.main(pilot_env["argv"]) == 0
    out_dir = pilot_env["out_dir"]

    assert pilot_env["calls"] == [
        {
            "key": _KEY,
            "allow_download": True,
            "max_memory": {0: "21GiB", "cpu": "40GiB"},
        }
    ]
    split = json.loads(pilot_env["split_path"].read_text(encoding="utf-8"))
    assert len(split["calibration"]) == 32 and len(split["test"]) == 2

    summary = json.loads((out_dir / "summary.json").read_text("utf-8"))
    assert summary["a0"]["passed"] is True
    assert summary["model"] == _KEY
    assert summary["config"]["band"] == [2, 3]
    assert summary["ablation_layers"] == [3, 4]
    assert list(summary["conditions"]) == _EXPECTED_CONDITIONS
    assert set(summary["recommended_k_max"]) == {"positive", "negative"}
    assert summary["precondition"]["sign"] in (-1, 0, 1)
    base = summary["conditions"]["baseline"]
    assert base["kl_vs_baseline"] == pytest.approx(0.0, abs=1e-9)
    assert base["gate_accuracy"] is not None
    assert summary["conditions"]["random0_k+2"]["gate_accuracy"] is None
    for name in ("fear_k-1", "fear_k+2", "fear_ablate"):
        assert summary["conditions"][name]["gate_n_prompts"] == 32 * 8
        assert summary["conditions"][name]["kl_vs_baseline"] > 0.0
    throughput = summary["throughput"]
    assert throughput["forward_prompts_per_second"] > 0
    assert throughput["generation_completions_per_second"] > 0
    assert "torch" in summary["stack"]
    assert set(summary["stages_completed"]) >= {"a0", "frame_split"}
    measurable = base["gate_accuracy"] >= 0.75
    assert summary["gate_measurable"] is measurable
    for row in summary["conditions"].values():
        assert "empty_rate" in row
        if not measurable:
            assert row["fluency"]["gate_ok"] is False
    config = json.loads((out_dir / "config.json").read_text("utf-8"))
    assert summary["config"] == config
    assert config["model"] == _KEY
    assert config["band"] == [2, 3]
    assert config["ablation_start"] == 3
    assert config["k_values"] == [-1.0, 2.0]
    assert config["random_k_values"] == [2.0]
    assert config["n_random"] == 1
    assert config["max_new_tokens"] == 3
    assert config["batch_size"] == 64
    assert config["a0_batch_size"] == 64
    assert config["gate_prompts_per_frame"] == 8
    assert config["seeds"] == {"frame_split": 13013, "random_directions": 13013}
    assert config["inputs"]["projections"] == str(pilot_env["npz_path"])
    npz_bytes = pilot_env["npz_path"].read_bytes()
    assert config["input_sha256"]["projections"] == (
        hashlib.sha256(npz_bytes).hexdigest()
    )
    assert set(config["input_sha256"]) == {
        "scenarios",
        "frozen_stimuli",
        "emobank",
        "projections",
        "main_pass_summary",
    }

    with np.load(out_dir / "readouts.npz") as npz:
        assert npz["readouts"].shape == (5, 128, 2)
        assert npz["ppl"].shape == (5, 128)
        assert list(npz["conditions"]) == _EXPECTED_CONDITIONS
        assert set(npz["cells"]) == {"S-D", "S-P", "O-D", "O-P"}
        assert set(npz["frame_ids"]) <= set(split["calibration"])
    lines = (out_dir / "completions.jsonl").read_text("utf-8").splitlines()
    assert len(lines) == 5 * 128
    first = json.loads(lines[0])
    assert {"condition", "item_id", "cell", "frame_id", "text"} <= set(first)
    loaded = wp13_readers.load_directions(out_dir / "directions.npz")
    assert loaded["fear_directions"].shape == (4, 32)
    assert loaded["valence_direction"].shape == (32,)


def test_pilot_cli_resumes_from_last_finished_stage(
    pilot_env: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_generate = wp13_readout.generate_completions
    calls = {"n": 0}

    def crash_on_third(*args: object, **kwargs: object) -> object:
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("simulated crash")
        return real_generate(*args, **kwargs)

    monkeypatch.setattr(wp13_readout, "generate_completions", crash_on_third)
    with pytest.raises(RuntimeError, match="simulated crash"):
        wp13_pilot.main(pilot_env["argv"])
    out_dir = pilot_env["out_dir"]
    assert not (out_dir / "summary.json").exists()

    calls["n"] = 100
    assert wp13_pilot.main(pilot_env["argv"]) == 0
    assert calls["n"] == 100 + len(_EXPECTED_CONDITIONS) - 2

    def must_not_run(*_: object, **__: object) -> object:
        raise AssertionError("finished stages must not rerun")

    monkeypatch.setattr(wp13_readout, "generate_completions", must_not_run)
    monkeypatch.setattr(wp13_readers, "reconstruct_readers", must_not_run)
    assert wp13_pilot.main(pilot_env["argv"]) == 0
    summary = json.loads((out_dir / "summary.json").read_text("utf-8"))
    assert list(summary["conditions"]) == _EXPECTED_CONDITIONS


def test_pilot_cli_stops_after_failed_a0(
    pilot_env: dict[str, object],
) -> None:
    _corrupt_projections(pilot_env["npz_path"])

    assert wp13_pilot.main(pilot_env["argv"]) == 2
    out_dir = pilot_env["out_dir"]
    summary = json.loads((out_dir / "summary.json").read_text("utf-8"))
    assert summary["a0"]["passed"] is False
    assert summary["conditions"] == {}
    assert summary["config"] == json.loads(
        (out_dir / "config.json").read_text("utf-8")
    )
    assert not (out_dir / "readouts.npz").exists()


def test_pilot_failed_a0_skips_the_emobank_valence_pass(
    pilot_env: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _corrupt_projections(pilot_env["npz_path"])
    seen: list[object] = []

    def record(*args: object, **kwargs: object) -> object:
        seen.append(args)
        raise AssertionError("EmoBank must not run after a failed A0")

    monkeypatch.setattr(main_pass, "fit_emobank_vad", record)

    assert wp13_pilot.main(pilot_env["argv"]) == 2
    assert seen == []


def _strict_json(path: pathlib.Path) -> object:
    def reject(constant: str) -> object:
        raise ValueError(f"non-finite JSON constant {constant}")

    return json.loads(path.read_text("utf-8"), parse_constant=reject)


def test_pilot_cli_refuses_rerun_with_different_config(
    pilot_env: dict[str, object],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert wp13_pilot.main(pilot_env["argv"]) == 0
    capsys.readouterr()

    with pytest.raises(SystemExit) as exc:
        wp13_pilot.main([*pilot_env["argv"], "--max-new-tokens", "2"])

    assert exc.value.code != 0
    assert "config.json" in capsys.readouterr().err
    assert len(pilot_env["calls"]) == 1


def test_pilot_cli_refuses_rerun_when_an_input_file_changes(
    pilot_env: dict[str, object],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert wp13_pilot.main(pilot_env["argv"]) == 0
    capsys.readouterr()
    emobank = pilot_env["paths"].emobank
    emobank.write_bytes(emobank.read_bytes() + b"\n")

    with pytest.raises(SystemExit) as exc:
        wp13_pilot.main(pilot_env["argv"])

    assert exc.value.code != 0
    assert "config.json" in capsys.readouterr().err
    assert len(pilot_env["calls"]) == 1


def test_pilot_cli_runs_resource_guard_before_loading_weights(
    pilot_env: dict[str, object],
) -> None:
    assert wp13_pilot.main(pilot_env["argv"]) == 0

    assert pilot_env["events"] == ["guard", "load"]


def test_pilot_cli_stops_when_resource_guard_refuses(
    pilot_env: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(loading, "check_resource_guard", lambda: 1)

    assert wp13_pilot.main(pilot_env["argv"]) == 1
    assert pilot_env["calls"] == []


def test_pilot_cli_recomputes_failed_a0_on_rerun(
    pilot_env: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(wp13_readers, "MIN_PEARSON_R", 2.0)
        assert wp13_pilot.main(pilot_env["argv"]) == 2

    assert wp13_pilot.main(pilot_env["argv"]) == 0
    summary = _strict_json(pilot_env["out_dir"] / "summary.json")
    assert summary["a0"]["passed"] is True


def test_pilot_cli_reconstructs_a0_with_main_pass_batch_size(
    pilot_env: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pilot_env["summary_path"].write_text(
        json.dumps({"batch_size": 16, "num_layers": 4}), encoding="utf-8"
    )
    real = wp13_readers.reconstruct_readers
    seen: list[int] = []

    def spy(*args: object, batch_size: int, **kwargs: object) -> object:
        seen.append(batch_size)
        return real(*args, batch_size=batch_size, **kwargs)

    monkeypatch.setattr(wp13_readers, "reconstruct_readers", spy)

    wp13_pilot.main([*pilot_env["argv"], "--batch-size", "8"])

    assert seen == [16]
    summary = _strict_json(pilot_env["out_dir"] / "summary.json")
    assert summary["config"]["a0_batch_size"] == 16
    assert summary["config"]["batch_size"] == 8


@pytest.mark.parametrize(
    ("flag", "values", "message"),
    [
        ("--k-values", ["0", "1"], "zero"),
        ("--k-values", ["1", "1.0000000001"], "duplicate"),
        ("--k-values", ["1", "1.0000001"], "duplicate"),
        ("--random-k-values", ["2", "0"], "zero"),
        ("--random-k-values", ["2", "2"], "duplicate"),
    ],
)
def test_pilot_cli_rejects_zero_and_duplicate_k_values(
    pilot_env: dict[str, object],
    capsys: pytest.CaptureFixture[str],
    flag: str,
    values: list[str],
    message: str,
) -> None:
    with pytest.raises(SystemExit) as exc:
        wp13_pilot.main([*pilot_env["argv"], flag, *values])

    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert pilot_env["calls"] == []


def test_pilot_resets_peak_gpu_memory_before_a0_and_each_condition(
    pilot_env: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    gpu = torch.device("cuda", 0)
    resets: list[torch.device] = []
    monkeypatch.setattr(loading, "cuda_device", lambda _model: gpu)
    monkeypatch.setattr(loading, "stack_info", lambda _gpu: {"torch": "x"})
    monkeypatch.setattr(loading, "peak_gpu_memory_gib", lambda _gpu: 1.0)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", resets.append)

    assert wp13_pilot.main(pilot_env["argv"]) == 0

    assert resets == [gpu] * (1 + len(_EXPECTED_CONDITIONS))


def test_recommended_k_max_stops_at_first_failing_level() -> None:
    def row(k: float, passed: bool) -> dict[str, object]:
        return {"name": f"fear_k{k:+g}", "k": k, "fluency": {"passed": passed}}

    rows = {
        r["name"]: r
        for r in (
            row(1, True),
            row(2, False),
            row(4, True),
            row(-1, False),
            row(-2, True),
        )
    }
    rows["random0_k+8"] = {
        "name": "random0_k+8",
        "k": 8,
        "fluency": {"passed": True},
    }

    assert wp13_pilot.recommended_k_max(rows) == {
        "positive": 1,
        "negative": None,
    }


def test_recommended_k_max_supports_custom_gate_key() -> None:
    def row(k: float, fluency: bool, degradation: bool) -> dict[str, object]:
        return {
            "name": f"fear_k{k:+g}",
            "k": k,
            "fluency": {"passed": fluency},
            "degradation": {"passed": degradation},
        }

    rows = {
        r["name"]: r
        for r in (
            row(1, False, True),
            row(2, False, True),
            row(4, False, False),
            row(8, False, True),
            row(-1, False, True),
            row(-2, False, False),
        )
    }
    rows["baseline"] = {
        "name": "baseline",
        "k": None,
        "fluency": {"passed": True},
        "degradation": {"passed": True},
    }
    rows["random0_k+8"] = {
        "name": "random0_k+8",
        "k": 8,
        "fluency": {"passed": True},
        "degradation": {"passed": True},
    }

    assert wp13_pilot.recommended_k_max(rows) == {
        "positive": None,
        "negative": None,
    }
    assert wp13_pilot.recommended_k_max(rows, gate_key="degradation") == {
        "positive": 2,
        "negative": -1,
    }


def test_pilot_cli_writes_strict_json_when_completions_are_empty(
    pilot_env: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_generate = wp13_readout.generate_completions
    calls = {"n": 0}

    def empty_after_baseline(*args: object, **kwargs: object) -> object:
        calls["n"] += 1
        completions = real_generate(*args, **kwargs)
        if calls["n"] == 1:
            return completions
        return [wp13_readout.Completion((), "") for _ in completions]

    monkeypatch.setattr(
        wp13_readout, "generate_completions", empty_after_baseline
    )

    assert wp13_pilot.main(pilot_env["argv"]) == 0

    out_dir = pilot_env["out_dir"]
    summary = _strict_json(out_dir / "summary.json")
    row = summary["conditions"]["fear_k+2"]
    assert row["empty_rate"] == 1.0
    assert row["fluency"]["empty_ok"] is False
    assert row["fluency"]["passed"] is False
    assert row["fluency"]["median_ppl_ratio"] is None
    assert row["median_ppl"] is None
    assert summary["recommended_k_max"] == {
        "positive": None,
        "negative": None,
    }
    for path in (out_dir / "stages").glob("*.json"):
        _strict_json(path)
    for line in (out_dir / "completions.jsonl").read_text("utf-8").splitlines():
        json.loads(line, parse_constant=pytest.fail)


@pytest.mark.parametrize(
    ("extra", "remove", "message"),
    [
        ((), "emobank", "emobank"),
        ((), "scenarios", "scenarios"),
        ((), "frozen_stimuli", "frozen"),
        ((), "projections", "projections"),
        ((), "summary", "summary.json"),
        (("--band", "4", "5"), None, "band"),
        (("--ablation-start", "5"), None, "ablation"),
    ],
)
def test_pilot_cli_validates_inputs_before_loading_weights(
    pilot_env: dict[str, object],
    capsys: pytest.CaptureFixture[str],
    extra: tuple[str, ...],
    remove: str | None,
    message: str,
) -> None:
    if remove == "summary":
        pilot_env["summary_path"].unlink()
    elif remove == "projections":
        pilot_env["npz_path"].unlink()
    elif remove is not None:
        getattr(pilot_env["paths"], remove).unlink()

    with pytest.raises(SystemExit) as exc:
        wp13_pilot.main([*pilot_env["argv"], *extra])

    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert pilot_env["calls"] == []
