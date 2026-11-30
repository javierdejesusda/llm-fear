"""Tests for the WP13 Stage 1 Pillar A runner (S12)."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np
import pytest

from llm_fear import (
    loading,
    main_pass,
    models,
    pilot_analysis,
    wp13_pilot,
    wp13_readers,
    wp13_readout,
    wp13_rescore,
    wp13_stage1,
)


def _strict_json(path: pathlib.Path) -> Any:
    def reject(constant: str) -> object:
        raise ValueError(f"non-finite JSON constant {constant}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def _write_s11_rescore(
    path: pathlib.Path,
    *,
    model_key: str = "qwen3-8b",
    k_max: dict[str, float | None] | None = None,
    gate_version: str | None = "s11",
) -> pathlib.Path:
    payload: dict[str, Any] = {
        "model": model_key,
        "recommended_k_max": (
            {"positive": 1.0, "negative": -1.0} if k_max is None else k_max
        ),
    }
    if gate_version is not None:
        payload["gate_version"] = gate_version
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def _stage1_assets(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    from conftest import build_wp13_model, build_wp13_tokenizer
    from test_main_pass import _write_tiny_datasets
    from test_wp13_rescore import _build_tiny_ref_gpt2

    root = tmp_path_factory.mktemp("wp13_stage1_assets")
    paths = _write_tiny_datasets(root, n_core=36)
    model = build_wp13_model()
    tokenizer = build_wp13_tokenizer()
    checkpoint = models.CHECKPOINTS["qwen3-8b"]
    recon = wp13_readers.reconstruct_readers(
        model,
        tokenizer,
        checkpoint,
        paths,
        batch_size=64,
        include_valence=False,
    )
    _, items = main_pass.load_frozen_items(paths.frozen_stimuli)
    raw = np.zeros((1, len(items), 4), dtype=np.float32)
    index = {it.item_id: i for i, it in enumerate(items)}
    for row, item_id in enumerate(recon.core_item_ids):
        raw[0, index[item_id]] = (
            recon.core_proj_valsd[row] * recon.fear_val_sds
            + recon.fear_val_means
        )
    npz_path = root / "projections.npz"
    np.savez(
        npz_path,
        frozen_item_ids=np.asarray([it.item_id for it in items]),
        pos_fear_all_layers=raw,
        pos_fear_val_means=recon.fear_val_means[None, :],
        pos_fear_val_sds=recon.fear_val_sds[None, :],
    )
    summary_path = root / "summary.json"
    summary_path.write_text(
        json.dumps({"batch_size": 64, "num_layers": 4}), encoding="utf-8"
    )
    ref_model, ref_tokenizer = _build_tiny_ref_gpt2()
    return {
        "paths": paths,
        "npz_path": npz_path,
        "summary_path": summary_path,
        "model": model,
        "tokenizer": tokenizer,
        "ref_model": ref_model,
        "ref_tokenizer": ref_tokenizer,
    }


@pytest.fixture
def stage1_env(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    _stage1_assets: dict[str, Any],
) -> dict[str, Any]:
    paths = _stage1_assets["paths"]
    model = _stage1_assets["model"]
    tokenizer = _stage1_assets["tokenizer"]
    ref_model = _stage1_assets["ref_model"]
    ref_tokenizer = _stage1_assets["ref_tokenizer"]
    inputs_dir = tmp_path / "inputs"
    inputs_dir.mkdir()
    npz_path = inputs_dir / "projections.npz"
    npz_path.write_bytes(_stage1_assets["npz_path"].read_bytes())
    summary_path = inputs_dir / "summary.json"
    summary_path.write_bytes(_stage1_assets["summary_path"].read_bytes())

    calls: list[dict[str, Any]] = []
    ref_calls: list[dict[str, Any]] = []

    def fake_guard() -> int | None:
        return None

    def fake_load(
        cp: models.Checkpoint,
        allow_download: bool,
        max_memory: dict[int | str, str],
    ) -> tuple[object, object]:
        calls.append(
            {
                "key": cp.key,
                "allow_download": allow_download,
                "max_memory": dict(max_memory),
            }
        )
        return model, tokenizer

    def fake_ref_load(
        model_id: str, *, allow_download: bool = False
    ) -> tuple[object, object, str]:
        ref_calls.append(
            {"model_id": model_id, "allow_download": allow_download}
        )
        return ref_model, ref_tokenizer, "refrev123"

    monkeypatch.setattr(loading, "check_resource_guard", fake_guard)
    monkeypatch.setattr(loading, "load_checkpoint", fake_load)
    monkeypatch.setattr(wp13_rescore, "load_reference_model", fake_ref_load)

    rescore_path = _write_s11_rescore(tmp_path / "inputs" / "rescore.json")
    out_dir = tmp_path / "stage1"
    split_path = tmp_path / "wp13" / "frame_split.json"
    base_argv = [
        "--out-dir",
        str(out_dir),
        "--scenarios",
        str(paths.scenarios),
        "--frozen-stimuli",
        str(paths.frozen_stimuli),
        "--emobank",
        str(paths.emobank),
        "--projections",
        str(npz_path),
        "--frame-split",
        str(split_path),
        "--band",
        "2",
        "3",
        "--ablation-start",
        "3",
        "--max-new-tokens",
        "3",
        "--batch-size",
        "64",
        "--ref-batch-size",
        "4",
        "--n-gen-random",
        "2",
        "--n-readout-random",
        "3",
        "--n-ablate-random",
        "2",
        "--n-samples",
        "2",
        "--kl-max-steps",
        "4",
    ]
    return {
        "base_argv": base_argv,
        "out_dir": out_dir,
        "npz_path": npz_path,
        "summary_path": summary_path,
        "rescore_path": rescore_path,
        "split_path": split_path,
        "paths": paths,
        "calls": calls,
        "ref_calls": ref_calls,
        "model": model,
        "tokenizer": tokenizer,
    }


def test_stage1_8b_end_to_end_writes_all_outputs_and_pillar_b_interface(
    stage1_env: dict[str, Any],
) -> None:
    argv = [
        "--model",
        "qwen3-8b",
        "--stage0-rescore",
        str(stage1_env["rescore_path"]),
        *stage1_env["base_argv"],
    ]
    assert wp13_stage1.main(argv) == 0

    out_dir: pathlib.Path = stage1_env["out_dir"]
    split = _strict_json(stage1_env["split_path"])
    assert len(split["calibration"]) == 32
    assert len(split["test"]) == 4

    kmax_doc = _strict_json(out_dir / "kmax.json")
    assert kmax_doc["model"] == "qwen3-8b"
    assert kmax_doc["source"] == "stage0_rescore"
    assert kmax_doc["k_max"] == {"positive": 1.0, "negative": -1.0}
    assert set(kmax_doc["precondition"]) == {
        "mean",
        "p",
        "n_frames",
        "passed",
        "confirmatory",
    }
    assert kmax_doc["precondition"]["n_frames"] == 32

    summary = _strict_json(out_dir / "summary.json")
    assert summary["model"] == "qwen3-8b"
    assert summary["a0"]["passed"] is True
    assert summary["k_max"] == {"positive": 1.0, "negative": -1.0}
    assert summary["n_calibration_frames"] == 32
    assert summary["n_test_frames"] == 4
    assert summary["band"] == [2, 3]
    assert summary["ablation_layers"] == [3, 4]
    assert set(summary["precondition"]) == {
        "mean",
        "p",
        "n_frames",
        "passed",
        "confirmatory",
    }
    assert summary["precondition"]["n_frames"] == 32
    assert summary["precondition"]["mean"] == kmax_doc["precondition"]["mean"]
    assert summary["precondition"]["p"] == kmax_doc["precondition"]["p"]
    assert set(summary["test_interaction_baseline"]) == {"mean", "sign"}
    assert (
        summary["test_interaction_baseline"]["mean"]
        == (summary["conditions"]["baseline"]["interaction_mean"])
    )

    # Parallel writer interface: summary["kl_matched"].
    kl_matched = summary["kl_matched"]
    expected_kl_names = {
        "random00_kl_k+1",
        "random01_kl_k+1",
        "random00_kl_k-1",
        "random01_kl_k-1",
    }
    assert set(kl_matched) == expected_kl_names
    for name, entry in kl_matched.items():
        assert set(entry) == {
            "random_index",
            "sign",
            "scale_per_layer",
            "achieved_kl",
            "target_kl",
            "within_tolerance",
        }
        assert isinstance(entry["within_tolerance"], bool)
        assert entry["within_tolerance"] is (
            abs(entry["achieved_kl"] - entry["target_kl"])
            <= 0.10 * entry["target_kl"]
        )
        assert entry["random_index"] in (0, 1)
        assert entry["sign"] in (-1, 1)
        assert len(entry["scale_per_layer"]) == 2
        if entry["sign"] > 0:
            assert all(s >= 0.0 for s in entry["scale_per_layer"])
        else:
            assert all(s <= 0.0 for s in entry["scale_per_layer"])
        assert name in summary["conditions"]

    # Step 3 conditions: 1 baseline + 4 fear + 1 fear_ablate + 15 controls +
    # 4 norm-matched random + 4 KL-matched random = 29.
    # Step 4 conditions: 6 ro_random + 2 ro_ablate = 8.
    assert summary["condition_counts"]["generated"] == 29
    assert summary["condition_counts"]["readout_only"] == 8
    assert summary["condition_counts"]["sampled"] == 8
    assert len(summary["conditions"]) == 37

    gated_names = {
        "baseline",
        "fear_k+1",
        "fear_k+0.5",
        "fear_k-1",
        "fear_k-0.5",
        "fear_ablate",
        "anger_k+1",
        "anger_k-1",
        "anger_orth_k+1",
        "anger_orth_k-1",
        "anger_ablate",
        "sadness_k+1",
        "sadness_k-1",
        "sadness_orth_k+1",
        "sadness_orth_k-1",
        "sadness_ablate",
        "valence_k+1",
        "valence_k-1",
        "valence_orth_k+1",
        "valence_orth_k-1",
        "valence_ablate",
    }
    for name, row in summary["conditions"].items():
        if name in gated_names:
            assert row["gate_accuracy"] is not None
            assert row["gate_n_prompts"] == 4 * 8
        else:
            assert row["gate_accuracy"] is None
        if row["has_generation"]:
            assert row["degradation"] is not None
            assert "degenerate_rate" in row
            assert "median_ref_ppl_ratio" in row
        else:
            assert row["n_completions"] == 0
            assert row["degradation"] is None

    # Step 5 sampled conditions: baseline, fear_k+1, fear_k-1, fear_ablate x 2.
    assert set(summary["sampled_conditions"]) == {
        f"{base}_t0.7_s{s}"
        for base in ("baseline", "fear_k+1", "fear_k-1", "fear_ablate")
        for s in (0, 1)
    }
    for srow in summary["sampled_conditions"].values():
        assert srow["temperature"] == pytest.approx(0.7)
        assert srow["degradation"] is not None
        assert srow["n_completions"] == 16

    # Parallel writer interface: directions.npz keys, dtypes, orthogonality.
    dirs = wp13_readers.load_directions(out_dir / "directions.npz")
    required_dir_keys = {
        "primary_layer",
        "fear_directions",
        "fear_val_means",
        "fear_val_sds",
        "emotion_names",
        "emotion_directions",
        "emotion_val_means",
        "emotion_val_sds",
        "valence_direction",
        "anger_directions",
        "anger_val_means",
        "anger_orth_directions",
        "sadness_directions",
        "sadness_val_means",
        "sadness_orth_directions",
        "valence_directions",
        "valence_val_means",
        "valence_val_sds",
        "valence_orth_directions",
        "random_gen_directions",
        "random_readout_directions",
        "random_ablate_directions",
        "random_ablate_targets",
        "random_ablate_layers",
    }
    assert required_dir_keys <= set(dirs)
    assert dirs["random_gen_directions"].shape == (2, 4, 32)
    assert dirs["random_readout_directions"].shape == (3, 4, 32)
    assert dirs["random_ablate_directions"].shape == (2, 4, 32)
    fear = dirs["fear_directions"].astype(np.float64)
    for key in (
        "anger_orth_directions",
        "sadness_orth_directions",
        "valence_orth_directions",
    ):
        arr = dirs[key].astype(np.float64)
        assert arr.shape == (4, 32)
        np.testing.assert_allclose(np.linalg.norm(arr, axis=1), 1.0, atol=1e-5)
        dots = np.einsum("lh,lh->l", arr, fear)
        np.testing.assert_allclose(dots, 0.0, atol=1e-5)

    # readouts.npz and completions.jsonl hold test frames only.
    test_frames = set(split["test"])
    with np.load(out_dir / "readouts.npz") as npz:
        assert npz["readouts"].shape == (37, 16, 2)
        assert npz["kl_vs_baseline"].shape == (37,)
        assert npz["ppl"].shape == (37, 16)
        assert set(npz["frame_ids"]) == test_frames

    comp_lines = (
        (out_dir / "completions.jsonl").read_text(encoding="utf-8").splitlines()
    )
    assert len(comp_lines) == (29 + 8) * 16
    first_comp = json.loads(comp_lines[0])
    assert {
        "condition",
        "base_condition",
        "decoding",
        "temperature",
        "sample_index",
        "item_id",
        "frame_id",
        "cell",
        "text",
        "n_tokens",
        "token_ids",
        "seq_rep_4",
        "token_seq_rep_4",
        "degenerate",
        "ref_ppl",
    } == set(first_comp)
    assert isinstance(first_comp["token_ids"], list)
    assert all(
        json.loads(line)["frame_id"] in test_frames for line in comp_lines
    )


def test_stage1_4b_calibrates_and_freezes_kmax_before_reading_test_frames(
    stage1_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir: pathlib.Path = stage1_env["out_dir"]
    kmax_path = out_dir / "kmax.json"

    # Make comprehension gate pass cleanly so calibration yields non-null k_max.
    def passing_gate(*_args: object, **_kwargs: object) -> dict[str, Any]:
        return {"accuracy": 1.0, "n_prompts": 32 * 8, "b": [1.0]}

    monkeypatch.setattr(wp13_readout, "gate_accuracy", passing_gate)

    real_build_prompts = wp13_pilot.build_prompts
    events: list[tuple[str, bool]] = []

    def spy_build_prompts(
        frozen_path: pathlib.Path, frame_ids: list[str]
    ) -> wp13_pilot.PromptBatch:
        tag = "calibration" if len(frame_ids) == 32 else "test"
        events.append((tag, kmax_path.exists()))
        return real_build_prompts(frozen_path, frame_ids)

    monkeypatch.setattr(wp13_pilot, "build_prompts", spy_build_prompts)

    argv = [
        "--model",
        "qwen3-4b",
        *stage1_env["base_argv"],
        "--cal-k-values",
        "-1",
        "1",
        "--cal-random-k-values",
        "2",
        "--cal-n-random",
        "1",
    ]
    assert wp13_stage1.main(argv) == 0

    # Calibration ran before kmax.json existed; test frames were only read
    # AFTER kmax.json was frozen on disk.
    cal_events = [exists for tag, exists in events if tag == "calibration"]
    test_events = [exists for tag, exists in events if tag == "test"]
    assert cal_events and cal_events[0] is False
    assert test_events and all(test_events)

    kmax_doc = _strict_json(kmax_path)
    assert kmax_doc["model"] == "qwen3-4b"
    assert kmax_doc["source"] == "calibration_sweep"
    assert set(kmax_doc["precondition"]) == {
        "mean",
        "p",
        "n_frames",
        "passed",
        "confirmatory",
    }
    assert kmax_doc["precondition"]["n_frames"] == 32
    with np.load(out_dir / "calibration" / "stages" / "baseline.npz") as npz:
        cal_base_ro = np.asarray(npz["readouts"], dtype=np.float64)
    grid = wp13_pilot.cell_grid(cal_base_ro, 32)
    inter = wp13_readout.interaction_precondition(
        {cell: grid[:, i] for i, cell in enumerate(wp13_readout.READOUT_CELLS)}
    )
    expected_p = pilot_analysis.sign_flip_pvalue(
        inter["per_frame"],
        n_flips=10_000,
        seed=wp13_stage1.derive_stream_seed("precondition_sign_flip"),
    )
    assert kmax_doc["precondition"]["mean"] == pytest.approx(inter["mean"])
    assert kmax_doc["precondition"]["p"] == pytest.approx(expected_p)
    assert kmax_doc["precondition"]["passed"] is bool(
        inter["mean"] > 0.0 and expected_p < 0.05
    )
    assert (
        kmax_doc["precondition"]["confirmatory"]
        is (kmax_doc["precondition"]["passed"])
    )
    assert (out_dir / "calibration" / "rescore.json").is_file()
    assert (out_dir / "calibration" / "rescore_completions.jsonl").is_file()
    summary = _strict_json(out_dir / "summary.json")
    assert summary["k_max"] == kmax_doc["k_max"]
    assert summary["k_max_source"] == "calibration_sweep"
    assert summary["precondition"] == kmax_doc["precondition"]
    assert set(summary["test_interaction_baseline"]) == {"mean", "sign"}


def test_stage1_null_sign_drops_steering_for_that_sign_only(
    stage1_env: dict[str, Any],
    tmp_path: pathlib.Path,
) -> None:
    rescore_pos_only = _write_s11_rescore(
        tmp_path / "rescore_pos.json",
        model_key="qwen3-8b",
        k_max={"positive": 1.0, "negative": None},
    )
    argv = [
        "--model",
        "qwen3-8b",
        "--stage0-rescore",
        str(rescore_pos_only),
        *stage1_env["base_argv"],
    ]
    assert wp13_stage1.main(argv) == 0

    summary = _strict_json(stage1_env["out_dir"] / "summary.json")
    cond_names = set(summary["conditions"])
    assert {"fear_k+1", "fear_k+0.5", "anger_k+1", "random00_k+1"} <= cond_names
    assert "fear_k-1" not in cond_names
    assert "anger_k-1" not in cond_names
    assert "random00_k-1" not in cond_names
    assert {
        "baseline",
        "fear_ablate",
        "anger_ablate",
        "sadness_ablate",
        "valence_ablate",
        "ro_ablate000",
    } <= cond_names
    assert all(v["sign"] == 1 for v in summary["kl_matched"].values())
    assert set(summary["sampled_conditions"]) == {
        f"{base}_t0.7_s{s}"
        for base in ("baseline", "fear_k+1", "fear_ablate")
        for s in (0, 1)
    }


def test_bisect_kl_scale_handles_expand_shrink_and_max_steps() -> None:
    # Monotone quadratic KL(mult) = 0.05 * mult^2.
    calls_expand: list[float] = []

    def eval_small(mult: float) -> float:
        calls_expand.append(mult)
        return 0.05 * mult * mult

    mult, achieved = wp13_stage1.bisect_kl_scale(
        eval_small,
        target_kl=0.80,
        initial_mult=1.0,
        max_steps=8,
        rel_tol=0.10,
    )
    assert len(calls_expand) <= 8
    assert abs(achieved - 0.80) <= 0.10 * 0.80
    assert mult == pytest.approx(4.0, rel=0.10)

    # Monotone KL(mult) = 4.0 * mult^2 -> shrinks inside (0, 1.0).
    calls_shrink: list[float] = []

    def eval_large(mult: float) -> float:
        calls_shrink.append(mult)
        return 4.0 * mult * mult

    mult2, achieved2 = wp13_stage1.bisect_kl_scale(
        eval_large,
        target_kl=0.50,
        initial_mult=1.0,
        max_steps=8,
        rel_tol=0.10,
    )
    assert len(calls_shrink) <= 8
    assert abs(achieved2 - 0.50) <= 0.10 * 0.50
    assert achieved2 == pytest.approx(eval_large(mult2))

    # Strict budget check: never exceeds max_steps even with impossible tol.
    calls_cap: list[float] = []

    def eval_cap(mult: float) -> float:
        calls_cap.append(mult)
        return 0.5 * mult

    wp13_stage1.bisect_kl_scale(
        eval_cap,
        target_kl=0.333333,
        initial_mult=1.0,
        max_steps=5,
        rel_tol=1e-12,
    )
    assert len(calls_cap) == 5

    # Non-finite KL at large mult is treated as exceeding target_kl.
    def eval_overflow(mult: float) -> float:
        if mult >= 2.0:
            return float("nan")
        return 0.5 * mult

    mult_ov, kl_ov = wp13_stage1.bisect_kl_scale(
        eval_overflow,
        target_kl=0.75,
        initial_mult=1.0,
        max_steps=8,
        rel_tol=0.10,
    )
    assert np.isfinite(kl_ov)
    assert abs(kl_ov - 0.75) <= 0.10 * 0.75
    assert mult_ov == pytest.approx(1.5, rel=0.10)


def test_stage1_resumes_after_crash_without_rerunning_finished_stages(
    stage1_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    argv = [
        "--model",
        "qwen3-8b",
        "--stage0-rescore",
        str(stage1_env["rescore_path"]),
        *stage1_env["base_argv"],
    ]
    real_generate = wp13_readout.generate_completions
    count = {"n": 0}

    def crash_on_third(*args: Any, **kwargs: Any) -> Any:
        count["n"] += 1
        if count["n"] == 3:
            raise RuntimeError("simulated stage1 crash")
        return real_generate(*args, **kwargs)

    monkeypatch.setattr(wp13_readout, "generate_completions", crash_on_third)
    with pytest.raises(RuntimeError, match="simulated stage1 crash"):
        wp13_stage1.main(argv)
    assert not (stage1_env["out_dir"] / "summary.json").exists()

    count["n"] = 100
    assert wp13_stage1.main(argv) == 0
    # 29 greedy + 8 sampled = 37 total generations; 2 finished before crash.
    assert count["n"] == 100 + 37 - 2

    def must_not_run(*_: object, **__: object) -> object:
        raise AssertionError("completed stages must not rerun on resume")

    monkeypatch.setattr(wp13_readout, "generate_completions", must_not_run)
    monkeypatch.setattr(wp13_readout, "forced_choice_readout", must_not_run)
    monkeypatch.setattr(wp13_readers, "reconstruct_readers", must_not_run)
    monkeypatch.setattr(wp13_rescore, "load_reference_model", must_not_run)
    assert wp13_stage1.main(argv) == 0

    # Rerun with a changed setting into the same out_dir is refused.
    with pytest.raises(SystemExit) as exc:
        wp13_stage1.main([*argv, "--max-new-tokens", "2"])
    assert exc.value.code == 2


def test_stage1_stops_with_exit_2_on_failed_a0(
    stage1_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    npz_path: pathlib.Path = stage1_env["npz_path"]
    with np.load(npz_path) as npz:
        payload = {k: npz[k] for k in npz.files}
    noise = np.random.default_rng(0).standard_normal(
        payload["pos_fear_all_layers"].shape
    )
    payload["pos_fear_all_layers"] = (
        payload["pos_fear_all_layers"] + 50.0 * noise
    ).astype(np.float32)
    np.savez(npz_path, **payload)

    def must_not_fit_valence(*_: object, **__: object) -> object:
        raise AssertionError("valence pass must not run after failed A0")

    monkeypatch.setattr(
        wp13_readers, "fit_emobank_valence_all_layers", must_not_fit_valence
    )
    argv = [
        "--model",
        "qwen3-8b",
        "--stage0-rescore",
        str(stage1_env["rescore_path"]),
        *stage1_env["base_argv"],
    ]
    assert wp13_stage1.main(argv) == 2

    out_dir: pathlib.Path = stage1_env["out_dir"]
    summary = _strict_json(out_dir / "summary.json")
    assert summary["a0"]["passed"] is False
    assert summary["conditions"] == {}
    assert not (out_dir / "kmax.json").exists()
    assert not (out_dir / "readouts.npz").exists()


def test_stage1_validates_stage0_rescore_and_guard_before_loading_weights(
    stage1_env: dict[str, Any],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wrong_model = _write_s11_rescore(
        tmp_path / "wrong_model.json", model_key="qwen3-4b"
    )
    with pytest.raises(SystemExit) as exc1:
        wp13_stage1.main(
            [
                "--model",
                "qwen3-8b",
                "--stage0-rescore",
                str(wrong_model),
                *stage1_env["base_argv"],
            ]
        )
    assert exc1.value.code == 2
    assert "model" in capsys.readouterr().err
    assert stage1_env["calls"] == []

    old_s10 = _write_s11_rescore(
        tmp_path / "old_s10.json", model_key="qwen3-8b", gate_version=None
    )
    with pytest.raises(SystemExit) as exc2:
        wp13_stage1.main(
            [
                "--model",
                "qwen3-8b",
                "--stage0-rescore",
                str(old_s10),
                *stage1_env["base_argv"],
            ]
        )
    assert exc2.value.code == 2
    assert "s11" in capsys.readouterr().err.lower()
    assert stage1_env["calls"] == []

    monkeypatch.setattr(loading, "check_resource_guard", lambda: 1)
    status = wp13_stage1.main(
        [
            "--model",
            "qwen3-8b",
            "--stage0-rescore",
            str(stage1_env["rescore_path"]),
            *stage1_env["base_argv"],
        ]
    )
    assert status == 1
    assert stage1_env["calls"] == []


def test_stage1_condition_counts_match_s12_full_defaults() -> None:
    rng = np.random.default_rng(0)
    num_layers, hidden = 36, 16

    def unit(shape: tuple[int, ...]) -> np.ndarray:
        arr = rng.standard_normal(shape)
        arr /= np.linalg.norm(arr, axis=-1, keepdims=True)
        return arr.astype(np.float32)

    dirs: dict[str, Any] = {
        "fear_directions": unit((num_layers, hidden)),
        "fear_val_means": np.zeros(num_layers, dtype=np.float32),
        "fear_val_sds": np.ones(num_layers, dtype=np.float32),
        "anger_directions": unit((num_layers, hidden)),
        "anger_val_means": np.zeros(num_layers, dtype=np.float32),
        "anger_orth_directions": unit((num_layers, hidden)),
        "sadness_directions": unit((num_layers, hidden)),
        "sadness_val_means": np.zeros(num_layers, dtype=np.float32),
        "sadness_orth_directions": unit((num_layers, hidden)),
        "valence_directions": unit((num_layers, hidden)),
        "valence_val_means": np.zeros(num_layers, dtype=np.float32),
        "valence_orth_directions": unit((num_layers, hidden)),
        "random_gen_directions": unit((20, num_layers, hidden)),
        "random_readout_directions": unit((100, num_layers, hidden)),
        "random_ablate_directions": unit((100, num_layers, hidden)),
        "random_ablate_targets": np.zeros((100, num_layers), dtype=np.float32),
    }
    kl_matched: dict[str, dict[str, Any]] = {}
    for sign, k_val in ((1, 1.0), (-1, -1.0)):
        label = wp13_pilot.k_label(k_val)
        for idx in range(20):
            kl_matched[f"random{idx:02d}_kl_k{label}"] = {
                "random_index": idx,
                "sign": sign,
                "scale_per_layer": [float(k_val)] * 5,
                "achieved_kl": 0.1,
                "target_kl": 0.1,
            }
    gen_conds, ro_conds, sample_bases = wp13_stage1.build_stage1_conditions(
        dirs,
        k_max={"positive": 1.0, "negative": -1.0},
        band=(20, 21, 22, 23, 24),
        ablation_start=20,
        kl_matched=kl_matched,
    )
    assert len(gen_conds) == 101
    assert sum(c.gate for c in gen_conds) == 21
    assert len(ro_conds) == 300
    assert sum(c.gate for c in ro_conds) == 0
    assert [c.name for c in sample_bases] == [
        "baseline",
        "fear_k+1",
        "fear_k-1",
        "fear_ablate",
    ]


def test_stage1_seeds_derive_from_13013_and_sampling_keys_by_name(
    stage1_env: dict[str, Any],
    tmp_path: pathlib.Path,
) -> None:
    assert wp13_stage1.ROOT_SEED == 13013
    for legacy in (
        "GEN_RANDOM_SEED",
        "READOUT_RANDOM_SEED",
        "ABLATE_RANDOM_SEED",
        "SAMPLING_SEED",
    ):
        assert not hasattr(wp13_stage1, legacy)

    # Top-level stream seeds match numpy.random.SeedSequence(13013) children.
    root_children = np.random.SeedSequence(13013).spawn(
        len(wp13_stage1.SEED_STREAM_NAMES)
    )
    for name, child in zip(
        wp13_stage1.SEED_STREAM_NAMES, root_children, strict=True
    ):
        expected = int(child.generate_state(1, dtype=np.uint32)[0])
        assert wp13_stage1.derive_stream_seed(name) == expected

    gen_seed = wp13_stage1.derive_stream_seed("gen_random_directions")
    ro_seed = wp13_stage1.derive_stream_seed("readout_random_directions")
    assert gen_seed != ro_seed

    # Per-layer ablation seeds are distinct across layers and deterministic.
    abl_seeds = [wp13_stage1.derive_ablate_seed(layer) for layer in range(1, 6)]
    assert len(set(abl_seeds)) == 5
    assert wp13_stage1.derive_ablate_seed(3) == abl_seeds[2]

    # Sampling seeds depend on (condition_name, sample_index), not position.
    s0 = wp13_stage1.derive_sampling_seed("fear_ablate", 0)
    s1 = wp13_stage1.derive_sampling_seed("fear_ablate", 1)
    assert s0 != s1
    assert s0 != wp13_stage1.derive_sampling_seed("baseline", 0)

    # End-to-end check: fear_ablate gets the exact same sampling seed whether
    # negative k_max is present (index 3) or None (index 2), and readout random
    # directions are disjoint from generation random directions.
    both_dir = tmp_path / "both_signs"
    pos_dir = tmp_path / "pos_only"
    rescore_pos = _write_s11_rescore(
        tmp_path / "rescore_pos_seed.json",
        model_key="qwen3-8b",
        k_max={"positive": 1.0, "negative": None},
    )

    def argv_for(
        out_dir: pathlib.Path, rescore_path: pathlib.Path
    ) -> list[str]:
        args = [
            "--model",
            "qwen3-8b",
            "--stage0-rescore",
            str(rescore_path),
            *stage1_env["base_argv"],
        ]
        idx = args.index("--out-dir")
        args[idx + 1] = str(out_dir)
        return args

    assert wp13_stage1.main(argv_for(both_dir, stage1_env["rescore_path"])) == 0
    assert wp13_stage1.main(argv_for(pos_dir, rescore_pos)) == 0

    cfg = _strict_json(both_dir / "config.json")
    assert cfg["seeds"]["root"] == 13013
    assert "SeedSequence(13013)" in cfg["seeds"]["derivation"]
    assert cfg["seeds"]["streams"]["gen_random_directions"]["seed"] == gen_seed
    assert (
        cfg["seeds"]["streams"]["readout_random_directions"]["seed"] == ro_seed
    )
    assert "precondition_sign_flip" in cfg["seeds"]["streams"]

    sum_both = _strict_json(both_dir / "summary.json")
    sum_pos = _strict_json(pos_dir / "summary.json")
    for sample_idx in (0, 1):
        key = f"fear_ablate_t0.7_s{sample_idx}"
        expected_seed = wp13_stage1.derive_sampling_seed(
            "fear_ablate", sample_idx
        )
        assert sum_both["sampled_conditions"][key]["seed"] == expected_seed
        assert sum_pos["sampled_conditions"][key]["seed"] == expected_seed

    dirs = wp13_readers.load_directions(both_dir / "directions.npz")
    gen_vecs = dirs["random_gen_directions"][:, 0, :]
    ro_vecs = dirs["random_readout_directions"][:, 0, :]
    cosines = np.abs(gen_vecs @ ro_vecs.T)
    assert float(cosines.max()) < 0.99


def test_s11_ref_ppl_cache_recomputes_on_text_sha_mismatch(
    stage1_env: dict[str, Any],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage_dir = tmp_path / "stages"
    stage_dir.mkdir()
    path_a = stage_dir / "cond_a.json"
    path_b = stage_dir / "cond_b.json"

    def write_stage(path: pathlib.Path, texts: list[str]) -> None:
        path.write_text(
            json.dumps({"completions": [{"text": t} for t in texts]}),
            encoding="utf-8",
        )

    write_stage(path_a, ["the quick brown fox", "calm day bright sky"])
    write_stage(path_b, ["clear water safe home", "walk slow"])

    cfg = wp13_stage1.Stage1Config(
        out_dir=tmp_path,
        projections=stage1_env["npz_path"],
        frame_split=stage1_env["split_path"],
        datasets=stage1_env["paths"],
        band=(2, 3),
        ablation_start=3,
        max_new_tokens=3,
        batch_size=64,
        a0_batch_size=64,
        stage0_rescore=None,
        reference_model=wp13_readout.REFERENCE_MODEL,
        ref_batch_size=4,
        allow_download=False,
        cal_k_values=(-1.0, 1.0),
        cal_random_k_values=(2.0,),
        cal_n_random=1,
        n_gen_random=2,
        n_readout_random=3,
        n_ablate_random=2,
        n_samples=2,
        sample_temperature=0.7,
        kl_max_steps=4,
        kl_rel_tol=0.10,
    )
    entries = [("cond_a", path_a), ("cond_b", path_b)]

    scored_calls: list[list[str]] = []
    real_ref_ppl = wp13_readout.reference_perplexity

    def spy_ref_ppl(*args: Any, **kwargs: Any) -> np.ndarray:
        scored_calls.append(list(args[2]))
        return real_ref_ppl(*args, **kwargs)

    monkeypatch.setattr(wp13_readout, "reference_perplexity", spy_ref_ppl)

    # Cold run scores both conditions and writes texts_sha256 into each npz.
    out1 = wp13_stage1._ensure_s11_ref_ppls(entries, stage_dir, cfg)
    assert len(stage1_env["ref_calls"]) == 1
    assert len(scored_calls) == 2
    with np.load(stage_dir / "s11_cond_a.npz") as npz:
        assert "texts_sha256" in npz.files
        sha_a_1 = str(npz["texts_sha256"].item())

    # Clean resume with identical texts hits cache without loading ref model.
    out2 = wp13_stage1._ensure_s11_ref_ppls(entries, stage_dir, cfg)
    assert len(stage1_env["ref_calls"]) == 1
    assert len(scored_calls) == 2
    np.testing.assert_array_equal(out2["cond_a"], out1["cond_a"])
    np.testing.assert_array_equal(out2["cond_b"], out1["cond_b"])

    # Regenerated stage JSON for cond_a invalidates only cond_a.
    write_stage(path_a, ["help me please now", "the quick fox jumps over"])
    out3 = wp13_stage1._ensure_s11_ref_ppls(entries, stage_dir, cfg)
    assert len(stage1_env["ref_calls"]) == 2
    assert len(scored_calls) == 3
    assert scored_calls[-1] == [
        "help me please now",
        "the quick fox jumps over",
    ]
    assert not np.allclose(out3["cond_a"], out1["cond_a"])
    np.testing.assert_array_equal(out3["cond_b"], out1["cond_b"])
    with np.load(stage_dir / "s11_cond_a.npz") as npz:
        assert str(npz["texts_sha256"].item()) != sha_a_1

    # Legacy npz without texts_sha256 triggers recomputation for that entry.
    wp13_pilot.save_npz(stage_dir / "s11_cond_b.npz", ref_ppl=out1["cond_b"])
    wp13_stage1._ensure_s11_ref_ppls(entries, stage_dir, cfg)
    assert len(stage1_env["ref_calls"]) == 3
    assert len(scored_calls) == 4
    assert scored_calls[-1] == ["clear water safe home", "walk slow"]
    with np.load(stage_dir / "s11_cond_b.npz") as npz:
        assert "texts_sha256" in npz.files


def test_kl_matched_records_within_tolerance_true_and_false(
    stage1_env: dict[str, Any],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage_dir = tmp_path / "stages"
    stage_dir.mkdir()
    _, frozen = main_pass.load_frozen_items(stage1_env["paths"].frozen_stimuli)
    core_frames = sorted({it.frame_id for it in frozen if it.group == "core"})
    split = wp13_readers.frame_split(core_frames)

    rng = np.random.default_rng(7)
    fear = rng.standard_normal((4, 32))
    fear /= np.linalg.norm(fear, axis=1, keepdims=True)
    rgen = rng.standard_normal((2, 4, 32))
    rgen /= np.linalg.norm(rgen, axis=2, keepdims=True)
    directions = {
        "fear_directions": fear.astype(np.float32),
        "fear_val_sds": np.ones(4, dtype=np.float32),
        "random_gen_directions": rgen.astype(np.float32),
    }
    cfg = wp13_stage1.Stage1Config(
        out_dir=tmp_path,
        projections=stage1_env["npz_path"],
        frame_split=stage1_env["split_path"],
        datasets=stage1_env["paths"],
        band=(2, 3),
        ablation_start=3,
        max_new_tokens=3,
        batch_size=64,
        a0_batch_size=64,
        stage0_rescore=None,
        reference_model=wp13_readout.REFERENCE_MODEL,
        ref_batch_size=4,
        allow_download=False,
        cal_k_values=(-1.0, 1.0),
        cal_random_k_values=(2.0,),
        cal_n_random=1,
        n_gen_random=2,
        n_readout_random=3,
        n_ablate_random=2,
        n_samples=2,
        sample_temperature=0.7,
        kl_max_steps=4,
        kl_rel_tol=0.10,
    )

    monkeypatch.setattr(
        wp13_readout, "next_token_kl_to_base", lambda *_a, **_kw: 0.50
    )
    # First random direction lands within 10% (0.54 vs 0.50); second misses
    # tolerance (0.62 vs 0.50).
    outcomes = iter([(1.2, 0.54), (2.5, 0.62)])
    monkeypatch.setattr(
        wp13_stage1, "bisect_kl_scale", lambda *_a, **_kw: next(outcomes)
    )

    matched = wp13_stage1._compute_kl_matched(
        stage1_env["model"],
        stage1_env["tokenizer"],
        models.CHECKPOINTS["qwen3-8b"],
        directions,
        {"positive": 1.0, "negative": None},
        split["calibration"],
        cfg,
        stage_dir,
    )

    assert set(matched) == {"random00_kl_k+1", "random01_kl_k+1"}
    ok_entry = matched["random00_kl_k+1"]
    bad_entry = matched["random01_kl_k+1"]
    assert set(ok_entry) == {
        "random_index",
        "sign",
        "scale_per_layer",
        "achieved_kl",
        "target_kl",
        "within_tolerance",
    }
    assert ok_entry["within_tolerance"] is True
    assert bad_entry["within_tolerance"] is False


def test_evaluate_precondition_sign_flip_and_confirmatory_rules() -> None:
    # 32 frames x 4 cells x 2 orders: S-D = +2.0, others = 0.0 -> per-frame
    # interaction = +2.0 on every frame -> p = 1 / 10001 < 0.05.
    pos = np.zeros((32, 4, 2), dtype=np.float64)
    pos[:, 0, :] = 2.0
    res_conf = wp13_stage1.evaluate_precondition(
        pos.reshape(32 * 4, 2), 32, gate_measurable=True
    )
    assert set(res_conf) == {"mean", "p", "n_frames", "passed", "confirmatory"}
    assert res_conf["n_frames"] == 32
    assert res_conf["mean"] == pytest.approx(2.0)
    assert res_conf["p"] == pytest.approx(1.0 / 10_001.0)
    assert res_conf["passed"] is True
    assert res_conf["confirmatory"] is True

    # Unmeasurable gate marks exploratory even when the precondition passes.
    res_unmeas = wp13_stage1.evaluate_precondition(
        pos.reshape(32 * 4, 2), 32, gate_measurable=False
    )
    assert res_unmeas["passed"] is True
    assert res_unmeas["confirmatory"] is False

    # Failing (negative) interaction is non-confirmatory even with good gate.
    neg = np.zeros((32, 4, 2), dtype=np.float64)
    neg[:, 0, :] = -2.0
    res_fail = wp13_stage1.evaluate_precondition(
        neg.reshape(32 * 4, 2), 32, gate_measurable=True
    )
    assert res_fail["mean"] == pytest.approx(-2.0)
    assert res_fail["p"] > 0.05
    assert res_fail["passed"] is False
    assert res_fail["confirmatory"] is False


def test_precondition_gates_confirmatory_only_for_qwen3_4b() -> None:
    # S17(e): the calibration precondition gates Qwen3-4B only; 8B reports
    # the same test, and only an unmeasurable gate makes 8B exploratory.
    neg = np.zeros((32, 4, 2), dtype=np.float64)
    neg[:, 0, :] = -2.0
    res_8b = wp13_stage1.evaluate_precondition(
        neg.reshape(32 * 4, 2),
        32,
        gate_measurable=True,
        gates_confirmatory=False,
    )
    assert res_8b["passed"] is False
    assert res_8b["confirmatory"] is True
    res_8b_unmeas = wp13_stage1.evaluate_precondition(
        neg.reshape(32 * 4, 2),
        32,
        gate_measurable=False,
        gates_confirmatory=False,
    )
    assert res_8b_unmeas["confirmatory"] is False
    assert wp13_stage1.precondition_gates_model("qwen3-4b") is True
    assert wp13_stage1.precondition_gates_model("qwen3-8b") is False
    assert wp13_stage1.is_confirmatory(
        passed=False, gate_measurable=True, model_key="qwen3-8b"
    )
    assert not wp13_stage1.is_confirmatory(
        passed=False, gate_measurable=True, model_key="qwen3-4b"
    )


def test_stage1_8b_freezes_cal_precondition_no_cal_gen_and_unmeasurable_gate(
    stage1_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir: pathlib.Path = stage1_env["out_dir"]
    kmax_path = out_dir / "kmax.json"

    def strong_positive_readout(
        _model: object,
        _tok: object,
        _cp: object,
        messages: list[str],
        *,
        batch_size: int,
    ) -> np.ndarray:
        del batch_size
        n_items = len(messages) // 2
        n_frames = n_items // 4
        arr = np.zeros((n_frames, 4, 2), dtype=np.float64)
        arr[:, 0, :] = 3.0
        return arr.reshape(-1)

    def low_gate(*_args: object, **_kwargs: object) -> dict[str, Any]:
        return {"accuracy": 0.5, "n_prompts": 32, "b": [0.0]}

    real_build_prompts = wp13_pilot.build_prompts
    events: list[tuple[str, bool]] = []

    def spy_build_prompts(
        frozen_path: pathlib.Path, frame_ids: list[str]
    ) -> wp13_pilot.PromptBatch:
        tag = "calibration" if len(frame_ids) == 32 else "test"
        events.append((tag, kmax_path.exists()))
        return real_build_prompts(frozen_path, frame_ids)

    real_generate = wp13_readout.generate_completions
    gen_lengths: list[int] = []

    def spy_generate(*args: Any, **kwargs: Any) -> Any:
        gen_lengths.append(len(args[3]))
        return real_generate(*args, **kwargs)

    monkeypatch.setattr(
        wp13_readout, "forced_choice_readout", strong_positive_readout
    )
    monkeypatch.setattr(wp13_readout, "gate_accuracy", low_gate)
    monkeypatch.setattr(wp13_pilot, "build_prompts", spy_build_prompts)
    monkeypatch.setattr(wp13_readout, "generate_completions", spy_generate)

    argv = [
        "--model",
        "qwen3-8b",
        "--stage0-rescore",
        str(stage1_env["rescore_path"]),
        *stage1_env["base_argv"],
    ]
    assert wp13_stage1.main(argv) == 0

    # Calibration readout ran BEFORE kmax.json existed; test frames were read
    # ONLY AFTER kmax.json was frozen; no calibration generation ran.
    cal_events = [exists for tag, exists in events if tag == "calibration"]
    test_events = [exists for tag, exists in events if tag == "test"]
    assert cal_events and cal_events[0] is False
    assert test_events and all(test_events)
    assert all(n == 16 for n in gen_lengths)

    kmax_doc = _strict_json(kmax_path)
    assert kmax_doc["precondition"]["n_frames"] == 32
    assert kmax_doc["precondition"]["passed"] is True
    assert kmax_doc["precondition"]["confirmatory"] is True

    summary = _strict_json(out_dir / "summary.json")
    # Unmeasurable test-frame baseline gate marks Pillar A exploratory.
    assert summary["gate_measurable"] is False
    assert summary["precondition"]["passed"] is True
    assert summary["precondition"]["confirmatory"] is False
    assert summary["conditions"]["baseline"]["degradation"]["gate_ok"] is None
    assert summary["conditions"]["baseline"]["degradation"]["passed"] is True
    assert summary["conditions"]["baseline"]["fluency"]["gate_ok"] is False
    assert summary["conditions"]["baseline"]["fluency"]["passed"] is False


def test_stage1_4b_unmeasurable_gate_marks_exploratory_and_keeps_s7_unchanged(
    stage1_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir: pathlib.Path = stage1_env["out_dir"]

    def strong_positive_readout(
        _model: object,
        _tok: object,
        _cp: object,
        messages: list[str],
        *,
        batch_size: int,
    ) -> np.ndarray:
        del batch_size
        n_items = len(messages) // 2
        n_frames = n_items // 4
        arr = np.zeros((n_frames, 4, 2), dtype=np.float64)
        arr[:, 0, :] = 3.0
        return arr.reshape(-1)

    def low_gate(*_args: object, **_kwargs: object) -> dict[str, Any]:
        return {"accuracy": 0.5, "n_prompts": 32, "b": [0.0]}

    monkeypatch.setattr(
        wp13_readout, "forced_choice_readout", strong_positive_readout
    )
    monkeypatch.setattr(wp13_readout, "gate_accuracy", low_gate)

    argv = [
        "--model",
        "qwen3-4b",
        *stage1_env["base_argv"],
        "--cal-k-values",
        "-1",
        "1",
        "--cal-random-k-values",
        "2",
        "--cal-n-random",
        "1",
    ]
    assert wp13_stage1.main(argv) == 0

    kmax_doc = _strict_json(out_dir / "kmax.json")
    assert kmax_doc["gate_measurable"] is False
    assert kmax_doc["precondition"]["passed"] is True
    assert kmax_doc["precondition"]["confirmatory"] is False

    summary = _strict_json(out_dir / "summary.json")
    assert summary["gate_measurable"] is False
    assert summary["precondition"]["passed"] is True
    assert summary["precondition"]["confirmatory"] is False
    # S7 fluency gate kept for provenance still fails on unmeasurable gate.
    cal_summary = _strict_json(out_dir / "calibration" / "summary.json")
    assert cal_summary["conditions"]["baseline"]["fluency"]["gate_ok"] is False
    assert cal_summary["conditions"]["baseline"]["fluency"]["passed"] is False
    assert summary["conditions"]["baseline"]["fluency"]["gate_ok"] is False
    assert summary["conditions"]["baseline"]["fluency"]["passed"] is False
    # S11 degradation gate skips criterion (d) when unmeasurable.
    assert summary["conditions"]["baseline"]["degradation"]["gate_ok"] is None
    assert summary["conditions"]["baseline"]["degradation"]["passed"] is True
