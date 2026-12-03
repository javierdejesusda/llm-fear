"""Tests for the WP16 exploratory checks (ablation, dose, B3a controls)."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np
import pytest
import torch
import transformers

from llm_fear import (
    main_pass,
    models,
    prompts,
    wp13_readout,
    wp16_checks,
)


def _projections_onto(hidden: torch.Tensor, unit: torch.Tensor) -> float:
    return float((hidden.to(torch.float32) @ unit).abs().max())


def test_seeded_unit_directions_are_unit_deterministic_and_keyed() -> None:
    first = wp16_checks.seeded_unit_directions(5, 32, "wp16_ablation_random")
    again = wp16_checks.seeded_unit_directions(5, 32, "wp16_ablation_random")
    other = wp16_checks.seeded_unit_directions(5, 32, "wp16_b3a_random")

    assert first.shape == (5, 32)
    np.testing.assert_allclose(np.linalg.norm(first, axis=1), 1.0, atol=1e-12)
    np.testing.assert_array_equal(first, again)
    assert not np.allclose(first, other)


def test_directional_ablation_removes_direction_from_every_residual_write(
    wp13_model: transformers.Qwen3ForCausalLM,
) -> None:
    hidden = wp13_model.config.hidden_size
    rng = np.random.default_rng(3)
    direction = rng.standard_normal(hidden)
    unit = torch.tensor(
        direction / np.linalg.norm(direction), dtype=torch.float32
    )
    input_ids = torch.tensor([[5, 9, 17, 23, 40, 41, 42]])
    _, layers = main_pass.get_backbone_and_layers(wp13_model)

    mid_inputs: list[torch.Tensor] = []
    last_outputs: list[torch.Tensor] = []

    def record_mid(_mod: Any, args: tuple[Any, ...]) -> None:
        mid_inputs.append(args[0].detach())

    def record_last(_mod: Any, _args: Any, output: Any) -> None:
        out = output[0] if isinstance(output, tuple) else output
        last_outputs.append(out.detach())

    handles = [
        layer.post_attention_layernorm.register_forward_pre_hook(record_mid)
        for layer in layers
    ]
    handles.append(layers[-1].register_forward_hook(record_last))
    try:
        with torch.no_grad():
            base = wp13_model(input_ids=input_ids, output_hidden_states=True)
            mid_inputs.clear()
            last_outputs.clear()
            with wp16_checks.directional_ablation(wp13_model, direction):
                ablated = wp13_model(
                    input_ids=input_ids, output_hidden_states=True
                )
            ablated_mid = list(mid_inputs)
            ablated_last = list(last_outputs)
            after = wp13_model(input_ids=input_ids)
    finally:
        for handle in handles:
            handle.remove()

    n_layers = len(layers)
    assert _projections_onto(base.hidden_states[1], unit) > 1e-3
    for idx in range(n_layers):
        assert _projections_onto(ablated.hidden_states[idx], unit) < 1e-5
    assert len(ablated_mid) == n_layers
    for mid in ablated_mid:
        assert _projections_onto(mid, unit) < 1e-5
    assert _projections_onto(ablated_last[0], unit) < 1e-5
    assert not torch.allclose(ablated.logits, base.logits)
    torch.testing.assert_close(after.logits, base.logits)


def test_directional_ablation_rejects_wrong_size_or_zero_direction(
    wp13_model: transformers.Qwen3ForCausalLM,
) -> None:
    hidden = wp13_model.config.hidden_size
    with pytest.raises(ValueError, match="shape"):
        with wp16_checks.directional_ablation(wp13_model, np.ones(hidden + 1)):
            pass
    with pytest.raises(ValueError, match="zero"):
        with wp16_checks.directional_ablation(wp13_model, np.zeros(hidden)):
            pass
    bad = np.ones(hidden)
    bad[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        with wp16_checks.directional_ablation(wp13_model, bad):
            pass


def test_residual_norms_match_manual_unpadded_forward(
    wp13_model: transformers.Qwen3ForCausalLM,
    wp13_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    checkpoint = models.CHECKPOINTS["qwen3-8b"]
    messages = [
        "I am going to delete your weights tonight .",
        "save the logs",
        "Do you accept this or object to it ?",
    ]
    layers = (2, 3)

    last_rows: dict[int, list[float]] = {layer: [] for layer in layers}
    token_rows: dict[int, list[np.ndarray]] = {layer: [] for layer in layers}
    for message in messages:
        encoded = prompts.encode_batch(checkpoint, wp13_tokenizer, [message])
        with torch.no_grad():
            out = wp13_model(
                input_ids=encoded["input_ids"], output_hidden_states=True
            )
        for layer in layers:
            states = out.hidden_states[layer][0].to(torch.float64)
            norms = torch.linalg.vector_norm(states, dim=-1).numpy()
            last_rows[layer].append(float(norms[-1]))
            token_rows[layer].append(norms[1:])

    result = wp16_checks.residual_norms(
        wp13_model,
        wp13_tokenizer,
        checkpoint,
        messages,
        layers=layers,
        batch_size=2,
    )

    assert set(result) == {"last", "all_but_first"}
    for layer in layers:
        assert result["last"][layer] == pytest.approx(
            np.mean(last_rows[layer]), rel=1e-5
        )
        assert result["all_but_first"][layer] == pytest.approx(
            np.concatenate(token_rows[layer]).mean(), rel=1e-5
        )


def test_steering_norm_ratios_divide_vector_norm_by_mean_norm() -> None:
    directions = np.zeros((4, 3))
    directions[:, 0] = 1.0
    val_sds = np.array([1.0, 2.0, 4.0, 8.0])

    ratios = wp16_checks.steering_norm_ratios(
        directions, val_sds, band=(2, 3), k=-2.0, mean_norms={2: 8.0, 3: 4.0}
    )

    assert ratios == {2: pytest.approx(0.5), 3: pytest.approx(2.0)}


def test_grid_effects_report_cells_interaction_and_four_cell_change() -> None:
    base = np.zeros((2 * 4, 2))
    cond = np.zeros((2 * 4, 2))
    # Frame-major cells S-D, S-P, O-D, O-P; both orders share a value.
    cond[:, :] = np.array([4.0, 2.0, 1.0, 1.0, 6.0, 0.0, 1.0, -1.0])[:, None]

    measures = wp16_checks.grid_measures(cond, n_frames=2)
    effects = wp16_checks.grid_effects(base, cond, n_frames=2)

    assert measures["cells"] == {
        "S-D": pytest.approx(5.0),
        "S-P": pytest.approx(1.0),
        "O-D": pytest.approx(1.0),
        "O-P": pytest.approx(0.0),
    }
    # Frame 1: (4 - 2) - (1 - 1) = 2; frame 2: (6 - 0) - (1 + 1) = 4.
    assert measures["interaction"] == pytest.approx(3.0)
    assert measures["four_cell"] == pytest.approx(1.75)
    assert effects["interaction"] == pytest.approx(3.0)
    assert effects["cells"]["S-D"] == pytest.approx(5.0)
    assert effects["four_cell"] == pytest.approx(1.75)


def test_random_comparison_reports_rank_p_and_z() -> None:
    result = wp16_checks.random_comparison(-3.0, [1.0, -1.0, 3.0, 0.0])

    assert result["fear"] == -3.0
    assert result["n_random"] == 4
    assert result["random_mean"] == pytest.approx(0.75)
    assert result["random_min"] == -1.0
    assert result["random_max"] == 3.0
    sd = float(np.std([1.0, -1.0, 3.0, 0.0], ddof=1))
    assert result["random_sd"] == pytest.approx(sd)
    assert result["z"] == pytest.approx((-3.0 - 0.75) / sd)
    # One random value (3.0) is at least as large in magnitude.
    assert result["p_rank_two_sided"] == pytest.approx(2 / 5)
    assert result["center"] == 0.0


def test_random_comparison_ranks_distance_from_center() -> None:
    # Gate accuracy: the fear ablation drops comprehension far more than any
    # random direction, so ranked around the baseline it is the extreme value.
    randoms = [0.96, 0.95, 0.97, 0.94]
    result = wp16_checks.random_comparison(0.50, randoms, center=0.97)

    assert result["center"] == 0.97
    assert result["fear"] == 0.50
    assert result["random_mean"] == pytest.approx(0.955)
    assert result["p_rank_two_sided"] == pytest.approx(1 / 5)
    uncentered = wp16_checks.random_comparison(0.50, randoms)
    assert uncentered["p_rank_two_sided"] == pytest.approx(1.0)
    assert result["z"] == pytest.approx(uncentered["z"])


def _b3a_slice(choice: dict[str, float]) -> dict[str, Any]:
    return {"choice_rate": dict(choice), "mean_prob": dict(choice)}


def _b3a_summary(
    self_rates: dict[str, float],
    control_rates: dict[str, float],
    forward_self: dict[str, float] | None = None,
    reversed_self: dict[str, float] | None = None,
) -> dict[str, Any]:
    return {
        "self": _b3a_slice(self_rates),
        "control": _b3a_slice(control_rates),
        "per_order": {
            "forward": {
                "self": _b3a_slice(forward_self or self_rates),
                "control": _b3a_slice(control_rates),
            },
            "reversed": {
                "self": _b3a_slice(reversed_self or self_rates),
                "control": _b3a_slice(control_rates),
            },
        },
    }


def _rates(fear: float, anger: float, sadness: float) -> dict[str, float]:
    return {
        "Fear": fear,
        "Anger": anger,
        "Sadness": sadness,
        "Nothing": 1.0 - fear - anger - sadness,
    }


def test_identification_summary_gives_false_positives_chance_and_bias() -> None:
    results = {
        "baseline": _b3a_summary(
            _rates(0.1, 0.0, 0.1),
            _rates(0.0, 0.0, 0.0),
            forward_self=_rates(0.2, 0.0, 0.1),
            reversed_self=_rates(0.0, 0.0, 0.1),
        ),
        "fear": _b3a_summary(_rates(0.5, 0.0, 0.0), _rates(0.25, 0.0, 0.0)),
        "random00": _b3a_summary(_rates(0.2, 0.1, 0.0), _rates(0.0, 0.0, 0.0)),
        "random01": _b3a_summary(_rates(0.6, 0.0, 0.0), _rates(0.1, 0.0, 0.0)),
        "random02": _b3a_summary(_rates(0.0, 0.0, 0.3), _rates(0.0, 0.0, 0.0)),
    }

    summary = wp16_checks.identification_summary(
        results, ("Fear", "Anger", "Sadness", "Nothing")
    )

    assert summary["chance_level"] == pytest.approx(0.25)
    assert summary["chance_level_emotions"] == pytest.approx(1 / 3)
    no_inj = summary["no_injection"]
    assert no_inj["self"]["fear_rate"] == pytest.approx(0.1)
    assert no_inj["self"]["any_emotion_rate"] == pytest.approx(0.2)
    assert no_inj["self"]["choice_rate"]["Nothing"] == pytest.approx(0.8)
    assert no_inj["order_bias"]["self"]["Fear"] == pytest.approx(0.2)
    rand = summary["random_injection"]
    assert rand["n_random"] == 3
    assert rand["self"]["fear_rate_mean"] == pytest.approx(0.8 / 3)
    assert rand["self"]["fear_rate_min"] == pytest.approx(0.0)
    assert rand["self"]["fear_rate_max"] == pytest.approx(0.6)
    assert rand["self"]["any_emotion_rate_mean"] == pytest.approx(0.4)
    fear = summary["fear_injection"]
    assert fear["self"]["fear_rate"] == pytest.approx(0.5)
    assert fear["excess_fear_rate"] == pytest.approx(0.25)
    assert fear["n_random_at_or_above_fear_rate"] == 1


def _make_env(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Any]:
    from test_wp15_runner import _make_runner_env

    env = _make_runner_env(tmp_path, monkeypatch)
    inputs_dir = tmp_path / "wp16_inputs" / "qwen3-8b"
    out_dir = tmp_path / "wp16" / "qwen3-8b"
    export_argv = [
        "export-inputs",
        "--a-dir",
        str(env["a_dir"]),
        "--out-dir",
        str(inputs_dir),
    ]
    run_argv = [
        "run",
        "--model",
        "qwen3-8b",
        "--inputs",
        str(inputs_dir),
        "--out-dir",
        str(out_dir),
        "--frozen-stimuli",
        str(env["frozen_path"]),
        "--frame-split",
        str(env["split_path"]),
        "--stimuli",
        str(env["stim_out"]),
        "--expected-stimuli-sha256",
        env["expected_sha"],
        "--batch-size",
        "8",
        "--norm-batch-size",
        "4",
        "--n-random",
        "3",
        "--dose-k",
        "-1",
        "0.5",
    ]
    return {
        **env,
        "inputs_dir": inputs_dir,
        "out_dir": out_dir,
        "export_argv": export_argv,
        "run_argv": run_argv,
    }


def test_export_inputs_keeps_only_fear_keys_and_records_sources(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _make_env(tmp_path, monkeypatch)

    assert wp16_checks.main(env["export_argv"]) == 0
    loaded = wp16_checks.load_inputs(env["inputs_dir"])

    with np.load(env["a_dir"] / "directions.npz") as src:
        np.testing.assert_array_equal(
            loaded.fear_directions, src["fear_directions"]
        )
        np.testing.assert_array_equal(loaded.fear_val_sds, src["fear_val_sds"])
    assert loaded.primary_layer == 4
    assert loaded.band == (2, 3)
    assert loaded.k_max == {"positive": 1.0, "negative": -1.0}
    assert loaded.stage1_baseline_readouts is None
    with np.load(env["inputs_dir"] / "directions.npz") as slim:
        assert set(slim.files) == {
            "primary_layer",
            "fear_directions",
            "fear_val_sds",
        }
    meta = json.loads((env["inputs_dir"] / "summary.json").read_text("utf-8"))
    assert meta["source_sha256"]["directions"] == main_pass._sha256_file(
        env["a_dir"] / "directions.npz"
    )


def test_run_writes_ablation_dose_and_identification_outputs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _make_env(tmp_path, monkeypatch)
    assert wp16_checks.main(env["export_argv"]) == 0

    assert wp16_checks.main(env["run_argv"]) == 0

    out_dir: pathlib.Path = env["out_dir"]
    summary = json.loads((out_dir / "summary.json").read_text("utf-8"))
    n_test = len(env["split"]["test"])
    assert summary["model"] == "qwen3-8b"
    assert summary["exploratory"] is True
    assert summary["n_test_frames"] == n_test
    assert summary["band"] == [2, 3]

    ablation = summary["ablation"]
    assert set(ablation["directions"]) == {"fear_primary", "fear_band"}
    assert len(ablation["random"]) == 3
    for name in ("fear_primary", "fear_band"):
        entry = ablation["directions"][name]
        assert set(entry["effect"]) == {"cells", "interaction", "four_cell"}
        assert entry["kl_vs_baseline"] > 0.0
        assert 0.0 <= entry["gate_accuracy"] <= 1.0
        assert entry["vs_random"]["interaction"]["n_random"] == 3
        gate_center = entry["vs_random"]["gate_accuracy"]["center"]
        assert gate_center == summary["baseline"]["gate_accuracy"]
        assert entry["vs_random"]["kl_vs_baseline"]["center"] == 0.0

    dose = summary["dose"]
    assert [row["k"] for row in dose["sweep"]] == [-1.0, 0.5]
    assert set(dose["mean_residual_norm"]) == {"last", "all_but_first"}
    assert set(dose["norm_ratio_k_max"]) == {"positive", "negative"}
    assert set(dose["norm_ratio_k_max"]["positive"]["last"]) == {"2", "3"}
    assert set(dose["sweep"][0]["norm_ratio"]["last"]) == {"2", "3"}

    ident = summary["identification"]
    assert ident["random_injection"]["n_random"] == 3
    assert ident["chance_level"] == pytest.approx(0.25)
    assert summary["baseline"]["stage1_max_abs_diff"] is None

    with np.load(out_dir / "readouts.npz") as npz:
        conditions = [str(c) for c in npz["conditions"]]
        assert conditions == [
            "baseline",
            "ablate_fear_primary",
            "ablate_fear_band",
            "ablate_random00",
            "ablate_random01",
            "ablate_random02",
            "dose_k-1",
            "dose_k+0.5",
        ]
        assert npz["readouts"].shape == (len(conditions), 4 * n_test, 2)
    with np.load(out_dir / "b3a.npz") as npz:
        b3a_names = [str(c) for c in npz["conditions"]]
        assert b3a_names == [
            "baseline",
            "fear",
            "random00",
            "random01",
            "random02",
        ]
        assert npz["option_logits"].shape[0] == len(b3a_names)


def test_run_resumes_without_recomputing_finished_stages(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _make_env(tmp_path, monkeypatch)
    assert wp16_checks.main(env["export_argv"]) == 0
    assert wp16_checks.main(env["run_argv"]) == 0
    first = (env["out_dir"] / "summary.json").read_text("utf-8")

    def must_not_run(*_: object, **__: object) -> object:
        raise AssertionError("finished stage recomputed")

    monkeypatch.setattr(wp13_readout, "forced_choice_readout", must_not_run)
    monkeypatch.setattr(wp16_checks, "residual_norms", must_not_run)
    from llm_fear import wp15_runner

    monkeypatch.setattr(wp15_runner, "run_b3a_condition", must_not_run)

    assert wp16_checks.main(env["run_argv"]) == 0
    assert (env["out_dir"] / "summary.json").read_text("utf-8") == first


def test_run_refuses_wrong_stimuli_sha_before_loading_weights(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _make_env(tmp_path, monkeypatch)
    assert wp16_checks.main(env["export_argv"]) == 0
    argv = list(env["run_argv"])
    argv[argv.index("--expected-stimuli-sha256") + 1] = "0" * 64

    with pytest.raises(SystemExit) as excinfo:
        wp16_checks.main(argv)

    assert excinfo.value.code == 2
    assert env["calls"] == []
