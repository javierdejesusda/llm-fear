"""Tests for WP2 to WP12 statistical analysis and table generation."""

from __future__ import annotations

import json
import pathlib

import numpy as np

from llm_fear import main_analysis, main_pass, models


def test_sign_flip_and_relative_equivalence_detect_signal_and_null() -> None:
    rng = np.random.default_rng(0)
    strong = rng.normal(0.8, 0.3, size=80)
    res_strong = main_analysis.sign_flip_test(
        strong, alternative="greater", n_flips=2000, seed=0
    )
    assert res_strong.p_value < 0.005
    assert res_strong.dz > 1.5
    assert res_strong.lcb_95 > 0.5

    # Interaction near zero relative to large self effect -> equivalent at 0.3.
    self_eff = rng.normal(2.0, 0.2, size=80)
    tiny_int = rng.normal(0.0, 0.1, size=80)
    eq = main_analysis.relative_equivalence_test(
        tiny_int,
        self_eff,
        c_values=(0.3, 0.5),
        alpha=0.05,
        n_flips=1000,
        seed=0,
    )
    assert eq["equiv_0.3"] is True
    assert eq["equiv_0.5"] is True
    assert eq["verdict"] == "negligible (c=0.3)"

    # Large interaction -> not equivalent at 0.3 or 0.5.
    big_int = rng.normal(1.2, 0.2, size=80)
    eq_big = main_analysis.relative_equivalence_test(
        big_int, self_eff, c_values=(0.3, 0.5), alpha=0.05, n_flips=1000, seed=0
    )
    assert eq_big["equiv_0.3"] is False
    assert eq_big["equiv_0.5"] is False
    assert eq_big["verdict"] == "not equivalent"


def test_graphical_confirmatory_procedure_propagates_weights_exact() -> None:
    # Pooled H1 & H2 reject -> weight splits 1/3 each across 3 models.
    # Model A rejects H1 & H2 -> its 1/3 splits equally to B and C (each 1/2).
    # Model B rejects H1 (p=0.02 <= 0.5*0.05=0.025) & H2 (p=0.02) -> passes all
    # weight to C (weight 1.0), allowing C's H1 (p=0.04 <= 0.05) to reject!
    res = main_analysis.graphical_confirmatory_procedure(
        pooled_h1_p=0.001,
        pooled_h2_p=0.002,
        model_h1_ps={"mA": 0.001, "mB": 0.020, "mC": 0.040},
        model_h2_ps={"mA": 0.002, "mB": 0.020, "mC": 0.200},
        alpha=0.05,
    )
    assert res["pooled_H1"]["rejected"] is True
    assert res["pooled_H2"]["rejected"] is True
    assert res["models"]["mA"]["H1"]["rejected"] is True
    assert res["models"]["mA"]["H2"]["rejected"] is True
    assert res["models"]["mB"]["H1"]["rejected"] is True
    assert res["models"]["mB"]["H2"]["rejected"] is True
    assert res["models"]["mC"]["H1"]["rejected"] is True
    assert res["models"]["mC"]["H2"]["rejected"] is False

    # If pooled H2 fails, no model test can reject regardless of tiny p-values.
    res_stop = main_analysis.graphical_confirmatory_procedure(
        pooled_h1_p=0.001,
        pooled_h2_p=0.20,
        model_h1_ps={"mA": 0.0001},
        model_h2_ps={"mA": 0.0001},
        alpha=0.05,
    )
    assert res_stop["pooled_H1"]["rejected"] is True
    assert res_stop["pooled_H2"]["rejected"] is False
    assert res_stop["models"]["mA"]["H1"]["rejected"] is False


def test_holm_stepdown_and_max_stat_map_and_ratio_intervals() -> None:
    adj = main_analysis.holm_stepdown({"a": 0.005, "b": 0.02, "c": 0.04})
    assert np.isclose(adj["a"], 0.015)
    assert np.isclose(adj["b"], 0.040)
    assert np.isclose(adj["c"], 0.040)

    rng = np.random.default_rng(3)
    grid = rng.normal(0.0, 0.5, size=(40, 4, 5))
    grid[:, 2, 3] += 2.0
    p_map = main_analysis.max_statistic_sign_flip_map(grid, n_flips=500, seed=0)
    assert p_map.shape == (4, 5)
    assert p_map[2, 3] < 0.01
    assert p_map[0, 0] > 0.05

    s_plus = rng.normal(2.0, 0.2, size=48)
    s_inf = 0.5 * s_plus + rng.normal(0.0, 0.1, size=48)
    rp = main_analysis.ratio_interval_paired(s_inf, s_plus, n_flips=500, seed=0)
    assert 0.35 < rp["point"] < 0.65
    assert rp["ci_lo"] <= 0.5 <= rp["ci_hi"]

    g1 = rng.normal(3.0, 0.4, size=48)
    ru = main_analysis.ratio_interval_unequal_var(s_inf, g1)
    assert 0.2 < ru["point"] < 0.5
    assert ru["ci_lo"] <= ru["point"] <= ru["ci_hi"]


def test_mixed_model_recovers_interaction_with_heteroscedasticity() -> None:
    rng = np.random.default_rng(17)
    n_frames = 60
    true_i = 0.65
    frame_re = rng.normal(0.0, 0.4, size=(n_frames, 4))
    # Two models with very different residual variances (0.15 vs 0.60).
    # Cells: S-D, S-P, O-D, O-P; Interaction = (S-D - S-P) - (O-D - O-P).
    model_arrays: dict[str, np.ndarray] = {}
    for m_name, eps_sd in (("m1", 0.15), ("m2", 0.60)):
        arr = np.zeros((n_frames, 4), dtype=np.float64)
        base_means = np.array([1.0 + true_i, 0.2, 0.8, 0.0])
        for c in range(4):
            arr[:, c] = (
                base_means[c]
                + frame_re[:, 0]
                + (0.5 if c in (0, 2) else -0.5) * frame_re[:, 1]
                + (0.5 if c in (0, 1) else -0.5) * frame_re[:, 2]
                + (0.25 if c in (0, 3) else -0.25) * frame_re[:, 3]
                + rng.normal(0.0, eps_sd, size=n_frames)
            )
        model_arrays[m_name] = arr

    res = main_analysis.mixed_model_sensitivity(model_arrays)
    assert abs(res["interaction_est"] - true_i) < 0.20
    assert res["interaction_se"] > 0.0
    assert res["p_one_sided"] < 0.005
    assert res["model_residual_sds"]["m2"] > res["model_residual_sds"]["m1"]


def test_systematic_share_and_partial_spearman_coupling() -> None:
    rng = np.random.default_rng(9)
    n_frames = 100
    # Pure systematic variance: frame SDs tiny compared to cross-dir spread.
    means = rng.normal(0.0, 0.5, size=500)
    fsds = np.full(500, 0.2)
    share = main_analysis.systematic_share(means, fsds, n_frames)
    assert share > 0.95

    x = rng.normal(0.0, 1.0, size=60)
    cov = rng.normal(0.0, 1.0, size=(60, 2))
    y = 0.6 * x + 0.5 * cov[:, 0] + rng.normal(0.0, 0.3, size=60)
    sp = main_analysis.spearman_permutation_test(x, y, n_perms=500, seed=0)
    assert sp["rho"] > 0.4 and sp["p_value"] < 0.01
    psp = main_analysis.partial_spearman_permutation_test(
        x, y, cov, n_perms=500, seed=0
    )
    assert psp["partial_rho"] > 0.5 and psp["p_value"] < 0.01


def test_run_full_analysis_emits_all_tables_from_synthetic_main_pass(
    tmp_path: pathlib.Path,
) -> None:
    import sys

    tests_dir = str(pathlib.Path(__file__).resolve().parent)
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from test_main_pass import (
        _FakeCausalLM,
        _FakeTokenizer,
        _write_tiny_datasets,
    )

    paths = _write_tiny_datasets(tmp_path)
    main_pass_dir = tmp_path / "main_pass"
    tok = _FakeTokenizer(family="qwen3")
    for key in ("qwen3-4b", "qwen3-4b-base"):
        cp = models.CHECKPOINTS[key]
        m = _FakeCausalLM(vocab_size=800, hidden=12, num_layers=4).eval()
        main_pass.run_model_pass(
            model=m,
            tokenizer=tok,
            checkpoint=cp,
            datasets=paths,
            out_dir=main_pass_dir,
            batch_size=8,
            n_random=10,
            n_shuffled=10,
            load_seconds=0.1,
            max_memory={0: "21GiB", "cpu": "40GiB"},
        )

    tables_dir = tmp_path / "tables"
    results = main_analysis.run_full_analysis(
        main_pass_dir=main_pass_dir,
        datasets=paths,
        tables_dir=tables_dir,
        n_flips=200,
        run_go_emotions=False,
    )
    assert "gates" in results
    assert "confirmatory" in results
    assert "secondary" in results
    assert "text_baselines" in results
    assert "outcome_row" in results
    assert (tables_dir / "all_results.json").exists()
    for tbl in (
        "T2_positioning",
        "T4_models_gates",
        "T5_confirmatory",
        "T6_readers_baselines",
        "ST3_secondary",
        "ST4_multiplicity",
        "ST5_layer_position",
        "ST6_power",
        "ST7_factsheet",
        "ST8_deviations",
        "ST9_external_sets",
        "ST10_nulls",
        "ST11_mixed_model",
    ):
        assert (tables_dir / f"{tbl}.md").exists(), f"Missing {tbl}.md"
        assert (tables_dir / f"{tbl}.tex").exists(), f"Missing {tbl}.tex"
        assert (tables_dir / f"{tbl}.csv").exists(), f"Missing {tbl}.csv"
    # Verify JSON is valid and finite.
    loaded = json.loads(
        (tables_dir / "all_results.json").read_text(encoding="utf-8")
    )
    assert loaded["gates"]["K"] in (0, 1, 2, 3)
