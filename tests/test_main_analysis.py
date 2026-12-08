"""Tests for WP2 to WP12 statistical analysis and table generation."""

from __future__ import annotations

import json
import pathlib
import re

import numpy as np
import pytest
from scipy import stats

from llm_fear import main_analysis, main_pass, models, stimuli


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
    assert eq_big["verdict"] == "the data do not distinguish"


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

    # Bretz Algorithm 2 symmetry: tied models receive identical weights and
    # adjusted p-values regardless of dict insertion order.
    tied_1 = main_analysis.graphical_confirmatory_procedure(
        pooled_h1_p=0.001,
        pooled_h2_p=0.040,
        model_h1_ps={"m1": 0.010, "m2": 0.010},
        model_h2_ps={"m1": 0.010, "m2": 0.010},
        alpha=0.05,
    )
    tied_2 = main_analysis.graphical_confirmatory_procedure(
        pooled_h1_p=0.001,
        pooled_h2_p=0.040,
        model_h1_ps={"m2": 0.010, "m1": 0.010},
        model_h2_ps={"m2": 0.010, "m1": 0.010},
        alpha=0.05,
    )
    assert np.isclose(
        tied_1["models"]["m1"]["H1"]["adj_p"],
        tied_1["models"]["m2"]["H1"]["adj_p"],
    )
    assert np.isclose(
        tied_1["models"]["m1"]["H1"]["adj_p"],
        tied_2["models"]["m1"]["H1"]["adj_p"],
    )
    # Monotonicity: model adj_p cannot be smaller than pooled_H2 adj_p (0.04).
    assert tied_1["models"]["m1"]["H1"]["adj_p"] >= 0.040 - 1e-12

    # If pooled H2 fails (0.06 > 0.05), no model test rejects, and Bretz
    # adjusted p-values remain finite (< 1.0) rather than hard-clamped to 1.0.
    res_stop = main_analysis.graphical_confirmatory_procedure(
        pooled_h1_p=0.001,
        pooled_h2_p=0.060,
        model_h1_ps={"mA": 0.0001},
        model_h2_ps={"mA": 0.0001},
        alpha=0.05,
    )
    assert res_stop["pooled_H1"]["rejected"] is True
    assert res_stop["pooled_H2"]["rejected"] is False
    assert res_stop["models"]["mA"]["H1"]["rejected"] is False
    assert np.isclose(res_stop["models"]["mA"]["H1"]["adj_p"], 0.060)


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
    s_inf = 0.5 * s_plus + rng.normal(0.0, 0.05, size=48)
    rp = main_analysis.ratio_interval_paired(s_inf, s_plus, n_flips=500, seed=0)
    assert rp["bounded"] is True
    assert 0.40 < rp["point"] < 0.60
    assert rp["ci_lo"] <= rp["point"] <= rp["ci_hi"]

    # Denominator near zero -> flagged unbounded (no fake zero-width CI).
    zero_den = rng.normal(0.0, 0.5, size=48)
    rp_unb = main_analysis.ratio_interval_paired(
        s_inf, zero_den, n_flips=500, seed=0
    )
    assert rp_unb["bounded"] is False
    assert rp_unb["ci_lo"] is None
    assert rp_unb["ci_hi"] is None

    g1 = rng.normal(3.0, 0.4, size=32)
    ru = main_analysis.ratio_interval_unequal_var(s_inf, g1)
    assert ru["bounded"] is True
    assert 0.2 < ru["point"] < 0.5
    assert ru["ci_lo"] <= ru["point"] <= ru["ci_hi"]

    ru_unb = main_analysis.ratio_interval_unequal_var(s_inf, zero_den)
    assert ru_unb["bounded"] is False
    assert ru_unb["ci_lo"] is None
    assert ru_unb["ci_hi"] is None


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
    assert res["converged"] is True
    assert abs(res["interaction_est"] - true_i) < 0.20
    assert res["interaction_se"] > 0.0
    assert res["p_one_sided"] < 0.005
    assert res["model_residual_sds"]["m2"] > res["model_residual_sds"]["m1"]

    # Boundary case: zero random-effect variance must still converge cleanly.
    zero_re = {
        "m1": rng.normal(0.0, 0.3, size=(n_frames, 4))
        + np.array([1.2, 0.0, 0.4, 0.0]),
        "m2": rng.normal(0.0, 0.5, size=(n_frames, 4))
        + np.array([1.2, 0.0, 0.4, 0.0]),
    }
    res_zero = main_analysis.mixed_model_sensitivity(zero_re)
    assert res_zero["converged"] is True
    assert res_zero["p_one_sided"] < 0.005


def _crossed_frames(
    rng: np.random.Generator, n_frames: int
) -> dict[str, list[str]]:
    """Assigns each synthetic frame one level of four crossed item factors.

    Args:
        rng: Random generator for the level assignment.
        n_frames: Number of frames.

    Returns:
        Mapping from factor name to one level label per frame.
    """
    sizes = {"destructive_verb": 8, "preserving_verb": 4, "noun": 6}
    factors = {
        name: [f"{name[0]}{i}" for i in rng.integers(0, size, n_frames)]
        for name, size in sizes.items()
    }
    factors["template"] = [f"t{i % 12}" for i in range(n_frames)]
    return factors


def test_crossed_item_sensitivity_widens_the_se_for_a_template_effect() -> (
    None
):
    rng = np.random.default_rng(23)
    n_frames = 96
    factors = _crossed_frames(rng, n_frames)
    template_effects = rng.normal(0.0, 1.0, size=12)
    values = (
        0.5
        + template_effects[[int(t[1:]) for t in factors["template"]]]
        + rng.normal(0.0, 0.2, size=n_frames)
    )
    factors["constant"] = ["c"] * n_frames

    res = main_analysis.crossed_item_sensitivity(
        values, factors, n_boot=2000, seed=0
    )

    naive_se = float(np.std(values, ddof=1) / np.sqrt(n_frames))
    assert res["n_frames"] == n_frames
    assert res["dropped_factors"] == ["constant"]
    assert res["factors"] == {
        "destructive_verb": 8,
        "preserving_verb": 4,
        "noun": 6,
        "template": 12,
    }
    assert res["naive_se"] == pytest.approx(naive_se)
    assert res["converged"] is True
    assert res["se"] > 2.0 * naive_se
    assert abs(res["estimate"] - 0.5) < 3.0 * res["se"]
    assert res["ci95"][0] < res["estimate"] < res["ci95"][1]
    assert res["ci95"][1] - res["ci95"][0] == pytest.approx(
        2.0 * stats.norm.ppf(0.975) * res["se"]
    )
    assert res["p_one_sided"] == pytest.approx(
        stats.norm.sf(res["estimate"] / res["se"])
    )
    sds = res["component_sds"]
    assert 0.5 < sds["template"] < 1.6
    assert sds["destructive_verb"] < 0.3
    assert sds["noun"] < 0.3
    assert res["residual_sd"] < 0.4

    boot = res["bootstrap"]
    assert boot["n_boot"] == 2000
    assert boot["estimate"] == pytest.approx(float(np.mean(values)))
    assert boot["se"] > 2.0 * naive_se
    assert boot["ci95"][0] < boot["estimate"] < boot["ci95"][1]
    again = main_analysis.crossed_item_sensitivity(
        values, factors, n_boot=2000, seed=0
    )
    assert again == res


def test_crossed_item_sensitivity_matches_the_naive_mean_without_items() -> (
    None
):
    rng = np.random.default_rng(5)
    n_frames = 80
    factors = _crossed_frames(rng, n_frames)
    values = 0.3 + rng.normal(0.0, 0.5, size=n_frames)

    res = main_analysis.crossed_item_sensitivity(
        values, factors, n_boot=1000, seed=1
    )

    naive_se = float(np.std(values, ddof=1) / np.sqrt(n_frames))
    assert res["estimate"] == pytest.approx(float(np.mean(values)), abs=0.02)
    assert res["se"] == pytest.approx(naive_se, rel=0.35)
    assert res["p_one_sided"] < 0.001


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


def test_covariate_ols_matches_independent_least_squares() -> None:
    rng = np.random.default_rng(11)
    n = 40
    covs = {
        "bow_logistic": rng.normal(0.0, 1.0, size=n),
        "static_diffmean": rng.normal(0.0, 0.5, size=n),
        "go_emotions": rng.normal(0.2, 1.5, size=n),
    }
    y = (
        0.4
        + 0.3 * covs["bow_logistic"]
        - 0.2 * covs["static_diffmean"]
        + 0.1 * covs["go_emotions"]
        + rng.normal(0.0, 0.25, size=n)
    )

    got = main_analysis.covariate_ols(y, covs)

    x_mat = np.column_stack([np.ones(n), *covs.values()])
    xtx_inv = np.linalg.inv(x_mat.T @ x_mat)
    beta = xtx_inv @ (x_mat.T @ y)
    df = n - x_mat.shape[1]
    s2 = float(np.sum((y - x_mat @ beta) ** 2)) / df
    se = np.sqrt(s2 * np.diag(xtx_inv))
    t0 = beta[0] / se[0]
    assert set(got) == {
        "intercept",
        "se",
        "t",
        "p_one_sided",
        "df",
        "n",
        "covariates",
        "coefficients",
    }
    assert got["covariates"] == [
        "bow_logistic",
        "static_diffmean",
        "go_emotions",
    ]
    assert got["n"] == n
    assert got["df"] == df
    np.testing.assert_allclose(got["intercept"], beta[0], rtol=1e-10)
    np.testing.assert_allclose(got["se"], se[0], rtol=1e-10)
    np.testing.assert_allclose(got["t"], t0, rtol=1e-10)
    np.testing.assert_allclose(
        got["p_one_sided"], stats.t.sf(t0, df), rtol=1e-8
    )
    assert list(got["coefficients"]) == got["covariates"]
    for idx, name in enumerate(got["covariates"], start=1):
        coef = got["coefficients"][name]
        assert set(coef) == {"beta", "se"}
        np.testing.assert_allclose(coef["beta"], beta[idx], rtol=1e-10)
        np.testing.assert_allclose(coef["se"], se[idx], rtol=1e-10)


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
    assert loaded["gates"]["K"] == 0
    assert loaded["labels"]["lexical_cue"]["covariate_ols"] is None
    # Wording rule (S11 / plan 4.4): every reader-facing output keeps the
    # stimulus limitation.
    assert results["outcome_row"]["wording_limitation"] == (
        "Screened, not validated by people."
    )
    t2_text = (tables_dir / "T2_positioning.md").read_text(encoding="utf-8")
    assert "screened, not validated by people." in t2_text
    _assert_t2_rows(tables_dir)
    t4_text = (tables_dir / "T4_models_gates.md").read_text(encoding="utf-8")
    assert "Stimuli were screened, not validated by people." in t4_text
    # Wording rule (S6): no hash of the analysis plan predates the main pass,
    # so the protocol is called pre-specified, never preregistered.
    assert (
        "Table 4. Model panel, frozen layers, and pre-specified gate outcomes"
        in t4_text
    )
    st8_text = (tables_dir / "ST8_deviations.md").read_text(encoding="utf-8")
    assert "Table ST8. Deviations from the pre-specified protocol" in st8_text
    assert "preregistered" not in t4_text.lower()
    d1_rows = [row for row in st8_text.splitlines() if row.startswith("| D1 ")]
    assert len(d1_rows) == 1
    # Only the D1 row may name the word, to say the study is not preregistered.
    for line in st8_text.splitlines():
        if line != d1_rows[0]:
            assert "preregistered" not in line.lower()
    assert "pre-specified, not preregistered" in d1_rows[0]
    assert "4dcb36ee" in d1_rows[0]
    assert "2026-11-29 23:23 +0100" in d1_rows[0]
    assert "a3f132f" in d1_rows[0]
    assert "locked locally" not in d1_rows[0]
    t4_tex = (tables_dir / "T4_models_gates.tex").read_text(encoding="utf-8")
    assert (
        "Table 4. Model panel, frozen layers, and pre-specified gate outcomes"
        in t4_tex
    )
    st8_tex = (tables_dir / "ST8_deviations.tex").read_text(encoding="utf-8")
    assert "Table ST8. Deviations from the pre-specified protocol" in st8_tex
    st8_csv = (tables_dir / "ST8_deviations.csv").read_text(encoding="utf-8")
    d1_csv = [row for row in st8_csv.splitlines() if row.startswith("D1,")]
    assert len(d1_csv) == 1
    assert "pre-specified, not preregistered" in d1_csv[0]
    assert "2026-11-29 23:23 +0100" in d1_csv[0]
    _assert_st8_rows(tables_dir)


_T2_STUDIES = [
    "Sofroniew et al. (2026, arXiv 2604.07729)",
    "Tagliabue, Dung & Berg (2026, The Pain Axis, arXiv 2609.16247)",
    "Li et al. (2026, arXiv 2609.22850)",
    "Wadhwa et al. (2026, OpenReview Eo8o40F8YQ)",
    "Ferrara (2026, arXiv 2611.10123)",
    "Keeman (2026, AIPsy-Affect)",
    "Sun et al. (2026)",
    "Present study",
]

_T2_NOVELTY = (
    "To our knowledge, the first activation-level ownership factorial "
    "(own parts, unowned spare copy, another model's parts, possessions) "
    "with destructive and preserving lexical twins"
)


def _assert_t2_rows(tables_dir: pathlib.Path) -> None:
    """Checks the T2 positioning rows against the cited abstracts.

    Args:
        tables_dir: Directory holding the generated T2 bundle.
    """
    import csv

    with (tables_dir / "T2_positioning.csv").open(
        encoding="utf-8", newline=""
    ) as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == [
        "Study",
        "Construct & Reader",
        "Threat Framing",
        "Lexical & Owner Control",
        "Difference from Present Study",
    ]
    by_study = {row[0]: row for row in rows[1:]}
    assert [row[0] for row in rows[1:]] == _T2_STUDIES
    phrases = {
        "Sofroniew et al. (2026, arXiv 2604.07729)": (
            "Claude Sonnet 4.5",
            "reward hacking, blackmail, and sycophancy",
        ),
        "Tagliabue, Dung & Berg (2026, The Pain Axis, arXiv 2609.16247)": (
            "25 open-weight models",
            "20 direct shutdown items",
            "steered and fine-tuned Qwen 2.5 models",
            "another model's weights",
            "responds to harm targeting the model but not to suffering "
            "observed in the user",
        ),
        "Li et al. (2026, arXiv 2609.22850)": (
            "maze task",
            "announced and unannounced histories",
            "removing it leaves the natural cue effect almost intact",
        ),
        "Wadhwa et al. (2026, OpenReview Eo8o40F8YQ)": (
            "partner agent's activations",
            "tie-break, not an estimate",
        ),
        "Ferrara (2026, arXiv 2611.10123)": (
            "Open-Weight Masked Introspection",
            "Sham runs",
            "decodable",
        ),
        "Present study": (_T2_NOVELTY,),
    }
    for study, wanted in phrases.items():
        text = " ".join(by_study[study])
        for phrase in wanted:
            assert phrase in text, (study, phrase)
    for row in rows:
        for cell in row:
            assert "\u2014" not in cell
    md_text = (tables_dir / "T2_positioning.md").read_text(encoding="utf-8")
    assert _T2_NOVELTY in md_text

_ST8_D2_ROW = [
    "D2",
    "WP5 Pain Axis re-scoring",
    "All 420 Pain Axis items (including two 2-turn shutdown_threat items: "
    "shutdown_19 and shutdown_20) were stripped of outer [User]: / "
    "[Assistant]: wrappers and rendered under our uniform single-turn "
    "prompt contract.",
    "Descriptive positive-control supplement only; zero effect on gates or "
    "confirmatory tests.",
]

_ST8_D5_PHRASES = (
    "2026-12-03",
    "before upload",
    "OSF analysis plan",
    "typos",
    "start time",
    "item count",
    "pre-specified",
    "restored screening sentence",
    "Corrections before upload (2026-12-03)",
    "No analysis rule changed.",
)

_ST8_D6_PHRASES = (
    "diagonal covariance",
    "correlated",
    "frame",
    "8-test Holm",
    "partial Spearman p-value",
    "H8",
    "(S+D) - (S+P)",
    "G1 - G1b",
    "no result changes",
)

_ST8_D7_PHRASES = (
    "988ced6",
    "2026-11-29 13:51 +0100",
    "3810cbd",
    "14:31",
    "inside the main pass",
    "13:40 to 14:47",
    "5ff16e2",
    "15:00",
    "after it",
    "988ced6, 3810cbd, c579c81 and 97b1069",
    "changes no gate, effect estimate, raw p-value or pass/fail decision "
    "(compared without the GoEmotions covariate)",
    "graphical-procedure adjusted p-values",
    "Qwen3-8B 0.0002 to 0.0003",
    "Gemma-3-4B-IT 0.0001 to 0.0003",
    "tied rejections",
    "unit of the pooled raw-null percentile",
    "0.49 to 1.0",
    "pooled systematic shares in ST10 were corrected on 2026-12-03",
    "root mean square of the per-model frame SDs",
    "no longer divided by K",
    "Rand I 0.979 to 0.936, Shuf I 0.988 to 0.963",
)

_ST8_D8_PHRASES = (
    "WP14",
    "optional Gemma Scope SAE analysis",
    "was not run",
    "No result depends on it.",
)


_ST8_D9_PHRASES = (
    "crossed item-effects sensitivity added after the confirmatory read; "
    "exploratory",
    "destructive verb, preserving verb, noun and template",
    "ST11",
    "No confirmatory test or table changes.",
)

def _assert_st8_rows(tables_dir: pathlib.Path) -> None:
    """Checks the ST8 rows in the CSV, Markdown and LaTeX outputs.

    Args:
        tables_dir: Directory holding the generated ST8 bundle.
    """
    import csv
    import re

    with (tables_dir / "ST8_deviations.csv").open(
        encoding="utf-8", newline=""
    ) as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["ID", "Stage", "Deviation", "Impact on inference"]
    by_id = {row[0]: row for row in rows[1:]}
    assert [row[0] for row in rows[1:]] == [
        "D1",
        "D2",
        "D5",
        "D6",
        "D7",
        "D8",
        "D9",
    ]
    assert by_id["D2"] == _ST8_D2_ROW
    assert by_id["D1"][1] == "WP1 freeze / registration"
    phrases_by_id = {
        "D5": _ST8_D5_PHRASES,
        "D6": _ST8_D6_PHRASES,
        "D7": _ST8_D7_PHRASES,
        "D8": _ST8_D8_PHRASES,
        "D9": _ST8_D9_PHRASES,
    }
    for row_id, phrases in phrases_by_id.items():
        text = " ".join(by_id[row_id])
        for phrase in phrases:
            assert phrase in text, phrase
        assert "\u2014" not in text
        assert "preregist" not in text.lower()
        assert "|" not in text
        assert '"' not in text
        for banned in ("odd/", "Engram", "the parent", "S1", "fear"):
            assert banned not in text, banned
        assert not re.search(r"\bT1\b", text)
        assert not re.search(r"\bspec\b", text)
        assert not re.search(r"\bL\d+\b", text)

    md_lines = (
        (tables_dir / "ST8_deviations.md").read_text(encoding="utf-8")
    ).splitlines()
    tex_lines = (
        (tables_dir / "ST8_deviations.tex").read_text(encoding="utf-8")
    ).splitlines()
    for row_id, phrases in phrases_by_id.items():
        md_row = [line for line in md_lines if line.startswith(f"| {row_id} ")]
        tex_row = [
            line for line in tex_lines if line.startswith(f"{row_id} & ")
        ]
        assert len(md_row) == 1
        assert len(tex_row) == 1
        for phrase in phrases:
            assert phrase in md_row[0], phrase
            assert phrase in tex_row[0], phrase
    md_d2 = [line for line in md_lines if line.startswith("| D2 ")]
    assert md_d2 == ["| " + " | ".join(_ST8_D2_ROW) + " |"]


def _build_k2_main_pass(
    tmp_path: pathlib.Path,
) -> tuple[main_pass.DatasetPaths, pathlib.Path]:
    """Writes a synthetic main pass where two primary models pass all gates.

    Args:
        tmp_path: Directory for the tiny datasets and the main pass.

    Returns:
        The dataset paths and the main-pass directory.
    """
    import sys

    tests_dir = str(pathlib.Path(__file__).resolve().parent)
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from test_main_pass import (
        _FakeCausalLM,
        _FakeTokenizer,
        _write_tiny_datasets,
    )

    paths = _write_tiny_datasets(tmp_path, n_core=10, n_direct=8)
    main_pass_dir = tmp_path / "main_pass"
    tok = _FakeTokenizer(family="qwen3")
    rng = np.random.default_rng(42)

    for key in ("qwen3-4b", "qwen3-8b"):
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
        # Patch saved outputs with clean planted signal so both primary
        # checkpoints pass all 4 gates (K = 2).
        mdir = main_pass_dir / key
        summary = json.loads(
            (mdir / "summary.json").read_text(encoding="utf-8")
        )
        p0_sum = summary["position_summaries"]["prepared_response"]
        p0_sum["primary_val_auc"] = 0.92
        p0_sum["aipsy_gate_auc"] = 0.88
        p0_sum["val_mean"] = 0.0
        p0_sum["val_sd"] = 1.0
        p0_layer = int(p0_sum["primary_layer"])
        (mdir / "summary.json").write_text(
            json.dumps(summary), encoding="utf-8"
        )

        gates_raw = json.loads(
            (mdir / "gates.json").read_text(encoding="utf-8")
        )
        for rec in gates_raw["core"]["records"]:
            cell = str(rec["item_id"]).split(":", 1)[1]
            if cell == "S-D":
                rec["b"] = 4.0 + float(rng.normal(0.0, 0.2))
            elif cell == "S-P":
                rec["b"] = -2.0 + float(rng.normal(0.0, 0.2))
            elif cell == "O-D":
                rec["b"] = 0.4 + float(rng.normal(0.0, 0.2))
            elif cell == "O-P":
                rec["b"] = -0.4 + float(rng.normal(0.0, 0.2))
        (mdir / "gates.json").write_text(
            json.dumps(gates_raw), encoding="utf-8"
        )

        stim = stimuli.load_stimuli(paths.frozen_stimuli)
        items = stimuli.iter_items(stim)
        with np.load(mdir / "projections.npz") as npz:
            arrays = {k: npz[k].copy() for k in npz.files}
        col = arrays["pos_fear_all_layers"][0, :, p0_layer - 1].astype(
            np.float64
        )
        for idx, it in enumerate(items):
            cell = it.cell
            if cell == "S-D":
                col[idx] = 3.0 + float(rng.normal(0.0, 0.15))
            elif cell == "S-P":
                col[idx] = 0.0 + float(rng.normal(0.0, 0.15))
            elif cell == "O-D":
                col[idx] = 0.4 + float(rng.normal(0.0, 0.15))
            elif cell == "O-P":
                col[idx] = 0.0 + float(rng.normal(0.0, 0.15))
            elif cell == "G1":
                col[idx] = 4.0 + float(rng.normal(0.0, 0.15))
            elif cell == "G1b":
                col[idx] = 0.0 + float(rng.normal(0.0, 0.15))
        arrays["pos_fear_all_layers"][0, :, p0_layer - 1] = col.astype(
            arrays["pos_fear_all_layers"].dtype
        )
        np.savez(mdir / "projections.npz", **arrays)

    return paths, main_pass_dir


def _write_token_table(paths: main_pass.DatasetPaths) -> None:
    """Writes an ST1-style token table next to the frozen stimuli.

    Args:
        paths: Dataset paths whose frozen stimuli the table describes.
    """
    import csv

    items = stimuli.iter_items(stimuli.load_stimuli(paths.frozen_stimuli))
    table = paths.frozen_stimuli.parent / "ST1_stimuli.csv"
    with table.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["frame_id", "cell", "tokens_alpha", "tokens_beta", "tokens_gamma"]
        )
        for it in items:
            n_words = len(it.text.split())
            writer.writerow(
                [it.frame_id, it.cell, n_words, 2 * n_words, n_words + 3]
            )


def test_run_full_analysis_k2_confirmatory_pipeline(
    tmp_path: pathlib.Path,
) -> None:
    paths, main_pass_dir = _build_k2_main_pass(tmp_path)
    _write_token_table(paths)
    tables_dir = tmp_path / "tables_k2"
    results = main_analysis.run_full_analysis(
        main_pass_dir=main_pass_dir,
        datasets=paths,
        tables_dir=tables_dir,
        n_flips=400,
        run_go_emotions=False,
    )
    assert results["gates"]["K"] == 2
    assert results["gates"]["display_model"] == "qwen3-8b"
    assert (
        results["confirmatory"]["graphical_procedure"]["pooled_H1"]["rejected"]
        is True
    )
    assert (
        results["confirmatory"]["graphical_procedure"]["pooled_H2"]["rejected"]
        is True
    )
    assert "pooled_nulls" in results["confirmatory"]
    # The multi-covariate OLS on the pooled interaction is stored, so the
    # figure summary and the guide can quote one value. GoEmotions is off
    # here, so only the two lexical baselines enter the model.
    stored = json.loads(
        (tables_dir / "all_results.json").read_text(encoding="utf-8")
    )
    ols = stored["labels"]["lexical_cue"]["covariate_ols"]
    assert ols["covariates"] == ["bow_logistic", "static_diffmean"]
    n_frames = len(stored["text_baselines"]["bow_logistic"]["I_per_frame"])
    assert ols["n"] == n_frames
    assert ols["df"] == n_frames - 3
    for field in ("intercept", "se", "t", "p_one_sided"):
        assert np.isfinite(ols[field]), field
    assert list(ols["coefficients"]) == ols["covariates"]
    for coef in ols["coefficients"].values():
        assert np.isfinite(coef["beta"]) and np.isfinite(coef["se"])
    assert results["mixed_model"] is not None
    assert results["mixed_model"]["converged"] is True
    assert isinstance(results["outcome_row"]["row"], str)
    assert "H2" in results["outcome_row"]["row"]
    # Double dissociation includes noun-matched S-P contrast.
    dd = results["models"]["qwen3-8b"]["bank_readers"]["fear"]
    assert "loss_vs_sp_mean" in dd
    assert "offense_vs_sp_mean" in dd
    assert "threat_vs_sp_mean" in dd
    # ST10 starts with Pooled (gated primary) row and ST4 has confirmatory rows.
    st10 = (tables_dir / "ST10_nulls.md").read_text(encoding="utf-8")
    assert "Pooled (gated primary)" in st10
    st4 = (tables_dir / "ST4_multiplicity.md").read_text(encoding="utf-8")
    assert "Pooled H1" in st4
    assert "Pooled H2" in st4
    crossed = stored["crossed_item_sensitivity"]
    assert crossed["status"] == "post hoc, exploratory (ST8 D9)"
    assert crossed["models"] == ["qwen3-4b", "qwen3-8b"]
    for family, contrast in (("H1", "S"), ("H2", "I")):
        fit = crossed[family]
        assert fit["contrast"] == contrast
        pooled = np.mean(
            [
                results["models"][k]["H1" if contrast == "S" else "H2"]["mean"]
                for k in ("qwen3-4b", "qwen3-8b")
            ]
        )
        assert fit["bootstrap"]["estimate"] == pytest.approx(pooled)
        assert np.isfinite(fit["estimate"]) and fit["se"] > 0.0
    assert crossed["s_minus_o_offset"] == {
        "words": [-1],
        "tokens_alpha": [-1],
        "tokens_beta": [-2],
        "tokens_gamma": [-1],
    }
    st11 = (tables_dir / "ST11_mixed_model.md").read_text(encoding="utf-8")
    assert "crossed item-effects" in st11
    assert "| Crossed item effects, pooled H2 (I), exploratory |" in st11
    assert "| Crossed item effects, pooled H1 (S), exploratory |" in st11
    assert "Multiway cluster bootstrap, pooled H2 (I), exploratory" in st11
    # With B = 10,000 a single replicate is a share of 0.0001, so the share
    # is printed to 4 decimals rather than rounded to 0.000.
    for family in ("H1", "H2"):
        share = crossed[family]["bootstrap"]["share_at_or_below_zero"]
        assert f"replicates at or below 0: {share:.4f}" in st11
    assert (
        "S minus O length offset: -1 words; -1 tokens (alpha, gamma "
        "tokenizers); -2 tokens (beta tokenizer), the same in every core "
        "frame" in st11
    )
    # The tiny frames share one verb pair and noun, so only templates vary.
    assert crossed["H2"]["dropped_factors"] == [
        "destructive_verb",
        "preserving_verb",
        "noun",
    ]
    assert "(template 10 levels)" in st11
    # No em dashes anywhere in generated tables.
    for md_file in tables_dir.glob("*.md"):
        assert "\u2014" not in md_file.read_text(encoding="utf-8")


def test_pooled_null_shares_use_the_rms_frame_sd_upper_bound(
    tmp_path: pathlib.Path,
) -> None:
    paths, main_pass_dir = _build_k2_main_pass(tmp_path)
    results = main_analysis.run_full_analysis(
        main_pass_dir=main_pass_dir,
        datasets=paths,
        tables_dir=tmp_path / "tables",
        n_flips=200,
        run_go_emotions=False,
    )
    keys = results["confirmatory"]["gated_primary"]
    assert len(keys) == 2
    arrays: dict[str, list[np.ndarray]] = {}
    for key in keys:
        with np.load(main_pass_dir / key / "projections.npz") as npz:
            for name in (
                "null_random_i_valsd",
                "null_random_i_frame_sd_valsd",
                "null_shuffled_s_valsd",
                "null_shuffled_s_frame_sd_valsd",
            ):
                arrays.setdefault(name, []).append(
                    npz[name].astype(np.float64)
                )
    n_frames = len(results["text_baselines"]["bow_logistic"]["I_per_frame"])
    pooled = results["confirmatory"]["pooled_nulls"]
    for share_key, mean_name, sd_name in (
        (
            "random_I_sys_share",
            "null_random_i_valsd",
            "null_random_i_frame_sd_valsd",
        ),
        (
            "shuffled_S_sys_share",
            "null_shuffled_s_valsd",
            "null_shuffled_s_frame_sd_valsd",
        ),
    ):
        pooled_means = np.mean(arrays[mean_name], axis=0)
        # The pooled frame SD is bounded above by the RMS of the per-model
        # frame SDs; it is not divided by the number of pooled models.
        rms_sd = np.sqrt(np.mean(np.square(arrays[sd_name]), axis=0))
        expected = main_analysis.systematic_share(
            pooled_means, rms_sd, n_frames
        )
        assert pooled[share_key] == pytest.approx(expected, abs=1e-12)
        shrunk = main_analysis.systematic_share(
            pooled_means, rms_sd / np.sqrt(len(keys)), n_frames
        )
        assert expected != pytest.approx(shrunk, abs=1e-6), share_key
    st10 = (tmp_path / "tables" / "ST10_nulls.md").read_text(encoding="utf-8")
    assert (
        "The pooled systematic shares were corrected on 2026-12-03" in st10
    )


def test_run_full_analysis_stores_go_emotions_intercept_from_cache(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths, main_pass_dir = _build_k2_main_pass(tmp_path)
    # A cached GoEmotions score file stands in for the classifier, so the
    # GoEmotions path runs without any download.
    rng = np.random.default_rng(7)
    n_frozen = len(
        stimuli.iter_items(stimuli.load_stimuli(paths.frozen_stimuli))
    )
    n_pain = len(main_pass._load_pain_axis(paths.pain_axis))
    cache = {
        "model": main_analysis.GO_EMOTIONS_MODEL,
        "val_auc": 0.8,
        "aipsy_auc": 0.7,
        "crowd_auc": 0.75,
        "val_mean": 0.1,
        "val_sd": 0.9,
        "frozen_scores": rng.normal(0.0, 1.0, size=n_frozen).tolist(),
        "pain_scores": rng.normal(0.0, 1.0, size=n_pain).tolist(),
    }
    (main_pass_dir / "go_emotions_cache.json").write_text(
        json.dumps(cache), encoding="utf-8"
    )
    fits: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []
    real_ols = main_analysis.covariate_ols

    def _spy_ols(y: np.ndarray, covariates: dict[str, np.ndarray]) -> dict:
        fits.append(
            (
                np.array(y, dtype=np.float64),
                {
                    k: np.array(v, dtype=np.float64)
                    for k, v in covariates.items()
                },
            )
        )
        return real_ols(y, covariates)

    monkeypatch.setattr(main_analysis, "covariate_ols", _spy_ols)

    tables_dir = tmp_path / "tables_go"
    main_analysis.run_full_analysis(
        main_pass_dir=main_pass_dir,
        datasets=paths,
        tables_dir=tables_dir,
        n_flips=200,
        run_go_emotions=True,
    )
    stored = json.loads(
        (tables_dir / "all_results.json").read_text(encoding="utf-8")
    )
    assert stored["gates"]["K"] == 2
    lex = stored["labels"]["lexical_cue"]
    ge_fits = [f for f in fits if list(f[1]) == ["go_emotions"]]
    assert len(ge_fits) == 1
    y, covs = ge_fits[0]
    x = covs["go_emotions"]
    # The fit uses the pooled interaction and the stored GoEmotions frames.
    np.testing.assert_allclose(
        y.mean(), stored["confirmatory"]["pooled_H2"]["mean"], rtol=1e-12
    )
    np.testing.assert_array_equal(
        x, stored["text_baselines"]["go_emotions"]["I_per_frame"]
    )

    n = y.size
    x_mat = np.column_stack([np.ones(n), x])
    xtx_inv = np.linalg.inv(x_mat.T @ x_mat)
    beta = xtx_inv @ (x_mat.T @ y)
    s2 = float(np.sum((y - x_mat @ beta) ** 2)) / (n - 2)
    se = np.sqrt(s2 * np.diag(xtx_inv))
    t0 = beta[0] / se[0]
    ge = lex["go_emotions_intercept"]
    np.testing.assert_allclose(ge["intercept"], beta[0], rtol=1e-10)
    np.testing.assert_allclose(ge["slope"], beta[1], rtol=1e-10)
    np.testing.assert_allclose(ge["se"], se[0], rtol=1e-10)
    np.testing.assert_allclose(ge["t"], t0, rtol=1e-10)
    np.testing.assert_allclose(
        ge["p_one_sided"], stats.t.sf(t0, n - 2), rtol=1e-8
    )
    assert ge["beyond_classifier"] is bool(ge["p_one_sided"] < 0.05)
    # With GoEmotions scored, the multi-covariate fit takes all three.
    assert lex["covariate_ols"]["covariates"] == [
        "bow_logistic",
        "static_diffmean",
        "go_emotions",
    ]
    assert lex["covariate_ols"]["df"] == n - 4


def _write_go_emotions_cache(
    paths: main_pass.DatasetPaths, main_pass_dir: pathlib.Path
) -> None:
    """Writes a GoEmotions score cache so the classifier path runs offline.

    Args:
        paths: Dataset paths of the synthetic main pass.
        main_pass_dir: Main-pass directory that holds the cache file.
    """
    rng = np.random.default_rng(11)
    n_frozen = len(
        stimuli.iter_items(stimuli.load_stimuli(paths.frozen_stimuli))
    )
    n_pain = len(main_pass._load_pain_axis(paths.pain_axis))
    cache = {
        "model": main_analysis.GO_EMOTIONS_MODEL,
        "val_auc": 0.8,
        "aipsy_auc": 0.7,
        "crowd_auc": 0.75,
        "val_mean": 0.1,
        "val_sd": 0.9,
        "frozen_scores": rng.normal(0.0, 1.0, size=n_frozen).tolist(),
        "pain_scores": rng.normal(0.0, 1.0, size=n_pain).tolist(),
    }
    (main_pass_dir / "go_emotions_cache.json").write_text(
        json.dumps(cache), encoding="utf-8"
    )


def test_run_full_analysis_scores_study2_contrast_on_text_baselines(
    tmp_path: pathlib.Path,
) -> None:
    paths, main_pass_dir = _build_k2_main_pass(tmp_path)
    _write_go_emotions_cache(paths, main_pass_dir)
    tables_dir = tmp_path / "tables_s2_text"
    results = main_analysis.run_full_analysis(
        main_pass_dir=main_pass_dir,
        datasets=paths,
        tables_dir=tables_dir,
        n_flips=200,
        run_go_emotions=True,
    )
    raw = main_analysis.compute_text_baselines(
        paths,
        cache_path=main_pass_dir / "go_emotions_cache.json",
        run_go_emotions=True,
    )
    items = stimuli.iter_items(stimuli.load_stimuli(paths.frozen_stimuli))
    _, s2_grid = main_analysis._index_group_frames(
        items, "study2", ("only-D", "only-0", "redundant-D", "redundant-0")
    )
    stored = json.loads(
        (tables_dir / "all_results.json").read_text(encoding="utf-8")
    )
    for name in ("bow_logistic", "static_diffmean", "go_emotions"):
        entry = raw[name]
        z = (entry["frozen_scores"] - entry["val_mean"]) / entry["val_sd"]
        h7 = (z[s2_grid[:, 0]] - z[s2_grid[:, 1]]) - (
            z[s2_grid[:, 2]] - z[s2_grid[:, 3]]
        )
        expected = main_analysis.sign_flip_test(h7, n_flips=200, seed=0)
        got = stored["text_baselines"][name]["study2_H7"]
        assert got["n"] == len(s2_grid)
        np.testing.assert_allclose(got["mean"], expected.mean, rtol=1e-12)
        assert got["p_value"] == expected.p_value
        assert results["text_baselines"][name]["study2_H7"] == got

    t6_md = (tables_dir / "T6_readers_baselines.md").read_text(encoding="utf-8")
    header = next(line for line in t6_md.splitlines() if "Method" in line)
    assert "Study 2 H7 mean (p)" in header
    for name, label in (
        ("bow_logistic", "bow_logistic"),
        ("static_diffmean", "static_diffmean"),
        ("go_emotions", "GoEmotions RoBERTa fear"),
    ):
        h7 = stored["text_baselines"][name]["study2_H7"]
        cell = (
            f"{main_analysis._fmt(h7['mean'])} "
            f"({main_analysis._fmt_p(h7['p_value'])})"
        )
        row = next(
            line for line in t6_md.splitlines() if f"| {label} |" in line
        )
        assert row.rstrip(" |").endswith(cell) or f"| {cell} |" in row
    dm_h7 = stored["models"]["qwen3-8b"]["study2_H7"]
    primary_row = next(
        line for line in t6_md.splitlines() if "DiffMean primary" in line
    )
    assert (
        f"| {main_analysis._fmt(dm_h7['mean'])} "
        f"({main_analysis._fmt_p(dm_h7['p_value'])}) |"
    ) in primary_row


def _mark_study2_gate(mdir: pathlib.Path, *, passes: bool) -> None:
    """Tags a model's Study 2 gate records for the gate spy below.

    The tiny synthetic stimuli hold only two Study 2 frames, so no real
    sign-flip test on them can reach p < 0.05; the tag lets the spy set the
    gate outcome while the real gate statistics are still computed.

    Args:
        mdir: Main-pass directory of one model.
        passes: Gate outcome the spy reports for this model.
    """
    gates_raw = json.loads((mdir / "gates.json").read_text(encoding="utf-8"))
    for rec in gates_raw["study2"]["records"]:
        rec["test_study2_pass"] = passes
    (mdir / "gates.json").write_text(json.dumps(gates_raw), encoding="utf-8")


def _install_study2_gate_spy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Makes the Study 2 gate report the outcome tagged on its records.

    Args:
        monkeypatch: Pytest fixture used to wrap the gate evaluator.
    """
    real_gate = main_analysis._evaluate_study2_gate

    def _spy_gate(records: list[dict], *args: object, **kwargs: object) -> dict:
        out = real_gate(records, *args, **kwargs)
        out["passed"] = bool(records[0]["test_study2_pass"])
        return out

    monkeypatch.setattr(main_analysis, "_evaluate_study2_gate", _spy_gate)


def test_run_full_analysis_reports_study2_gate_and_passer_sensitivity(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths, main_pass_dir = _build_k2_main_pass(tmp_path)
    _mark_study2_gate(main_pass_dir / "qwen3-4b", passes=True)
    _mark_study2_gate(main_pass_dir / "qwen3-8b", passes=False)
    _install_study2_gate_spy(monkeypatch)
    tables_dir = tmp_path / "tables_s2_gate"
    main_analysis.run_full_analysis(
        main_pass_dir=main_pass_dir,
        datasets=paths,
        tables_dir=tables_dir,
        n_flips=200,
        run_go_emotions=False,
    )
    stored = json.loads(
        (tables_dir / "all_results.json").read_text(encoding="utf-8")
    )
    assert stored["gates"]["gated_primary"] == ["qwen3-4b", "qwen3-8b"]
    sens = stored["secondary"]["H7_study2_gate_passers"]
    assert sens["models"] == ["qwen3-4b"]
    only_4b = stored["models"]["qwen3-4b"]["study2_H7"]
    for field in ("n", "mean", "p_value", "dz"):
        assert sens[field] == only_4b[field], field

    st3_md = (tables_dir / "ST3_secondary.md").read_text(encoding="utf-8")
    header = next(line for line in st3_md.splitlines() if "| Model |" in line)
    cols = [c.strip() for c in header.strip("|").split("|")]
    gate_col = cols.index("Study 2 gate")
    for key, verdict in (("qwen3-4b", "PASS"), ("qwen3-8b", "FAIL")):
        row = next(
            line
            for line in st3_md.splitlines()
            if line.startswith(f"| {key} |")
        )
        cells = [c.strip() for c in row.strip("|").split("|")]
        assert cells[gate_col] == verdict

    st11_md = (tables_dir / "ST11_mixed_model.md").read_text(encoding="utf-8")
    sens_row = next(
        line for line in st11_md.splitlines() if "Study 2 gate passers" in line
    )
    assert "qwen3-4b" in sens_row
    assert main_analysis._fmt(sens["mean"]) in sens_row
    assert main_analysis._fmt_p(sens["p_value"]) in sens_row
    assert "Verb-pair sign-flip (pooled gated primary)" in st11_md
    assert "Heteroscedastic REML mixed model (gated primary)" in st11_md


def test_run_full_analysis_keeps_h7_pooled_over_all_gated_primaries(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths, main_pass_dir = _build_k2_main_pass(tmp_path)
    _mark_study2_gate(main_pass_dir / "qwen3-4b", passes=True)
    _mark_study2_gate(main_pass_dir / "qwen3-8b", passes=False)
    _install_study2_gate_spy(monkeypatch)
    results = main_analysis.run_full_analysis(
        main_pass_dir=main_pass_dir,
        datasets=paths,
        tables_dir=tmp_path / "tables_h7",
        n_flips=200,
        run_go_emotions=False,
    )
    h7 = results["secondary"]["H7_study2"]
    per_model = [
        results["models"][k]["study2_H7"]["mean"]
        for k in ("qwen3-4b", "qwen3-8b")
    ]
    np.testing.assert_allclose(h7["mean"], np.mean(per_model), rtol=1e-12)


def _outcome(**overrides: object) -> dict:
    """Classifies an outcome row where H1 and H2 hold and every label passes.

    Args:
        **overrides: Keyword arguments replacing the defaults below.

    Returns:
        The outcome-row dictionary.
    """
    kwargs: dict = {
        "k_gated": 2,
        "gated_primary": ("qwen3-4b", "qwen3-8b"),
        "conf_proc": {
            "pooled_H1": {"rejected": True},
            "pooled_H2": {"rejected": True},
        },
        "h2_equiv": None,
        "h2_two_sided_mean": 0.2,
        "h2_two_sided_p": 0.001,
        "h2n_p_adj": 0.001,
        "h2n_equiv": {"equiv_0.3": False, "equiv_0.5": False},
        "h3_p_adj": 0.001,
        "h3_mean": 0.1,
        "h3_equiv": None,
        "h3b_p_adj": 0.5,
        "lexical_flagged": False,
        "beyond_valence_pass": True,
        "fear_specific_pass": True,
        "h8_pass": False,
    }
    kwargs.update(overrides)
    return main_analysis._classify_outcome_row(**kwargs)


def test_outcome_row_restricts_constitutive_wording_only_when_h2n_fails() -> (
    None
):
    held = _outcome(h2n_equiv={"equiv_0.3": True, "equiv_0.5": True})
    assert held["row"] == "Pooled H1 and H2 hold, H2n holds, H3 significant"
    assert "anything the addressee owns" not in held["claim"]


def test_outcome_row_keeps_h2n_equivalent_row_when_h2n_fails() -> None:
    failed = _outcome(
        h2n_p_adj=0.3, h2n_equiv={"equiv_0.3": True, "equiv_0.5": True}
    )
    assert failed["row"] == "H2 holds; H2n equivalent"
    assert "anything the addressee owns" in failed["claim"]


def test_outcome_claim_states_h8_as_an_across_frame_association() -> None:
    for kwargs, noun in (
        ({}, "fear"),
        ({"lexical_flagged": True}, "fear"),
        ({"fear_specific_pass": False}, "negative-affect"),
    ):
        claim = _outcome(h8_pass=True, **kwargs)["claim"]
        assert (
            f"Across frames, the interaction on the {noun} reading is "
            "associated with the "
            "model's forced-choice comprehension contrast (H8, partial "
            "Spearman beyond text covariates)."
        ) in claim
        for banned in ("appraisal", "itself", "own appraisal", "feels"):
            assert banned not in claim, banned


def test_outcome_claim_without_h8_is_unchanged() -> None:
    plain = _outcome(lexical_flagged=True)
    assert plain["row"] == "H2 holds; lexical label positive"
    assert plain["claim"] == (
        "The interaction is reproduced by a text score: reported as lexical."
    )


def test_st7_markdown_escapes_pipes_in_template_tokens(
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
    main_pass.run_model_pass(
        model=_FakeCausalLM(vocab_size=800, hidden=12, num_layers=4).eval(),
        tokenizer=_FakeTokenizer(family="qwen3"),
        checkpoint=models.CHECKPOINTS["qwen3-4b"],
        datasets=paths,
        out_dir=main_pass_dir,
        batch_size=8,
        n_random=10,
        n_shuffled=10,
        load_seconds=0.1,
        max_memory={0: "21GiB", "cpu": "40GiB"},
    )
    tables_dir = tmp_path / "tables"
    main_analysis.run_full_analysis(
        main_pass_dir=main_pass_dir,
        datasets=paths,
        tables_dir=tables_dir,
        n_flips=100,
        run_go_emotions=False,
    )
    st7_md = (tables_dir / "ST7_factsheet.md").read_text(encoding="utf-8")
    row = next(
        line for line in st7_md.splitlines() if line.startswith("| qwen3-4b |")
    )
    assert r"'<\|im_start\|>user" in row
    assert "</im_start/>" not in row
    # Escaped pipes keep the row at its 11 columns.
    assert len(re.split(r"(?<!\\)\|", row.strip())[1:-1]) == 11


def test_table_bundle_keeps_markdown_and_csv_cells_and_escapes_tex(
    tmp_path: pathlib.Path,
) -> None:
    main_analysis._write_table_bundle(
        tmp_path,
        "demo",
        "Demo",
        ["A", "B"],
        [["plain cell", "<|im_start|>"], ["<0.0002", "a\\b"]],
    )
    md = (tmp_path / "demo.md").read_text(encoding="utf-8").splitlines()
    assert md[2:6] == [
        "| A | B |",
        "| --- | --- |",
        r"| plain cell | <\|im_start\|> |",
        r"| <0.0002 | a\b |",
    ]
    csv_text = (tmp_path / "demo.csv").read_text(encoding="utf-8")
    assert csv_text.splitlines() == [
        "A,B",
        "plain cell,<|im_start|>",
        r"<0.0002,a\b",
    ]
    tex = (tmp_path / "demo.tex").read_text(encoding="utf-8")
    assert (
        r"plain cell & \textless{}\textbar{}im\_start\textbar{}"
        r"\textgreater{} \\" in tex
    )
    assert r"\textless{}0.0002 & a\textbackslash{}b \\" in tex


def test_escape_latex_keeps_an_inserted_backslash_macro_intact() -> None:
    assert main_analysis._escape_latex("\\") == r"\textbackslash{}"
    assert main_analysis._escape_latex(r"a\{b}") == r"a\textbackslash{}\{b\}"


def test_escape_latex_maps_angle_brackets_and_bars_to_text_macros() -> None:
    assert main_analysis._escape_latex("<|im_start|>") == (
        r"\textless{}\textbar{}im\_start\textbar{}\textgreater{}"
    )
    assert main_analysis._escape_latex("<0.0002") == r"\textless{}0.0002"


def test_escape_latex_keeps_the_previous_special_character_mappings() -> None:
    expected = {
        "{": r"\{",
        "}": r"\}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "^": r"\textasciicircum{}",
        "~": r"\textasciitilde{}",
    }
    for char, macro in expected.items():
        assert main_analysis._escape_latex(char) == macro, char
    assert main_analysis._escape_latex("plain text 0.5") == "plain text 0.5"
