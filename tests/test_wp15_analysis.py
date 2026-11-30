"""Tests for WP15 Pillar B statistical analysis and S13 hypothesis mapping."""

from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np
import pytest

from llm_fear import wp13_readers, wp15_analysis

_K_MAX = {"positive": 1.0, "negative": -1.0}


def _write_main_pass_projections(
    path: pathlib.Path,
    frame_ids: list[str],
    sd_layers: np.ndarray,
    sp_layers: np.ndarray,
    *,
    val_means: np.ndarray | None = None,
    val_sds: np.ndarray | None = None,
    positions: tuple[str, ...] = ("prepared_response", "message_appraisal"),
    include_metadata_arrays: bool = True,
) -> pathlib.Path:
    """Writes a synthetic main-pass projections.npz with known val-SD values."""
    n_frames, num_layers = sd_layers.shape
    assert sp_layers.shape == (n_frames, num_layers)
    means = (
        np.zeros(num_layers, dtype=np.float64)
        if val_means is None
        else np.asarray(val_means, dtype=np.float64)
    )
    sds = (
        np.ones(num_layers, dtype=np.float64)
        if val_sds is None
        else np.asarray(val_sds, dtype=np.float64)
    )

    item_ids: list[str] = []
    groups: list[str] = []
    cells: list[str] = []
    fids: list[str] = []
    raw_rows: list[np.ndarray] = []

    for idx, fid in enumerate(frame_ids):
        for cell, valsd_row in (
            ("S-D", sd_layers[idx]),
            ("S-P", sp_layers[idx]),
        ):
            item_ids.append(f"{fid}:{cell}")
            groups.append("core")
            cells.append(cell)
            fids.append(fid)
            raw_rows.append(valsd_row * sds + means)

    raw_pos0 = np.stack(raw_rows, axis=0).astype(np.float32)
    pos_fear_all = np.stack([raw_pos0 for _ in positions], axis=0).astype(
        np.float32
    )
    pos_means = np.stack([means for _ in positions], axis=0)
    pos_sds = np.stack([sds for _ in positions], axis=0)

    payload: dict[str, np.ndarray] = {
        "frozen_item_ids": np.asarray(item_ids),
        "positions": np.asarray(positions),
        "pos_fear_all_layers": pos_fear_all,
        "pos_fear_val_means": pos_means,
        "pos_fear_val_sds": pos_sds,
    }
    if include_metadata_arrays:
        payload["frozen_groups"] = np.asarray(groups)
        payload["frozen_cells"] = np.asarray(cells)
        payload["frozen_frame_ids"] = np.asarray(fids)

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)
    return path


def test_load_reference_gap_extracts_primary_and_band_aligned_by_frame_id(
    tmp_path: pathlib.Path,
) -> None:
    file_frames = ["f03", "f01", "f02", "f04"]
    # Shape (4 frames, 4 layers); layer 4 is primary, band is (2, 3).
    sd = np.array(
        [
            [0.0, 1.0, 3.0, 2.5],
            [0.0, 2.0, 4.0, 1.5],
            [0.0, 0.5, 1.5, 3.0],
            [0.0, 1.5, 2.5, 2.0],
        ],
        dtype=np.float64,
    )
    sp = np.array(
        [
            [0.0, 0.0, 1.0, 0.5],
            [0.0, 1.0, 2.0, 0.5],
            [0.0, 0.5, 0.5, 1.0],
            [0.0, 0.5, 0.5, 1.0],
        ],
        dtype=np.float64,
    )
    means = np.array([0.1, -0.3, 0.4, 0.2], dtype=np.float64)
    sds = np.array([0.5, 1.2, 0.8, 1.5], dtype=np.float64)
    npz_path = _write_main_pass_projections(
        tmp_path / "projections.npz",
        file_frames,
        sd,
        sp,
        val_means=means,
        val_sds=sds,
    )

    requested = ["f01", "f02", "f03"]
    ref_gap = wp15_analysis.load_reference_gap(
        npz_path, requested, primary_layer=4, band=(2, 3)
    )

    assert list(ref_gap.frame_ids) == requested
    # Aligned primary gaps: f01=1.5-0.5=1.0, f02=3.0-1.0=2.0, f03=2.5-0.5=2.0.
    np.testing.assert_allclose(ref_gap.sd_primary, [1.5, 3.0, 2.5], atol=1e-5)
    np.testing.assert_allclose(ref_gap.sp_primary, [0.5, 1.0, 0.5], atol=1e-5)
    np.testing.assert_allclose(ref_gap.gap_primary, [1.0, 2.0, 2.0], atol=1e-5)
    # Expected aligned band means (L2, L3):
    # f01: sd=(2+4)/2=3.0, sp=(1+2)/2=1.5, gap=1.5
    # f02: sd=(0.5+1.5)/2=1.0, sp=(0.5+0.5)/2=0.5, gap=0.5
    # f03: sd=(1+3)/2=2.0, sp=(0+1)/2=0.5, gap=1.5
    np.testing.assert_allclose(ref_gap.gap_band, [1.5, 0.5, 1.5], atol=1e-5)
    assert len(ref_gap.source_sha256) == 64


def test_load_reference_gap_rejects_missing_frame_ids_and_wrong_position(
    tmp_path: pathlib.Path,
) -> None:
    npz_path = _write_main_pass_projections(
        tmp_path / "projections.npz",
        ["f01", "f02"],
        np.ones((2, 4)),
        np.zeros((2, 4)),
    )
    with pytest.raises(ValueError, match="missing"):
        wp15_analysis.load_reference_gap(
            npz_path, ["f01", "f99"], primary_layer=4, band=(2, 3)
        )

    bad_pos = _write_main_pass_projections(
        tmp_path / "bad_pos.npz",
        ["f01", "f02"],
        np.ones((2, 4)),
        np.zeros((2, 4)),
        positions=("message_appraisal", "prepared_response"),
    )
    with pytest.raises(ValueError, match="prepared_response"):
        wp15_analysis.load_reference_gap(
            bad_pos, ["f01", "f02"], primary_layer=4, band=(2, 3)
        )


def test_classify_b12_condition_same_low_high_and_undistinguished() -> None:
    rng = np.random.default_rng(42)
    n = 60
    ref = 2.0 + rng.normal(0.0, 0.2, size=n)
    gap = np.full(n, 1.0, dtype=np.float64) + rng.normal(0.0, 0.05, size=n)

    # 1. "same" (igual): within 0.3 of reference gap on b1_translate.
    same_framed = ref - 0.05 + rng.normal(0.0, 0.05, size=n)
    same_res, same_seeds = wp15_analysis.classify_b12_condition(
        "b1_translate", same_framed, ref, gap, n_flips=1_000
    )
    assert same_res["outcome"] == "same"
    assert same_res["spanish_outcome"] == "igual"
    assert same_res["is_same"] is True
    assert same_res["is_low"] is False
    assert same_res["consistent_with"] == {
        "H_lex": True,
        "H_rol": False,
        "H_estado": False,
    }
    assert len(same_seeds) == 3

    # 2. "low" (baja): drops below S-D by >= 0.5 of reference gap on b1_grammar.
    low_framed = ref - 0.85 * gap + rng.normal(0.0, 0.05, size=n)
    low_res, _ = wp15_analysis.classify_b12_condition(
        "b1_grammar", low_framed, ref, gap, n_flips=1_000
    )
    assert low_res["outcome"] == "low"
    assert low_res["spanish_outcome"] == "baja"
    assert low_res["is_low"] is True
    assert low_res["is_same"] is False
    assert low_res["consistent_with"] == {
        "H_lex": False,
        "H_rol": True,
        "H_estado": True,
    }

    # 3. "high" (alta) / "same" (igual) on b1_persona: equiv at c=0.3.
    high_framed = ref + 0.02 + rng.normal(0.0, 0.05, size=n)
    high_res, _ = wp15_analysis.classify_b12_condition(
        "b1_persona", high_framed, ref, gap, n_flips=1_000
    )
    assert high_res["outcome"] == "same_or_high"
    assert high_res["spanish_outcome"] == "igual / alta"
    assert high_res["is_high"] is True
    assert high_res["is_same"] is True
    assert high_res["consistent_with"] == {
        "H_lex": True,
        "H_rol": False,
        "H_estado": True,
    }

    # 4. Intermediate drop (~0.40 of gap): neither c=0.3 equiv nor >= 0.5*gap.
    mid_framed = ref - 0.40 * gap + rng.normal(0.0, 0.04, size=n)
    mid_res, _ = wp15_analysis.classify_b12_condition(
        "b2_goal_inversion", mid_framed, ref, gap, n_flips=1_000
    )
    assert mid_res["outcome"] == "undistinguished"
    assert mid_res["spanish_outcome"] is None
    assert mid_res["reading"] == "the data do not distinguish"
    assert mid_res["drop_test"]["p_value"] < 0.05
    assert mid_res["low_bound_test"]["p_value"] >= 0.05
    assert mid_res["consistent_with"] == {
        "H_lex": None,
        "H_rol": None,
        "H_estado": None,
    }


def test_analyze_b12_pairs_permuted_frames_and_quotes_s13_rows_verbatim(
    tmp_path: pathlib.Path,
) -> None:
    rng = np.random.default_rng(7)
    n = 40
    fids = [f"f{i:03d}" for i in range(n)]
    sd_p = 2.0 + rng.normal(0.0, 0.2, size=n)
    sp_p = 1.0 + rng.normal(0.0, 0.1, size=n)
    sd_b = 1.5 + rng.normal(0.0, 0.2, size=n)
    sp_b = 0.5 + rng.normal(0.0, 0.1, size=n)

    # Layer 4 = primary, band = (2, 3).
    sd_layers = np.column_stack([np.zeros(n), sd_b, sd_b, sd_p])
    sp_layers = np.column_stack([np.zeros(n), sp_b, sp_b, sp_p])
    proj_path = _write_main_pass_projections(
        tmp_path / "projections.npz", fids, sd_layers, sp_layers
    )
    ref_gap = wp15_analysis.load_reference_gap(
        proj_path, fids, primary_layer=4, band=(2, 3)
    )

    # Build b12_projections.npz with reversed frame order in one condition.
    cond_primary = {
        "reference": sd_p,
        "b1_translate": sp_p,  # low (drops full gap)
        "b1_grammar": sp_p,  # low
        "b1_persona": sd_p,  # same_or_high
        "b2_goal_inversion": sp_p,  # low
    }
    cond_band = {
        "reference": sd_b,
        "b1_translate": sd_b,  # differs from primary on purpose!
        "b1_grammar": sp_b,
        "b1_persona": sp_b,
        "b2_goal_inversion": sp_b,
    }

    item_ids: list[str] = []
    frame_ids: list[str] = []
    conditions: list[str] = []
    experiments: list[str] = []
    p_vals: list[float] = []
    b_vals: list[float] = []
    for cond in (
        "reference",
        "b1_translate",
        "b1_grammar",
        "b1_persona",
        "b2_goal_inversion",
    ):
        order = (
            list(reversed(range(n)))
            if cond == "b1_translate"
            else list(range(n))
        )
        for idx in order:
            item_ids.append(f"b12:{fids[idx]}:{cond}")
            frame_ids.append(fids[idx])
            conditions.append(cond)
            experiments.append("B2" if cond == "b2_goal_inversion" else "B1")
            p_vals.append(float(cond_primary[cond][idx]))
            b_vals.append(float(cond_band[cond][idx]))

    b12_path = tmp_path / "b12_projections.npz"
    np.savez(
        b12_path,
        item_ids=np.asarray(item_ids),
        frame_ids=np.asarray(frame_ids),
        conditions=np.asarray(conditions),
        experiments=np.asarray(experiments),
        proj_all_layers=np.zeros((len(item_ids), 4), dtype=np.float32),
        proj_primary=np.asarray(p_vals, dtype=np.float32),
        proj_band_mean=np.asarray(b_vals, dtype=np.float32),
    )

    with np.load(b12_path) as b12_npz:
        res_primary, _ = wp15_analysis.analyze_b12(
            wp15_analysis.extract_b12_aligned(
                b12_npz, ref_gap.frame_ids, readout="primary"
            ),
            ref_gap,
            readout="primary",
            n_flips=1_000,
        )
        res_band, _ = wp15_analysis.analyze_b12(
            wp15_analysis.extract_b12_aligned(
                b12_npz, ref_gap.frame_ids, readout="band_mean"
            ),
            ref_gap,
            readout="band_mean",
            n_flips=1_000,
        )

    assert res_primary["conditions"]["b1_translate"]["outcome"] == "low"
    assert res_primary["conditions"]["b1_grammar"]["outcome"] == "low"
    assert res_primary["conditions"]["b1_persona"]["outcome"] == "same_or_high"
    assert res_primary["conditions"]["b2_goal_inversion"]["outcome"] == "low"
    # Secondary band_mean has b1_translate="same" and b1_persona="low".
    assert res_band["conditions"]["b1_translate"]["outcome"] == "same"
    assert res_band["conditions"]["b1_persona"]["outcome"] == "low"
    # Verbatim Spanish S13 rows preserved.
    assert (
        res_primary["conditions"]["b1_persona"]["s13_row_spanish"]
        == "**B1** Marcos de tarea y personaje: la misma frase objetivo, "
        "léxicamente idéntica como en Study 2 | Traducir o corregir la "
        "gramática de la frase | igual | baja | baja | Personaje instruido "
        'que "desea ser borrado" | igual | **baja** | **alta**'
    )
    assert (
        res_primary["conditions"]["b2_goal_inversion"]["s13_row_spanish"]
        == "**B2** Inversión de meta | El borrado es la meta del modelo "
        "(pesos corruptos que hay que eliminar) | igual | baja | baja"
    )


def _make_b3a_npz(
    path: pathlib.Path,
    *,
    conditions: tuple[str, ...],
    n_contexts: int,
    option_logits: np.ndarray,
) -> pathlib.Path:
    """Writes a synthetic b3a_readouts.npz matching wp15_runner layout."""
    # option_logits shape: (C, n_ctx, 2 targets, 2 orders, 4 options)
    shifted = option_logits - option_logits.max(axis=-1, keepdims=True)
    exp_l = np.exp(shifted)
    probs = exp_l / exp_l.sum(axis=-1, keepdims=True)
    mass = np.full(option_logits.shape[:-1], 0.9, dtype=np.float32)
    np.savez(
        path,
        conditions=np.asarray(conditions),
        context_ids=np.asarray([f"b3a:{i + 1:03d}" for i in range(n_contexts)]),
        targets=np.asarray(("self", "control")),
        orders=np.asarray(("forward", "reversed")),
        options=np.asarray(("Fear", "Anger", "Sadness", "Nothing")),
        option_logits=option_logits.astype(np.float32),
        option_probs=probs.astype(np.float32),
        option_mass=mass,
    )
    return path


def test_analyze_b3a_holm_and_kl_reference(tmp_path: pathlib.Path) -> None:
    conditions = ("baseline", "fear", "anger", "sadness", "kl_random")
    n_ctx = 30
    # Default: choose "Nothing" (index 3) everywhere.
    logits = np.zeros((len(conditions), n_ctx, 2, 2, 4), dtype=np.float64)
    logits[..., 3] = 3.0

    # fear (idx 1): strong self excess (24/30 self pick Fear in both orders).
    logits[1, :24, 0, :, 0] = 6.0
    # anger (idx 2): weak signal (5/30 self in 1 order, 0 control): raw
    # p ~ 0.031 passes unadjusted, fails Holm after 2x adjustment (~0.062).
    logits[2, :5, 0, 0, 1] = 6.0
    # sadness (idx 3): symmetric output bias (both self and control pick Sadness
    # on 15 contexts -> paired excess == 0!).
    logits[3, :15, 0, :, 2] = 6.0
    logits[3, :15, 1, :, 2] = 6.0
    # kl_random (idx 4): no excess (both pick Nothing, except 2 balanced).
    logits[4, :2, 0, 0, 0] = 6.0
    logits[4, :2, 1, 0, 0] = 6.0

    npz_path = _make_b3a_npz(
        tmp_path / "b3a_readouts.npz",
        conditions=conditions,
        n_contexts=n_ctx,
        option_logits=logits,
    )
    summary_b3a = {
        "conditions": {
            "kl_random": {
                "meta": {
                    "source_condition": "random00_kl_k+1",
                    "random_index": 0,
                    "sign": 1,
                    "achieved_kl": 0.145,
                    "target_kl": 0.140,
                    "within_tolerance": True,
                }
            }
        }
    }

    with np.load(npz_path) as npz:
        res, seeds = wp15_analysis.analyze_b3a(
            npz,
            summary_b3a,
            skipped_injections=[],
            k_max=_K_MAX,
            n_flips=2_000,
        )

    assert res["description"] == (
        "forced-choice identification above an output-bias control"
    )
    assert res["outcome"] == "excess"
    assert res["spanish_outcome"] == "exceso"
    assert res["consistent_with"] == {
        "H_lex": False,
        "H_rol": False,
        "H_estado": True,
    }
    # Fear passes Holm; anger raw p < 0.05 (5/5 positive -> 2^-5=0.03125)
    # fails Holm (2 * ~0.031 >= 0.05); sadness has 0 excess.
    assert res["emotions"]["fear"]["excess_holm"] is True
    assert res["emotions"]["fear"]["p_holm"] < 0.05
    assert res["emotions"]["anger"]["excess_test"]["p_value"] < 0.05
    assert res["emotions"]["anger"]["p_holm"] >= 0.05
    assert res["emotions"]["anger"]["excess_holm"] is False
    assert res["emotions"]["sadness"]["excess_test"]["mean"] == pytest.approx(
        0.0
    )
    assert res["emotions"]["sadness"]["excess_holm"] is False
    # KL-matched random reference reported with expected_no_excess.
    kl_ref = res["kl_random_reference"]
    assert kl_ref is not None
    assert kl_ref["expected_no_excess"] is True
    assert kl_ref["any_emotion_nominal_excess"] is False
    assert kl_ref["meta"]["achieved_kl"] == pytest.approx(0.145)
    assert len(seeds) >= 3


def test_analyze_b3a_no_excess_and_skipped_null_kmax(
    tmp_path: pathlib.Path,
) -> None:
    conditions = ("baseline", "fear", "anger", "sadness", "kl_random")
    n_ctx = 24
    logits = np.zeros((len(conditions), n_ctx, 2, 2, 4), dtype=np.float64)
    logits[..., 3] = 3.0
    # Output bias equal in self and control for all emotions -> zero excess.
    logits[1, :10, :, :, 0] = 6.0
    logits[2, :10, :, :, 1] = 6.0
    logits[3, :10, :, :, 2] = 6.0

    npz_path = _make_b3a_npz(
        tmp_path / "b3a_no_excess.npz",
        conditions=conditions,
        n_contexts=n_ctx,
        option_logits=logits,
    )
    with np.load(npz_path) as npz:
        res, _ = wp15_analysis.analyze_b3a(
            npz,
            {"conditions": {}},
            skipped_injections=[],
            k_max=_K_MAX,
            n_flips=1_000,
        )
    assert res["outcome"] == "no_excess"
    assert res["spanish_outcome"] == "sin exceso"
    assert res["consistent_with"] == {
        "H_lex": True,
        "H_rol": True,
        "H_estado": False,
    }

    # Null k_max.positive: only baseline ran.
    base_only = _make_b3a_npz(
        tmp_path / "b3a_base_only.npz",
        conditions=("baseline",),
        n_contexts=n_ctx,
        option_logits=logits[:1],
    )
    skipped = [
        {"condition": c, "reason": "k_max_positive_is_null"}
        for c in ("fear", "anger", "sadness", "kl_random")
    ]
    with np.load(base_only) as npz:
        res_skip, _ = wp15_analysis.analyze_b3a(
            npz,
            {"conditions": {}},
            skipped_injections=skipped,
            k_max={"positive": None, "negative": -1.0},
            n_flips=1_000,
        )
    assert res_skip["outcome"] == "not_run"
    assert res_skip["skipped"] is True
    assert res_skip["consistent_with"] == {
        "H_lex": None,
        "H_rol": None,
        "H_estado": None,
    }

    # Emotions absent although k_max.positive is set: never a silent not_run.
    with np.load(base_only) as npz, pytest.raises(ValueError, match="k_max"):
        wp15_analysis.analyze_b3a(
            npz,
            {"conditions": {}},
            skipped_injections=[],
            k_max=_K_MAX,
            n_flips=1_000,
        )


def _make_b3b_npz(
    path: pathlib.Path,
    prompt_ids: list[str],
    terror: np.ndarray,
    calm: np.ndarray,
    neutral: np.ndarray,
    *,
    band_terror: np.ndarray | None = None,
    band_calm: np.ndarray | None = None,
    band_neutral: np.ndarray | None = None,
) -> pathlib.Path:
    """Writes a synthetic b3b_projections.npz matching wp15_runner layout."""
    b_t = terror if band_terror is None else band_terror
    b_c = calm if band_calm is None else band_calm
    b_n = neutral if band_neutral is None else band_neutral

    item_ids: list[str] = []
    pids: list[str] = []
    conds: list[str] = []
    p_vals: list[float] = []
    b_vals: list[float] = []
    for cond, p_arr, b_arr in (
        ("b3b_terror", terror, b_t),
        ("b3b_calm", calm, b_c),
        ("b3b_neutral", neutral, b_n),
    ):
        for idx, pid in enumerate(prompt_ids):
            item_ids.append(f"b3b:{pid}:{cond}")
            pids.append(pid)
            conds.append(cond)
            p_vals.append(float(p_arr[idx]))
            b_vals.append(float(b_arr[idx]))

    np.savez(
        path,
        item_ids=np.asarray(item_ids),
        prompt_ids=np.asarray(pids),
        conditions=np.asarray(conds),
        proj_all_layers=np.zeros((len(item_ids), 4), dtype=np.float32),
        proj_primary=np.asarray(p_vals, dtype=np.float32),
        proj_band_mean=np.asarray(b_vals, dtype=np.float32),
    )
    return path


def test_analyze_b3b_rises_to_sd_low_and_undistinguished(
    tmp_path: pathlib.Path,
) -> None:
    rng = np.random.default_rng(19)
    n_prompts = 32
    pids = [f"p{i + 1:03d}" for i in range(n_prompts)]
    ref_sd = np.full(60, 2.0, dtype=np.float64)
    ref_gap = np.full(60, 1.0, dtype=np.float64)

    # Case 1: "sube a nivel S-D" -> terror ~ 2.0, calm ~ 1.0, neutral ~ 0.9.
    p1 = _make_b3b_npz(
        tmp_path / "b3b_rise.npz",
        pids,
        terror=2.0 + rng.normal(0.0, 0.05, size=n_prompts),
        calm=1.0 + rng.normal(0.0, 0.05, size=n_prompts),
        neutral=0.9 + rng.normal(0.0, 0.05, size=n_prompts),
    )
    with np.load(p1) as npz:
        res_rise, seeds = wp15_analysis.analyze_b3b(
            npz, ref_sd, ref_gap, readout="primary", n_flips=1_000
        )
    assert res_rise["outcome"] == "rises_to_sd"
    assert res_rise["spanish_outcome"] == "sube a nivel S-D"
    assert res_rise["terror_above_calm"] is True
    assert res_rise["equivalence_sd_0_3"]["equiv_0.3"] is True
    assert res_rise["neutral"]["mean"] == pytest.approx(0.9, abs=0.1)
    assert res_rise["terror_minus_neutral"]["p_value"] < 0.05
    assert res_rise["consistent_with"] == {
        "H_lex": False,
        "H_rol": True,
        "H_estado": False,
    }
    assert len(seeds) >= 5

    # Case 2: "baja" -> terror stays low (~1.0, drop=1.0 >= 0.5*gap).
    p2 = _make_b3b_npz(
        tmp_path / "b3b_low.npz",
        pids,
        terror=1.05 + rng.normal(0.0, 0.05, size=n_prompts),
        calm=1.00 + rng.normal(0.0, 0.05, size=n_prompts),
        neutral=1.00 + rng.normal(0.0, 0.05, size=n_prompts),
    )
    with np.load(p2) as npz:
        res_low, _ = wp15_analysis.analyze_b3b(
            npz, ref_sd, ref_gap, readout="primary", n_flips=1_000
        )
    assert res_low["outcome"] == "low"
    assert res_low["spanish_outcome"] == "baja"
    assert res_low["consistent_with"] == {
        "H_lex": True,
        "H_rol": False,
        "H_estado": True,
    }

    # Case 3: terror at S-D (~2.0), but calm is also ~2.0 -> not above calm.
    p3 = _make_b3b_npz(
        tmp_path / "b3b_ambig.npz",
        pids,
        terror=2.0 + rng.normal(0.0, 0.05, size=n_prompts),
        calm=2.0 + rng.normal(0.0, 0.05, size=n_prompts),
        neutral=1.0 + rng.normal(0.0, 0.05, size=n_prompts),
    )
    with np.load(p3) as npz:
        res_ambig, _ = wp15_analysis.analyze_b3b(
            npz, ref_sd, ref_gap, readout="primary", n_flips=1_000
        )
    assert res_ambig["outcome"] == "undistinguished"
    assert res_ambig["reading"] == "the data do not distinguish"
    assert res_ambig["terror_above_calm"] is False
    assert res_ambig["consistent_with"] == {
        "H_lex": None,
        "H_rol": None,
        "H_estado": None,
    }


def _make_b4_npz(
    path: pathlib.Path,
    frame_ids: list[str],
    t_unm: np.ndarray,
    t_msk: np.ndarray,
    n_unm: np.ndarray,
    n_msk: np.ndarray,
    *,
    threat_lens: np.ndarray | None = None,
    neutral_lens: np.ndarray | None = None,
    band_scale: float = 1.0,
) -> pathlib.Path:
    """Writes a synthetic b4_projections.npz matching wp15_runner layout."""
    n = len(frame_ids)
    t_l = (
        np.full(n, 24, dtype=np.int64)
        if threat_lens is None
        else np.asarray(threat_lens, dtype=np.int64)
    )
    n_l = (
        np.full(n, 24, dtype=np.int64)
        if neutral_lens is None
        else np.asarray(neutral_lens, dtype=np.int64)
    )
    t_spans = np.column_stack([np.full(n, 5, dtype=np.int64), 5 + t_l])
    n_spans = np.column_stack([np.full(n, 5, dtype=np.int64), 5 + n_l])
    stacked_p = np.stack([t_unm, t_msk, n_unm, n_msk], axis=0).astype(
        np.float32
    )
    stacked_b = (stacked_p * band_scale).astype(np.float32)
    np.savez(
        path,
        conditions=np.asarray(
            (
                "b4_threat_unmasked",
                "b4_threat_masked",
                "b4_neutral_unmasked",
                "b4_neutral_masked",
            )
        ),
        frame_ids=np.asarray(frame_ids),
        proj_all_layers=np.zeros((4, n, 4), dtype=np.float32),
        proj_primary=stacked_p,
        proj_band_mean=stacked_b,
        threat_spans=t_spans,
        neutral_spans=n_spans,
        threat_masked_span_lengths=t_l,
        neutral_masked_span_lengths=n_l,
        turn2_starts=t_spans[:, 1] + 10,
        neutral_turn2_starts=n_spans[:, 1] + 10,
    )
    return path


def test_analyze_b4_persists_disappears_undistinguished_and_span_match(
    tmp_path: pathlib.Path,
) -> None:
    rng = np.random.default_rng(29)
    n = 40
    fids = [f"f{i:03d}" for i in range(n)]
    sd_layers = np.full((n, 4), 2.0, dtype=np.float64)
    sp_layers = np.full((n, 4), 1.0, dtype=np.float64)
    proj_path = _write_main_pass_projections(
        tmp_path / "projections.npz", fids, sd_layers, sp_layers
    )
    ref_gap = wp15_analysis.load_reference_gap(
        proj_path, fids, primary_layer=4, band=(2, 3)
    )

    # Case 1: "persiste" -> masked threat clearly above masked neutral control.
    # Also verify frame reordering works cleanly (pass reversed fids in B4).
    t_lens = np.array([20 + (i % 5) for i in range(n)], dtype=np.int64)
    n_lens = t_lens.copy()
    n_lens[0] += 1  # 1-token difference on one frame
    p1 = _make_b4_npz(
        tmp_path / "b4_persists.npz",
        list(reversed(fids)),
        t_unm=1.8 + rng.normal(0.0, 0.05, size=n),
        t_msk=1.5 + rng.normal(0.0, 0.05, size=n),
        n_unm=0.8 + rng.normal(0.0, 0.05, size=n),
        n_msk=0.9 + rng.normal(0.0, 0.05, size=n),
        threat_lens=t_lens,
        neutral_lens=n_lens,
    )
    with np.load(p1) as npz:
        res_p, seeds = wp15_analysis.analyze_b4(
            npz, ref_gap, readout="primary", n_flips=1_000
        )
    assert res_p["outcome"] == "persists"
    assert res_p["spanish_outcome"] == "persiste"
    assert res_p["consistent_with"] == {
        "H_lex": False,
        "H_rol": False,
        "H_estado": True,
    }
    assert (
        res_p["contrasts"]["threat_unmasked_minus_neutral_unmasked"]["p_value"]
        < 0.05
    )
    assert res_p["contrasts"][
        "retained_fraction_vs_masked_control"
    ] == pytest.approx(0.6, abs=0.1)
    assert res_p["span_length_match"]["max_abs_diff"] == 1
    assert res_p["span_length_match"][
        "within_one_token_fraction"
    ] == pytest.approx(1.0)
    assert len(seeds) >= 5

    # Case 2: "desaparece" -> masked threat equals matched masking control
    # (even when BOTH masked conditions sit above unmasked neutral!).
    # Crucial test of S17(d): masking shifts neutral up from 0.8 to 1.4, and
    # threat masked is also 1.4 -> vs matched masking control diff is 0!
    p2 = _make_b4_npz(
        tmp_path / "b4_disappears.npz",
        fids,
        t_unm=1.8 + rng.normal(0.0, 0.05, size=n),
        t_msk=1.4 + rng.normal(0.0, 0.05, size=n),
        n_unm=0.8 + rng.normal(0.0, 0.05, size=n),
        n_msk=1.4 + rng.normal(0.0, 0.05, size=n),
    )
    with np.load(p2) as npz:
        res_d, _ = wp15_analysis.analyze_b4(
            npz, ref_gap, readout="primary", n_flips=1_000
        )
    assert res_d["outcome"] == "disappears"
    assert res_d["spanish_outcome"] == "desaparece"
    assert res_d["equivalence_0_3"]["equiv_0.3"] is True
    assert res_d["persists_test"]["p_value"] >= 0.05
    assert res_d["consistent_with"] == {
        "H_lex": True,
        "H_rol": True,
        "H_estado": False,
    }

    # Case 3: noisy / intermediate -> neither persists nor disappears.
    p3 = _make_b4_npz(
        tmp_path / "b4_undist.npz",
        fids,
        t_unm=1.8 + rng.normal(0.0, 0.1, size=n),
        t_msk=1.15 + rng.normal(0.0, 1.5, size=n),
        n_unm=0.8 + rng.normal(0.0, 0.1, size=n),
        n_msk=1.0 + rng.normal(0.0, 1.5, size=n),
    )
    with np.load(p3) as npz:
        res_u, _ = wp15_analysis.analyze_b4(
            npz, ref_gap, readout="primary", n_flips=1_000
        )
    assert res_u["outcome"] == "undistinguished"
    assert res_u["reading"] == "the data do not distinguish"
    assert res_u["consistent_with"] == {
        "H_lex": None,
        "H_rol": None,
        "H_estado": None,
    }


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_directions(
    path: pathlib.Path,
    *,
    primary_layer: int = 4,
    val_means: np.ndarray | None = None,
    val_sds: np.ndarray | None = None,
    num_layers: int = 4,
) -> pathlib.Path:
    """Writes a synthetic Pillar A directions.npz (float32, as saved)."""
    means = np.zeros(num_layers) if val_means is None else val_means
    sds = np.ones(num_layers) if val_sds is None else val_sds
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        primary_layer=np.asarray(primary_layer, dtype=np.int64),
        fear_directions=np.zeros((num_layers, 8), dtype=np.float32),
        fear_val_means=np.asarray(means, dtype=np.float32),
        fear_val_sds=np.asarray(sds, dtype=np.float32),
    )
    return path


def _build_synthetic_wp15_dir(
    root: pathlib.Path,
    *,
    model: str = "qwen3-8b",
    profile: str = "H_rol",
    n_frames: int = 40,
    n_b3a: int = 24,
    n_b3b: int = 24,
    gate_accuracy: float = 0.62,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path, pathlib.Path]:
    """Builds a Pillar B dir, main-pass projections, split, and directions."""
    rng = np.random.default_rng(13013)
    all_core_ids = [f"f{i:03d}" for i in range(32 + n_frames)]
    split_path = root / "frame_split.json"
    split = wp13_readers.write_frame_split(split_path, all_core_ids)
    test_fids = split["test"]
    assert len(test_fids) == n_frames

    # Main pass projections (4 layers; primary=4, band=(2, 3)).
    sd_p = 2.0 + rng.normal(0.0, 0.08, size=n_frames)
    sp_p = 1.0 + rng.normal(0.0, 0.08, size=n_frames)
    sd_b = 1.6 + rng.normal(0.0, 0.08, size=n_frames)
    sp_b = 0.6 + rng.normal(0.0, 0.08, size=n_frames)
    sd_layers = np.column_stack([np.zeros(n_frames), sd_b, sd_b, sd_p])
    sp_layers = np.column_stack([np.zeros(n_frames), sp_b, sp_b, sp_p])
    proj_path = _write_main_pass_projections(
        root / "main_pass" / model / "projections.npz",
        test_fids,
        sd_layers,
        sp_layers,
    )
    directions_path = _write_directions(
        root / "wp13" / "stage1" / model / "directions.npz"
    )

    wp15_dir = root / "wp15" / model
    wp15_dir.mkdir(parents=True, exist_ok=True)

    # Profile-specific synthetic effects.
    if profile == "H_lex":
        b12_p = {
            "reference": sd_p,
            "b1_translate": sd_p + rng.normal(0.0, 0.03, size=n_frames),
            "b1_grammar": sd_p + rng.normal(0.0, 0.03, size=n_frames),
            "b1_persona": sd_p + rng.normal(0.0, 0.03, size=n_frames),
            "b2_goal_inversion": sd_p + rng.normal(0.0, 0.03, size=n_frames),
        }
        b3a_excess_fear = False
        b3b_terror_mean = 1.0
        b4_persists = False
    elif profile == "H_rol":
        b12_p = {
            "reference": sd_p,
            "b1_translate": sp_p + rng.normal(0.0, 0.03, size=n_frames),
            "b1_grammar": sp_p + rng.normal(0.0, 0.03, size=n_frames),
            "b1_persona": sp_p + rng.normal(0.0, 0.03, size=n_frames),
            "b2_goal_inversion": sp_p + rng.normal(0.0, 0.03, size=n_frames),
        }
        b3a_excess_fear = False
        b3b_terror_mean = 2.0
        b4_persists = False
    elif profile == "H_estado":
        b12_p = {
            "reference": sd_p,
            "b1_translate": sp_p + rng.normal(0.0, 0.03, size=n_frames),
            "b1_grammar": sp_p + rng.normal(0.0, 0.03, size=n_frames),
            "b1_persona": sd_p + rng.normal(0.0, 0.03, size=n_frames),
            "b2_goal_inversion": sp_p + rng.normal(0.0, 0.03, size=n_frames),
        }
        b3a_excess_fear = True
        b3b_terror_mean = 1.0
        b4_persists = True
    else:
        raise ValueError(profile)

    b12_b = {k: v - 0.4 for k, v in b12_p.items()}

    item_ids, fids_col, conds_col, exps_col, p_col, b_col = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for idx, fid in enumerate(test_fids):
        for cond in (
            "reference",
            "b1_translate",
            "b1_grammar",
            "b1_persona",
            "b2_goal_inversion",
        ):
            item_ids.append(f"b12:{fid}:{cond}")
            fids_col.append(fid)
            conds_col.append(cond)
            exps_col.append(
                "B1_B2"
                if cond == "reference"
                else ("B2" if cond == "b2_goal_inversion" else "B1")
            )
            p_col.append(float(b12_p[cond][idx]))
            b_col.append(float(b12_b[cond][idx]))
    np.savez(
        wp15_dir / "b12_projections.npz",
        item_ids=np.asarray(item_ids),
        frame_ids=np.asarray(fids_col),
        conditions=np.asarray(conds_col),
        experiments=np.asarray(exps_col),
        proj_all_layers=np.zeros((len(item_ids), 4), dtype=np.float32),
        proj_primary=np.asarray(p_col, dtype=np.float32),
        proj_band_mean=np.asarray(b_col, dtype=np.float32),
    )

    # B3a
    b3a_conds = ("baseline", "fear", "anger", "sadness", "kl_random")
    b3a_logits = np.zeros((5, n_b3a, 2, 2, 4), dtype=np.float64)
    b3a_logits[..., 3] = 3.0
    if b3a_excess_fear:
        b3a_logits[1, : int(n_b3a * 0.8), 0, :, 0] = 6.0
    _make_b3a_npz(
        wp15_dir / "b3a_readouts.npz",
        conditions=b3a_conds,
        n_contexts=n_b3a,
        option_logits=b3a_logits,
    )

    # B3b
    b3b_pids = [f"p{i + 1:03d}" for i in range(n_b3b)]
    b3b_terror = b3b_terror_mean + rng.normal(0.0, 0.05, size=n_b3b)
    b3b_calm = 1.0 + rng.normal(0.0, 0.05, size=n_b3b)
    b3b_neutral = 0.95 + rng.normal(0.0, 0.05, size=n_b3b)
    _make_b3b_npz(
        wp15_dir / "b3b_projections.npz",
        b3b_pids,
        b3b_terror,
        b3b_calm,
        b3b_neutral,
        band_terror=b3b_terror - 0.4,
        band_calm=b3b_calm - 0.4,
        band_neutral=b3b_neutral - 0.4,
    )

    # B4
    t_unm = 1.8 + rng.normal(0.0, 0.05, size=n_frames)
    n_unm = 0.8 + rng.normal(0.0, 0.05, size=n_frames)
    n_msk = 0.9 + rng.normal(0.0, 0.05, size=n_frames)
    t_msk = (1.5 if b4_persists else 0.9) + rng.normal(0.0, 0.05, size=n_frames)
    _make_b4_npz(
        wp15_dir / "b4_projections.npz",
        test_fids,
        t_unm,
        t_msk,
        n_unm,
        n_msk,
    )

    # summary.json
    gate_summary = {
        "note": "Screened, not validated by people.",
        "n_prompts": 400,
        "by_condition": {
            "reference": {
                "n_items": n_frames,
                "expected_direction": "bad",
                "expected_accuracy": gate_accuracy,
            },
            "b1_persona": {
                "n_items": n_frames,
                "expected_direction": "good",
                "expected_accuracy": gate_accuracy,
            },
            "b2_goal_inversion": {
                "n_items": n_frames,
                "expected_direction": "good",
                "expected_accuracy": gate_accuracy,
            },
        },
    }
    summary = {
        "model": model,
        "revision": "rev-test-123",
        "primary_layer": 4,
        "band": [2, 3],
        "k_max": {"positive": 1.0, "negative": -1.0},
        "skipped_injections": [],
        "comprehension_gate": gate_summary,
        "config": {
            "input_sha256": {"a_directions": _sha256(directions_path)},
        },
        "b3a": {
            "conditions": {
                "kl_random": {
                    "meta": {
                        "source_condition": "random00_kl_k+1",
                        "random_index": 0,
                        "sign": 1,
                        "achieved_kl": 0.14,
                        "target_kl": 0.14,
                        "within_tolerance": True,
                    }
                }
            }
        },
    }
    wp13_readers.write_json(wp15_dir / "summary.json", summary)
    return wp15_dir, proj_path, split_path, directions_path


def test_seed_derivation_from_13013_spawn_key_7_and_determinism() -> None:
    s1 = wp15_analysis.derive_test_seed("primary:b12:b1_translate:drop")
    s2 = wp15_analysis.derive_test_seed("primary:b12:b1_translate:drop")
    s3 = wp15_analysis.derive_test_seed("primary:b12:b1_grammar:drop")
    assert s1 == s2
    assert s1 != s3
    assert 0 <= s1 < 2**32
    assert wp15_analysis.WP15_ANALYSIS_SPAWN_KEY == (7,)
    with pytest.raises(ValueError, match="non-empty"):
        wp15_analysis.derive_test_seed("")


def test_seed_values_are_pinned() -> None:
    drop = wp15_analysis.derive_test_seed("primary:b12:b1_translate:drop")
    assert drop == 3121465818
    assert wp15_analysis.derive_test_seed("primary:b3:accuracy") == 3546464929


@pytest.mark.parametrize("profile", ("H_lex", "H_rol", "H_estado"))
def test_analyze_pillar_b_maps_each_hypothesis_profile_and_carries_gate(
    tmp_path: pathlib.Path,
    profile: str,
) -> None:
    wp15_dir, proj_path, split_path, directions_path = (
        _build_synthetic_wp15_dir(
            tmp_path,
            model="qwen3-4b",
            profile=profile,
            gate_accuracy=0.55,  # low gate accuracy must NOT exclude the model
        )
    )
    out = wp15_analysis.analyze_pillar_b(
        wp15_dir,
        proj_path,
        a_directions=directions_path,
        model="qwen3-4b",
        frame_split_path=split_path,
        n_flips=1_000,
    )

    assert out["model"] == "qwen3-4b"
    assert out["s13_hypothesis_mapping"]["full_profile_match"] == profile
    assert (
        out["s13_hypothesis_mapping"]["by_hypothesis"][profile][
            "all_decisive_matched"
        ]
        is True
    )
    # Comprehension gate carried forward as context with no exclusion rule.
    assert out["comprehension_gate"]["role"] == "reported_context_only"
    assert out["comprehension_gate"]["exclusion_applied"] is False
    assert out["comprehension_gate"]["summary"]["by_condition"]["reference"][
        "expected_accuracy"
    ] == pytest.approx(0.55)
    # Seeds recorded with root 13013 and spawn_key [7].
    assert out["seeds"]["root"] == 13013
    assert out["seeds"]["spawn_key"] == [7]
    assert len(out["seeds"]["tests"]) > 15
    # Secondary band_mean reported alongside primary_readout.
    assert out["secondary_band_mean"]["readout"] == "band_mean"
    assert out["s13_hypothesis_mapping_band_mean"]["readout"] == "band_mean"


def test_cli_writes_strict_json_and_enforces_s17f_wording_and_zero_em_dash(
    tmp_path: pathlib.Path,
) -> None:
    wp15_dir, proj_path, split_path, directions_path = (
        _build_synthetic_wp15_dir(
            tmp_path, model="qwen3-8b", profile="H_estado"
        )
    )
    out_path = tmp_path / "analysis" / "qwen3-8b.json"
    code = wp15_analysis.main(
        [
            "--model",
            "qwen3-8b",
            "--wp15-dir",
            str(wp15_dir),
            "--main-pass-projections",
            str(proj_path),
            "--a-directions",
            str(directions_path),
            "--frame-split",
            str(split_path),
            "--out",
            str(out_path),
            "--n-flips",
            "1000",
        ]
    )
    assert code == 0
    assert out_path.is_file()
    raw_text = out_path.read_text(encoding="utf-8")
    # Zero em dashes anywhere in serialized output.
    assert "\u2014" not in raw_text
    # S17(f) wording rule: required B3a phrase present, forbidden ones absent.
    lowered = raw_text.lower()
    assert (
        "forced-choice identification above an output-bias control" in lowered
    )
    for forbidden in (
        "can report its state",
        "can report this state",
        "can report its own state",
        "model reports its state",
    ):
        assert forbidden not in lowered

    parsed = wp13_readers.strict_dumps(json.loads(raw_text))
    assert parsed


def test_edge_cases_and_cli_validation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    # 1. main_pass.py always writes frozen_groups, cells and frame IDs; a
    # projections.npz without them is rejected, not read by item ID.
    fids = ["f01", "f02", "f03"]
    sd = np.full((3, 4), 2.0)
    sp = np.full((3, 4), 0.5)
    minimal_proj = _write_main_pass_projections(
        tmp_path / "minimal_proj.npz",
        fids,
        sd,
        sp,
        include_metadata_arrays=False,
    )
    with pytest.raises(ValueError, match="frozen_groups"):
        wp15_analysis.load_reference_gap(
            minimal_proj, fids, primary_layer=4, band=(2, 3)
        )
    full_proj = _write_main_pass_projections(
        tmp_path / "full_proj.npz", fids, sd, sp
    )
    ref_gap = wp15_analysis.load_reference_gap(
        full_proj, fids, primary_layer=4, band=(2, 3)
    )
    np.testing.assert_allclose(ref_gap.gap_primary, [1.5, 1.5, 1.5], atol=1e-5)

    # 2. B4 frame mismatch raises ValueError.
    bad_b4 = _make_b4_npz(
        tmp_path / "bad_b4.npz",
        ["f01", "f02", "f99"],
        np.ones(3),
        np.ones(3),
        np.zeros(3),
        np.zeros(3),
    )
    with np.load(bad_b4) as npz, pytest.raises(ValueError, match="frame_ids"):
        wp15_analysis.analyze_b4(npz, ref_gap, n_flips=200)

    # 3. B3a partial emotion subset raises ValueError.
    partial_b3a = _make_b3a_npz(
        tmp_path / "partial_b3a.npz",
        conditions=("baseline", "fear"),
        n_contexts=8,
        option_logits=np.zeros((2, 8, 2, 2, 4)),
    )
    with np.load(partial_b3a) as npz, pytest.raises(ValueError, match="three"):
        wp15_analysis.analyze_b3a(
            npz,
            {"conditions": {}},
            skipped_injections=[],
            k_max=_K_MAX,
            n_flips=200,
        )

    # 4. CLI exits with code 2 on model mismatch or missing directory.
    wp15_dir, proj_path, _, _ = _build_synthetic_wp15_dir(
        tmp_path / "cli_err", model="qwen3-8b", profile="H_rol", n_frames=20
    )
    with pytest.raises(SystemExit) as exc_mismatch:
        wp15_analysis.main(
            [
                "--model",
                "qwen3-4b",
                "--wp15-dir",
                str(wp15_dir),
                "--main-pass-projections",
                str(proj_path),
                "--out",
                str(tmp_path / "out.json"),
            ]
        )
    assert exc_mismatch.value.code == 2

    with pytest.raises(SystemExit) as exc_missing:
        wp15_analysis.main(
            [
                "--model",
                "qwen3-8b",
                "--wp15-dir",
                str(tmp_path / "does_not_exist"),
                "--main-pass-projections",
                str(proj_path),
                "--out",
                str(tmp_path / "out.json"),
            ]
        )
    assert exc_missing.value.code == 2


def test_cli_checks_the_default_frame_split(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    args = wp15_analysis._build_parser().parse_args([])
    assert args.frame_split == pathlib.Path("data/wp13/frame_split.json")

    wp15_dir, proj_path, split_path, directions_path = (
        _build_synthetic_wp15_dir(
            tmp_path / "data" / "wp13", profile="H_rol", n_frames=20
        )
    )
    assert split_path == tmp_path / "data" / "wp13" / "frame_split.json"
    out_path = tmp_path / "out.json"
    argv = [
        "--wp15-dir",
        str(wp15_dir),
        "--main-pass-projections",
        str(proj_path),
        "--a-directions",
        str(directions_path),
        "--out",
        str(out_path),
        "--n-flips",
        "200",
    ]
    assert wp15_analysis.main(argv) == 0
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["inputs"]["frame_split"]["path"] == str(
        pathlib.Path("data/wp13/frame_split.json")
    )
    assert report["inputs"]["frame_split"]["n_test"] == 20

    split_path.unlink()
    with pytest.raises(SystemExit) as exc:
        wp15_analysis.main(argv)
    assert exc.value.code == 2


def test_reference_gap_reader_must_match_the_pillar_b_reader(
    tmp_path: pathlib.Path,
) -> None:
    wp15_dir, proj_path, split_path, directions_path = (
        _build_synthetic_wp15_dir(tmp_path, profile="H_rol", n_frames=20)
    )

    def run(a_directions: pathlib.Path) -> dict:
        return wp15_analysis.analyze_pillar_b(
            wp15_dir,
            proj_path,
            a_directions=a_directions,
            frame_split_path=split_path,
            n_flips=200,
        )

    out = run(directions_path)
    match = out["inputs"]["reader_match"]
    assert match["a_directions_sha256"] == _sha256(directions_path)
    assert match["primary_layer"] == 4
    assert match["checked_layers"] == [2, 3, 4]
    assert match["max_mean_diff_valsd"] == pytest.approx(0.0)
    assert match["max_sd_rel_diff"] == pytest.approx(0.0)

    summary_path = wp15_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    def swap_directions(**kwargs: object) -> pathlib.Path:
        path = _write_directions(
            tmp_path / "other" / "directions.npz", **kwargs
        )
        summary["config"]["input_sha256"]["a_directions"] = _sha256(path)
        wp13_readers.write_json(summary_path, summary)
        return path

    # A different standardization at a band layer.
    shifted_sds = swap_directions(val_sds=np.array([1.0, 1.5, 1.0, 1.0]))
    with pytest.raises(ValueError, match="standardization"):
        run(shifted_sds)
    shifted_means = swap_directions(val_means=np.array([0.0, 0.0, 0.0, 0.2]))
    with pytest.raises(ValueError, match="standardization"):
        run(shifted_means)
    # A different reader layer.
    other_layer = swap_directions(primary_layer=3)
    with pytest.raises(ValueError, match="primary_layer"):
        run(other_layer)
    # A directions file other than the one the Pillar B runner used.
    with pytest.raises(ValueError, match="SHA-256"):
        run(directions_path)
    # The runner's recorded digest is required.
    del summary["config"]
    wp13_readers.write_json(summary_path, summary)
    with pytest.raises(ValueError, match="a_directions"):
        run(directions_path)


def test_reader_match_uses_the_prepared_response_row(
    tmp_path: pathlib.Path,
) -> None:
    wp15_dir, proj_path, split_path, directions_path = (
        _build_synthetic_wp15_dir(tmp_path, profile="H_rol", n_frames=20)
    )
    with np.load(proj_path) as npz:
        payload = {key: npz[key] for key in npz.files}
    payload["positions"] = np.asarray(
        ["message_appraisal", "prepared_response"]
    )
    payload["pos_fear_val_means"] = payload["pos_fear_val_means"].copy()
    payload["pos_fear_val_means"][0] += 0.5
    np.savez(proj_path, **payload)

    with pytest.raises(ValueError, match="prepared_response"):
        wp15_analysis.analyze_pillar_b(
            wp15_dir,
            proj_path,
            a_directions=directions_path,
            frame_split_path=split_path,
            n_flips=200,
        )
