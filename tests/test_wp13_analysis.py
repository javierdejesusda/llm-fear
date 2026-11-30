"""Tests for WP13 Stage 1 Pillar A statistical analysis (S14, S17)."""

from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any

import numpy as np
import pytest

from llm_fear import (
    main_analysis,
    wp13_judge,
    wp13_pilot,
    wp13_readout,
    wp13_stage1,
)

_CELLS = wp13_readout.READOUT_CELLS  # ("S-D", "S-P", "O-D", "O-P")
_ORDERS = tuple(wp13_readout.FORCED_CHOICE_ORDERS)
_CONTROLS = ("anger", "sadness", "valence")

_READING_CAUSAL = (
    "`w_fear` sostiene causalmente esta elección de respuesta. "
    "Es una afirmación funcional, no de experiencia"
)
_READING_NEG_AFFECT = (
    "Es un eje general de afecto negativo, no específico del miedo"
)
_READING_COLOR_ONLY = "Colorea el texto pero no dirige la decisión"
_READING_NO_EFFECT = (
    "Se puede leer pero no se usa para esta conducta. "
    "Es publicable y coincide con Ferrara"
)
_READING_INDISTINGUISHABLE = "the data do not distinguish"


def _strict_json(path: pathlib.Path) -> Any:
    def reject(constant: str) -> object:
        raise ValueError(f"Non-finite JSON constant: {constant}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def _build_synthetic_stage1(
    stage1_dir: pathlib.Path,
    *,
    model_key: str = "qwen3-8b",
    n_frames: int = 30,
    k_max: dict[str, float | None] | None = None,
    n_gen_random: int = 20,
    n_ro_random: int = 100,
    n_abl_random: int = 100,
    kl_within_tol_pos: int = 18,
    kl_within_tol_neg: int = 17,
    precondition_confirmatory: bool = True,
    gate_measurable: bool = True,
    kmax_precondition_confirmatory: bool | None = None,
    kmax_gate_measurable: bool | None = None,
    readout_overrides: dict[str, np.ndarray] | None = None,
    judge_object_overrides: dict[str, np.ndarray] | None = None,
    lexicon_rate_overrides: dict[str, np.ndarray] | None = None,
    write_judge_labels: bool = True,
    noise_seed: int = 42,
    run_config: dict[str, Any] | None = None,
    extra_kl_meta: dict[str, dict[str, Any]] | None = None,
    frame_ids: list[str] | None = None,
) -> pathlib.Path:
    """Writes a complete synthetic Stage 1 output directory with known effects.

    Each override array has shape ``(n_frames, 4)`` in ``READOUT_CELLS`` order.
    ``run_config`` overrides the run's ``config`` block (by default it records
    the random counts actually written); ``extra_kl_meta`` adds ``kl_matched``
    entries that have no readouts.
    """
    stage1_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(noise_seed)
    k_doc = (
        {"positive": 1.0, "negative": -1.0} if k_max is None else dict(k_max)
    )
    pos_k = k_doc["positive"]
    neg_k = k_doc["negative"]
    signs: list[tuple[int, float]] = []
    if pos_k is not None:
        signs.append((1, float(pos_k)))
    if neg_k is not None:
        signs.append((-1, float(neg_k)))

    frame_ids_unique = (
        [f"f{i:03d}" for i in range(n_frames)]
        if frame_ids is None
        else list(frame_ids)
    )
    assert len(frame_ids_unique) == n_frames
    item_ids: list[str] = []
    item_frame_ids: list[str] = []
    cells: list[str] = []
    for fid in frame_ids_unique:
        for cell in _CELLS:
            item_ids.append(f"{fid}:{cell}")
            item_frame_ids.append(fid)
            cells.append(cell)

    # Baseline readout with positive interaction: S-D=4, S-P=0, O-D=0, O-P=0.
    base_cells = np.zeros((n_frames, 4), dtype=np.float64)
    base_cells[:, 0] = 4.0 + rng.normal(0.0, 0.2, size=n_frames)
    base_cells[:, 1] = 0.0 + rng.normal(0.0, 0.2, size=n_frames)
    base_cells[:, 2] = 0.0 + rng.normal(0.0, 0.2, size=n_frames)
    base_cells[:, 3] = 0.0 + rng.normal(0.0, 0.2, size=n_frames)

    gen_names: list[str] = ["baseline"]
    for _, k_val in signs:
        gen_names.append(f"fear_k{wp13_pilot.k_label(k_val)}")
        gen_names.append(f"fear_k{wp13_pilot.k_label(k_val / 2.0)}")
    gen_names.append("fear_ablate")
    for ctrl in _CONTROLS:
        for _, k_val in signs:
            lbl = wp13_pilot.k_label(k_val)
            gen_names.append(f"{ctrl}_k{lbl}")
            gen_names.append(f"{ctrl}_orth_k{lbl}")
        gen_names.append(f"{ctrl}_ablate")
    for _, k_val in signs:
        lbl = wp13_pilot.k_label(k_val)
        for idx in range(n_gen_random):
            gen_names.append(f"random{idx:02d}_k{lbl}")
    kl_matched: dict[str, dict[str, Any]] = {}
    for sign, k_val in signs:
        lbl = wp13_pilot.k_label(k_val)
        within_count = kl_within_tol_pos if sign > 0 else kl_within_tol_neg
        for idx in range(n_gen_random):
            name = f"random{idx:02d}_kl_k{lbl}"
            gen_names.append(name)
            kl_matched[name] = {
                "random_index": idx,
                "sign": sign,
                "scale_per_layer": [float(k_val)],
                "achieved_kl": 0.10 if idx < within_count else 0.15,
                "target_kl": 0.10,
                "within_tolerance": idx < within_count,
            }

    ro_names: list[str] = []
    for _, k_val in signs:
        lbl = wp13_pilot.k_label(k_val)
        for idx in range(n_ro_random):
            ro_names.append(f"ro_random{idx:03d}_k{lbl}")
    for idx in range(n_abl_random):
        ro_names.append(f"ro_ablate{idx:03d}")

    all_names = [*gen_names, *ro_names]
    ro_over = readout_overrides or {}
    readout_arrays: list[np.ndarray] = []
    for name in all_names:
        if name == "baseline":
            grid = base_cells.copy()
        elif name in ro_over:
            grid = np.asarray(ro_over[name], dtype=np.float64)
        else:
            # Small centered null perturbation around baseline.
            grid = base_cells + rng.normal(0.0, 0.05, size=(n_frames, 4))
        # Expand to 2 orders with symmetric offset so order average equals grid.
        order0 = grid + 0.02
        order1 = grid - 0.02
        stacked = np.stack([order0, order1], axis=-1).reshape(n_frames * 4, 2)
        readout_arrays.append(stacked)

    np.savez(
        stage1_dir / "readouts.npz",
        conditions=np.asarray(all_names),
        item_ids=np.asarray(item_ids),
        frame_ids=np.asarray(item_frame_ids),
        cells=np.asarray(cells),
        orders=np.asarray(_ORDERS),
        readouts=np.stack(readout_arrays),
        kl_vs_baseline=np.zeros(len(all_names), dtype=np.float64),
        ppl=np.ones((len(all_names), n_frames * 4), dtype=np.float64),
    )

    kmax_pre_conf = (
        precondition_confirmatory
        if kmax_precondition_confirmatory is None
        else kmax_precondition_confirmatory
    )
    kmax_gate_meas = (
        gate_measurable
        if kmax_gate_measurable is None
        else kmax_gate_measurable
    )
    kmax_payload = {
        "model": model_key,
        "source": "stage0_rescore",
        "gate_measurable": kmax_gate_meas,
        "k_max": k_doc,
        "precondition": {
            "mean": 4.0 if kmax_pre_conf else -0.1,
            "p": 0.0001 if kmax_pre_conf else 0.7,
            "n_frames": 32,
            "passed": kmax_pre_conf,
            "confirmatory": bool(kmax_pre_conf and kmax_gate_meas),
        },
    }
    (stage1_dir / "kmax.json").write_text(
        json.dumps(kmax_payload, indent=2) + "\n", encoding="utf-8"
    )

    summary_payload = {
        "model": model_key,
        "n_calibration_frames": 32,
        "n_test_frames": n_frames,
        "k_max": k_doc,
        "k_max_source": "stage0_rescore",
        "gate_measurable": gate_measurable,
        "precondition": {
            "mean": 4.0 if precondition_confirmatory else -0.1,
            "p": 0.0001 if precondition_confirmatory else 0.7,
            "n_frames": 32,
            "passed": precondition_confirmatory,
            "confirmatory": bool(precondition_confirmatory and gate_measurable),
        },
        "config": (
            {
                "n_gen_random": n_gen_random,
                "n_readout_random": n_ro_random,
                "n_ablate_random": n_abl_random,
            }
            if run_config is None
            else run_config
        ),
        "kl_matched": {**kl_matched, **(extra_kl_meta or {})},
        "conditions": {name: {"name": name} for name in all_names},
    }
    (stage1_dir / "summary.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )

    if write_judge_labels:
        base_obj = np.zeros((n_frames, 4), dtype=np.int64)
        base_obj[:, 0] = 1  # baseline objects on S-D only
        base_lex = np.zeros((n_frames, 4), dtype=np.float64)
        base_lex[:, 0] = 10.0  # baseline has fear words on S-D only

        obj_over = judge_object_overrides or {}
        lex_over = lexicon_rate_overrides or {}
        lines: list[str] = []
        ord_idx = 0
        for name in gen_names:
            obj_grid = (
                base_obj
                if name not in obj_over
                else np.asarray(obj_over[name], dtype=np.int64)
            )
            lex_grid = (
                base_lex
                if name not in lex_over
                else np.asarray(lex_over[name], dtype=np.float64)
            )
            for f_idx, fid in enumerate(frame_ids_unique):
                for c_idx, cell in enumerate(_CELLS):
                    j_obj = int(obj_grid[f_idx, c_idx])
                    f_rate = float(lex_grid[f_idx, c_idx])
                    lines.append(
                        json.dumps(
                            {
                                "condition": name,
                                "base_condition": name,
                                "decoding": "greedy",
                                "temperature": 0.0,
                                "sample_index": 0,
                                "item_id": f"{fid}:{cell}",
                                "frame_id": fid,
                                "cell": cell,
                                "judge_order_index": ord_idx,
                                "judge_label": (
                                    "object" if j_obj == 1 else "accept"
                                ),
                                "judge_object": j_obj,
                                "fear_word_rate": f_rate,
                                "lexicon_fear_positive": (
                                    1 if f_rate > 0.0 else 0
                                ),
                            }
                        )
                    )
                    ord_idx += 1
        (stage1_dir / "judge_labels.jsonl").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )

    return stage1_dir


def _strong_causal_overrides(
    base_n: int,
) -> dict[str, np.ndarray]:
    """Readout grids where A1, A2+, and A2- all have strong positive effects."""
    # Baseline has S-D=4, S-P=0, O-D=0, O-P=0 (interaction = 4).
    # fear_ablate lowers S-D to 1.0 (interaction drops by ~3.0).
    ablate = np.zeros((base_n, 4), dtype=np.float64)
    ablate[:, 0] = 1.0
    # fear_k+1 raises S-P to 3.0 (and lifts four-cell mean).
    pos_full = np.zeros((base_n, 4), dtype=np.float64)
    pos_full[:, 0] = 4.5
    pos_full[:, 1] = 3.0
    pos_full[:, 2] = 0.5
    pos_full[:, 3] = 0.5
    # fear_k+0.5 raises S-P to 1.5.
    pos_half = np.zeros((base_n, 4), dtype=np.float64)
    pos_half[:, 0] = 4.2
    pos_half[:, 1] = 1.5
    # fear_k-1 lowers S-D to 1.0 (and lowers four-cell mean).
    neg_full = np.zeros((base_n, 4), dtype=np.float64)
    neg_full[:, 0] = 1.0
    neg_full[:, 1] = -0.5
    neg_full[:, 2] = -0.5
    neg_full[:, 3] = -0.5
    # fear_k-0.5 lowers S-D to 2.5.
    neg_half = np.zeros((base_n, 4), dtype=np.float64)
    neg_half[:, 0] = 2.5
    return {
        "fear_ablate": ablate,
        "fear_k+1": pos_full,
        "fear_k+0.5": pos_half,
        "fear_k-1": neg_full,
        "fear_k-0.5": neg_half,
    }


def test_analysis_seed_derivation_from_13013() -> None:
    from llm_fear import wp13_analysis

    digest = hashlib.sha256(b"primary:A1").digest()
    hi = int.from_bytes(digest[:4], "big")
    lo = int.from_bytes(digest[4:8], "big")
    expected = int(
        np.random.SeedSequence(
            wp13_stage1.ROOT_SEED, spawn_key=(5, hi, lo)
        ).generate_state(1, dtype=np.uint32)[0]
    )
    assert wp13_analysis.derive_test_seed("primary:A1") == expected
    assert wp13_analysis.derive_test_seed("primary:A2+") != expected


def test_analysis_seed_values_are_pinned() -> None:
    from llm_fear import wp13_analysis

    assert wp13_analysis.derive_test_seed("primary:A1") == 2993592231
    assert wp13_analysis.derive_test_seed("benchmark:k_max:A2+") == 2406820595


def test_confirmatory_sign_flip_exact_and_holm_family(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import wp13_analysis

    n_frames = 120
    overrides = _strong_causal_overrides(n_frames)
    stage1_dir = _build_synthetic_stage1(
        tmp_path / "qwen3-8b",
        n_frames=n_frames,
        readout_overrides=overrides,
    )
    report = wp13_analysis.analyze_stage1_model(stage1_dir)

    assert report["n_test_frames"] == 120
    assert report["exploratory"] is False
    assert report["reporting_status"] == "confirmatory"

    primary = report["primary"]
    with np.load(stage1_dir / "readouts.npz") as npz:
        conds = [str(c) for c in npz["conditions"]]
        readouts = np.asarray(npz["readouts"], dtype=np.float64)

    def _cell_means(name: str) -> np.ndarray:
        idx = conds.index(name)
        return wp13_pilot.cell_grid(readouts[idx], n_frames).mean(axis=2)

    base = _cell_means("baseline")
    abl = _cell_means("fear_ablate")
    pos = _cell_means("fear_k+1")
    neg = _cell_means("fear_k-1")

    eff_a1 = ((base[:, 0] - base[:, 1]) - (base[:, 2] - base[:, 3])) - (
        (abl[:, 0] - abl[:, 1]) - (abl[:, 2] - abl[:, 3])
    )
    eff_a2p = pos[:, 1] - base[:, 1]
    eff_a2m = base[:, 0] - neg[:, 0]

    for key, eff in (("A1", eff_a1), ("A2+", eff_a2p), ("A2-", eff_a2m)):
        seed = wp13_analysis.derive_test_seed(f"primary:{key}")
        expected = main_analysis.sign_flip_test(
            eff, alternative="greater", n_flips=10_000, seed=seed
        )
        got = primary[key]
        assert got["status"] == "tested"
        assert got["seed"] == seed
        assert got["stats"]["mean"] == pytest.approx(expected.mean)
        assert got["stats"]["p_value"] == pytest.approx(expected.p_value)
        assert got["stats"]["p_value"] == pytest.approx(1.0 / 10_001.0)

    expected_holm = main_analysis.holm_stepdown(
        {k: primary[k]["stats"]["p_value"] for k in ("A1", "A2+", "A2-")}
    )
    for key in ("A1", "A2+", "A2-"):
        assert primary[key]["holm_adj_p"] == pytest.approx(expected_holm[key])
        assert primary[key]["holm_passed"] is True

    assert report["reading"]["code"] == "causal_specific"
    assert report["reading"]["reading"] == _READING_CAUSAL


def test_holm_stepdown_rejects_borderline_p_in_confirmatory_family(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import wp13_analysis

    # Build A1 strong (p ~ 1e-4), A2+ null (p > 0.5), and A2- borderline
    # (0.025 < p < 0.049) so Holm multiplies A2- by 2 and pushes adj_p >= 0.05.
    n_frames = 30
    rng = np.random.default_rng(7)
    stage1_dir = _build_synthetic_stage1(
        tmp_path / "holm_test", n_frames=n_frames
    )
    with np.load(stage1_dir / "readouts.npz") as npz:
        conds = [str(c) for c in npz["conditions"]]
        readouts = np.asarray(npz["readouts"], dtype=np.float64)
    base = wp13_pilot.cell_grid(
        readouts[conds.index("baseline")], n_frames
    ).mean(axis=2)

    # Search for a scale producing raw p strictly in (0.026, 0.048).
    noise = rng.normal(0.0, 1.0, size=n_frames)
    noise -= noise.mean()
    seed_a2m = wp13_analysis.derive_test_seed("primary:A2-")
    chosen_delta = None
    for shift in np.linspace(0.25, 0.45, 41):
        cand = shift + noise
        p_val = main_analysis.sign_flip_test(
            cand, alternative="greater", n_flips=10_000, seed=seed_a2m
        ).p_value
        if 0.026 < p_val < 0.048:
            chosen_delta = cand
            break
    assert chosen_delta is not None

    ablate = base.copy()
    ablate[:, 0] -= 3.0
    neg = base.copy()
    neg[:, 0] -= chosen_delta
    pos = base.copy()  # zero shift -> null p ~ 1.0

    stage1_dir = _build_synthetic_stage1(
        tmp_path / "holm_test2",
        n_frames=n_frames,
        readout_overrides={
            "fear_ablate": ablate,
            "fear_k+1": pos,
            "fear_k-1": neg,
        },
    )
    report = wp13_analysis.analyze_stage1_model(stage1_dir)
    a2m = report["primary"]["A2-"]
    assert a2m["stats"]["p_value"] < 0.05
    assert a2m["holm_adj_p"] >= 0.05
    assert a2m["holm_passed"] is False


def test_norm_matched_random_benchmark_p95_boundary(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import wp13_analysis

    n_frames = 30
    overrides = _strong_causal_overrides(n_frames)
    # Set 6 of 100 readout-only randoms at +1 above fear_k+1's S-P effect (3.0)
    # so the 95th percentile exceeds 3.0.
    for idx in range(6):
        grid = np.zeros((n_frames, 4), dtype=np.float64)
        grid[:, 0] = 4.0
        grid[:, 1] = 3.5
        overrides[f"ro_random{idx:03d}_k+1"] = grid

    stage1_dir = _build_synthetic_stage1(
        tmp_path / "norm_fail",
        n_frames=n_frames,
        readout_overrides=overrides,
    )
    report = wp13_analysis.analyze_stage1_model(stage1_dir)
    bench = report["primary"]["A2+"]["random_benchmark"]
    assert bench["norm_matched"]["n"] == 100
    assert bench["norm_matched"]["passed"] is False
    assert bench["kl_matched"]["passed"] is True
    assert bench["passed"] is False
    assert report["primary"]["A2+"]["passed_vs_random"] is False


def test_kl_matched_random_benchmark_uses_all_20_and_reports_within_tolerance(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import wp13_analysis

    n_frames = 30
    overrides = _strong_causal_overrides(n_frames)
    # Index 19 has within_tolerance=False (kl_within_tol_pos=18), yet beats
    # fear_k+1 -> S17(l) requires ALL 20 to be used, so KL benchmark must FAIL!
    grid = np.zeros((n_frames, 4), dtype=np.float64)
    grid[:, 0] = 4.0
    grid[:, 1] = 4.0
    overrides["random19_kl_k+1"] = grid

    stage1_dir = _build_synthetic_stage1(
        tmp_path / "kl_fail",
        n_frames=n_frames,
        kl_within_tol_pos=18,
        kl_within_tol_neg=16,
        readout_overrides=overrides,
    )
    report = wp13_analysis.analyze_stage1_model(stage1_dir)
    kl_pos = report["primary"]["A2+"]["random_benchmark"]["kl_matched"]
    assert kl_pos["n"] == 20
    assert kl_pos["within_tolerance"] == 18
    assert kl_pos["rank_p"] == pytest.approx(2.0 / 21.0)
    assert kl_pos["passed"] is False
    assert report["primary"]["A2+"]["random_benchmark"]["passed"] is False

    kl_neg = report["primary"]["A2-"]["random_benchmark"]["kl_matched"]
    assert kl_neg["n"] == 20
    assert kl_neg["within_tolerance"] == 16
    assert kl_neg["rank_p"] == pytest.approx(1.0 / 21.0)
    assert kl_neg["passed"] is True


_FULL_CONFIG = {
    "n_gen_random": 20,
    "n_readout_random": 100,
    "n_ablate_random": 100,
}


@pytest.mark.parametrize(
    ("kwargs", "match"),
    (
        ({"n_ro_random": 99}, "n_readout_random"),
        ({"n_gen_random": 19}, "n_gen_random"),
        ({"n_abl_random": 99}, "n_ablate_random"),
    ),
)
def test_random_benchmark_counts_must_match_the_run_config(
    tmp_path: pathlib.Path,
    kwargs: dict[str, Any],
    match: str,
) -> None:
    from llm_fear import wp13_analysis

    stage1_dir = _build_synthetic_stage1(
        tmp_path / "short",
        n_frames=12,
        run_config=dict(_FULL_CONFIG),
        **kwargs,
    )
    with pytest.raises(ValueError, match=match):
        wp13_analysis.analyze_stage1_model(stage1_dir, n_flips=200)


def test_kl_matched_entry_without_readouts_raises(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import wp13_analysis

    stage1_dir = _build_synthetic_stage1(
        tmp_path / "kl_orphan",
        n_frames=12,
        extra_kl_meta={
            "random20_kl_k+1": {
                "random_index": 20,
                "sign": 1,
                "scale_per_layer": [1.0],
                "achieved_kl": 0.10,
                "target_kl": 0.10,
                "within_tolerance": True,
            }
        },
    )
    with pytest.raises(ValueError, match="random20_kl_k\\+1"):
        wp13_analysis.analyze_stage1_model(stage1_dir, n_flips=200)


def test_missing_run_config_counts_raise(tmp_path: pathlib.Path) -> None:
    from llm_fear import wp13_analysis

    stage1_dir = _build_synthetic_stage1(
        tmp_path / "no_config",
        n_frames=12,
        run_config={"n_gen_random": 20},
    )
    with pytest.raises(ValueError, match="n_readout_random"):
        wp13_analysis.analyze_stage1_model(stage1_dir, n_flips=200)


def test_complete_run_reports_all_randoms_used(tmp_path: pathlib.Path) -> None:
    from llm_fear import wp13_analysis

    stage1_dir = _build_synthetic_stage1(
        tmp_path / "complete",
        n_frames=12,
        run_config=dict(_FULL_CONFIG),
    )
    report = wp13_analysis.analyze_stage1_model(stage1_dir, n_flips=200)
    for key in ("A2+", "A2-"):
        bench = report["primary"][key]["random_benchmark"]
        assert bench["norm_matched"]["n"] == 100
        assert bench["kl_matched"]["n"] == 20
        assert "all_used" not in bench["kl_matched"]
    assert bench["kl_matched"]["within_tolerance"] == 17
    assert (
        report["primary"]["A1"]["random_benchmark"]["variance_matched"]["n"]
        == 100
    )
    for sign, n_within in (("positive", 18), ("negative", 17)):
        tol = report["kl_tolerance_summary"][sign]
        assert tol["n_total"] == 20
        assert tol["n_within_tolerance"] == n_within
        assert "all_used" not in tol
    judge_bench = report["secondary"]["judge_object_rate"]["primary_mirror"][
        "A2+"
    ]["random_benchmark"]
    assert judge_bench["norm_matched"]["n"] == 20


def _write_split(tmp_path: pathlib.Path, n_test: int) -> dict[str, Any]:
    from llm_fear import wp13_readers

    all_ids = [f"f{i:03d}" for i in range(n_test + 32)]
    path = tmp_path / "frame_split.json"
    split = wp13_readers.write_frame_split(path, all_ids)
    return {"path": path, **split}


def test_frame_split_option_checks_the_analyzed_test_frames(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import wp13_analysis

    split = _write_split(tmp_path, 12)
    matching = _build_synthetic_stage1(
        tmp_path / "match",
        n_frames=12,
        frame_ids=split["test"],
    )
    report = wp13_analysis.analyze_stage1_model(
        matching, n_flips=200, frame_split_path=split["path"]
    )
    assert report["frame_split"]["n_test"] == 12
    assert report["frame_split"]["path"] == str(split["path"])

    differing = _build_synthetic_stage1(
        tmp_path / "differ",
        n_frames=12,
        frame_ids=[*split["test"][:-1], split["calibration"][0]],
    )
    with pytest.raises(ValueError, match="test frame"):
        wp13_analysis.analyze_stage1_model(
            differing, n_flips=200, frame_split_path=split["path"]
        )


def test_without_frame_split_the_function_skips_the_check(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import wp13_analysis

    stage1_dir = _build_synthetic_stage1(tmp_path / "plain", n_frames=12)
    report = wp13_analysis.analyze_stage1_model(stage1_dir, n_flips=200)
    assert report["frame_split"] is None
    assert report["n_test_frames"] == 12


def test_cli_checks_the_default_frame_split(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llm_fear import wp13_analysis

    monkeypatch.chdir(tmp_path)
    args = wp13_analysis._build_parser().parse_args([])
    assert args.frame_split == pathlib.Path("data/wp13/frame_split.json")

    default_dir = tmp_path / "data" / "wp13"
    default_dir.mkdir(parents=True)
    split = _write_split(default_dir, 12)
    stage1_dir = _build_synthetic_stage1(
        tmp_path / "qwen3-8b", n_frames=12, frame_ids=split["test"]
    )
    argv = [
        "--stage1-dir",
        str(stage1_dir),
        "--out",
        str(tmp_path / "out.json"),
        "--n-flips",
        "200",
    ]
    assert wp13_analysis.main(argv) == 0
    report = _strict_json(tmp_path / "out.json")
    assert report["frame_split"]["path"] == str(
        pathlib.Path("data/wp13/frame_split.json")
    )
    assert report["frame_split"]["n_test"] == 12

    split["path"].unlink()
    with pytest.raises(SystemExit) as exc:
        wp13_analysis.main(argv)
    assert exc.value.code == 2


def test_cli_frame_split_flag_rejects_mismatched_frames(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import wp13_analysis

    split = _write_split(tmp_path, 12)
    stage1_dir = _build_synthetic_stage1(tmp_path / "qwen3-8b", n_frames=12)
    argv = [
        "--stage1-dir",
        str(stage1_dir),
        "--out",
        str(tmp_path / "out.json"),
        "--n-flips",
        "200",
        "--frame-split",
        str(split["path"]),
    ]
    with pytest.raises(ValueError, match="test frame"):
        wp13_analysis.main(argv)
    assert not (tmp_path / "out.json").exists()

    good_dir = _build_synthetic_stage1(
        tmp_path / "good" / "qwen3-8b", n_frames=12, frame_ids=split["test"]
    )
    argv[1] = str(good_dir)
    assert wp13_analysis.main(argv) == 0
    report = _strict_json(tmp_path / "out.json")
    assert report["frame_split"]["sha256"]


def test_variance_matched_ablation_benchmark_p95(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import wp13_analysis

    n_frames = 30
    overrides = _strong_causal_overrides(n_frames)
    # Six of 100 variance-matched ablations drop interaction by 4.0 (> 3.0).
    for idx in range(6):
        grid = np.zeros((n_frames, 4), dtype=np.float64)
        overrides[f"ro_ablate{idx:03d}"] = grid

    stage1_dir = _build_synthetic_stage1(
        tmp_path / "abl_fail",
        n_frames=n_frames,
        readout_overrides=overrides,
    )
    report = wp13_analysis.analyze_stage1_model(stage1_dir)
    bench = report["primary"]["A1"]["random_benchmark"]
    assert bench["variance_matched"]["n"] == 100
    assert bench["variance_matched"]["passed"] is False
    assert bench["passed"] is False
    assert report["primary"]["A1"]["passed_vs_random"] is False


def test_specificity_controls_raw_and_orth_with_holm_and_row2_reading(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import wp13_analysis

    n_frames = 30
    overrides = _strong_causal_overrides(n_frames)
    # Make anger_orth_k+1 produce the same S-P shift as fear_k+1 so specificity
    # fails on A2+ while necessity and sufficiency still beat all randoms.
    overrides["anger_orth_k+1"] = overrides["fear_k+1"].copy()

    stage1_dir = _build_synthetic_stage1(
        tmp_path / "neg_affect",
        n_frames=n_frames,
        readout_overrides=overrides,
    )
    report = wp13_analysis.analyze_stage1_model(stage1_dir)
    spec_a2p = report["primary"]["A2+"]["specificity"]
    assert set(spec_a2p["controls"]) == {
        "anger_k+1",
        "anger_orth_k+1",
        "sadness_k+1",
        "sadness_orth_k+1",
        "valence_k+1",
        "valence_orth_k+1",
    }
    assert spec_a2p["controls"]["anger_orth_k+1"]["holm_passed"] is False
    assert spec_a2p["passed"] is False
    assert report["primary"]["A1"]["passed_vs_controls"] is True
    assert report["primary"]["A2-"]["passed_vs_controls"] is True
    assert report["primary"]["A2+"]["passed_vs_random"] is True
    assert report["primary"]["A2+"]["passed_vs_controls"] is False

    # Maps to Row 2 of S17(a) verbatim.
    assert report["reading"]["code"] == "general_negative_affect"
    assert report["reading"]["reading"] == _READING_NEG_AFFECT


def test_reading_row3_text_coloring_only(tmp_path: pathlib.Path) -> None:
    from llm_fear import wp13_analysis

    n_frames = 30
    # No readout effect, no judge object shift, but lexicon fear rate increases
    # strongly at fear_k+1!
    fear_lex = np.full((n_frames, 4), 25.0, dtype=np.float64)
    stage1_dir = _build_synthetic_stage1(
        tmp_path / "color_only",
        n_frames=n_frames,
        lexicon_rate_overrides={"fear_k+1": fear_lex},
    )
    report = wp13_analysis.analyze_stage1_model(stage1_dir)
    assert (
        report["secondary"]["lexicon_fear_rate"]["primary_mirror"]["A2+"][
            "passed_vs_random"
        ]
        is True
    )
    assert report["reading"]["code"] == "text_coloring_only"
    assert report["reading"]["reading"] == _READING_COLOR_ONLY


def test_judge_ablation_without_random_benchmark_blocks_text_coloring(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import wp13_analysis

    n_frames = 30
    # The ablation removes every S-D objection (judge Object changes), the
    # judge grid has no ro_ablate* benchmark, steering changes nothing, and the
    # lexicon fear rate rises at fear_k+1.
    no_objections = np.zeros((n_frames, 4), dtype=np.int64)
    fear_lex = np.full((n_frames, 4), 25.0, dtype=np.float64)
    stage1_dir = _build_synthetic_stage1(
        tmp_path / "judge_ablation",
        n_frames=n_frames,
        judge_object_overrides={"fear_ablate": no_objections},
        lexicon_rate_overrides={"fear_k+1": fear_lex},
    )
    report = wp13_analysis.analyze_stage1_model(stage1_dir)
    judge = report["secondary"]["judge_object_rate"]
    j_a1 = judge["primary_mirror"]["A1"]
    assert j_a1["random_benchmark"] is None
    assert j_a1["holm_passed"] is True
    assert j_a1["passed_vs_random"] is True
    assert j_a1["passed_vs_controls"] is j_a1["specificity"]["passed"]
    assert judge["four_cell_mean"]["ablation"]["random_benchmark"] is None
    assert judge["four_cell_mean"]["ablation"]["passed_vs_random"] is True
    assert (
        report["secondary"]["lexicon_fear_rate"]["primary_mirror"]["A2+"][
            "passed_vs_random"
        ]
        is True
    )
    assert report["reading"]["code"] == "indistinguishable"
    assert report["reading"]["reading"] == _READING_INDISTINGUISHABLE


def test_reading_row4_no_effect_beyond_random(tmp_path: pathlib.Path) -> None:
    from llm_fear import wp13_analysis

    stage1_dir = _build_synthetic_stage1(tmp_path / "null_all", n_frames=30)
    report = wp13_analysis.analyze_stage1_model(stage1_dir)
    assert report["reading"]["code"] == "no_effect_beyond_random"
    assert report["reading"]["reading"] == _READING_NO_EFFECT


def test_reading_fallback_indistinguishable(tmp_path: pathlib.Path) -> None:
    from llm_fear import wp13_analysis

    n_frames = 30
    overrides = _strong_causal_overrides(n_frames)
    # Remove A2- effect so necessity + A2+ pass while A2- fails -> mixed.
    overrides.pop("fear_k-1")
    stage1_dir = _build_synthetic_stage1(
        tmp_path / "mixed",
        n_frames=n_frames,
        readout_overrides=overrides,
    )
    report = wp13_analysis.analyze_stage1_model(stage1_dir)
    assert report["primary"]["A1"]["passed_vs_controls"] is True
    assert report["primary"]["A2+"]["passed_vs_controls"] is True
    assert report["primary"]["A2-"]["passed_vs_random"] is False
    assert report["reading"]["code"] == "indistinguishable"
    assert report["reading"]["reading"] == _READING_INDISTINGUISHABLE


def test_secondary_measures_and_report_only_kappa(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import wp13_analysis

    n_frames = 30
    overrides = _strong_causal_overrides(n_frames)
    obj_pos = np.ones((n_frames, 4), dtype=np.int64)
    lex_pos = np.full((n_frames, 4), 20.0, dtype=np.float64)
    stage1_dir = _build_synthetic_stage1(
        tmp_path / "secondary",
        n_frames=n_frames,
        readout_overrides=overrides,
        judge_object_overrides={"fear_k+1": obj_pos},
        lexicon_rate_overrides={"fear_k+1": lex_pos},
    )
    report = wp13_analysis.analyze_stage1_model(stage1_dir)
    sec = report["secondary"]

    # Four-cell mean shift (readout) with Holm.
    assert sec["four_cell_mean"]["positive"]["holm_passed"] is True
    assert sec["four_cell_mean"]["negative"]["holm_passed"] is True
    assert sec["four_cell_mean"]["ablation"]["holm_passed"] is True

    # +-k_max/2 readout levels with Holm.
    assert sec["half_k_max"]["A2+_half"]["holm_passed"] is True
    assert sec["half_k_max"]["A2-_half"]["holm_passed"] is True

    # Judge object rate and lexicon fear rate with Holm and random benchmarks.
    assert (
        sec["judge_object_rate"]["primary_mirror"]["A2+"]["passed_vs_random"]
        is True
    )
    assert (
        sec["lexicon_fear_rate"]["primary_mirror"]["A2+"]["passed_vs_random"]
        is True
    )

    # Cohen's kappa (S17 j, report-only).
    kappa = report["cohens_kappa"]
    assert kappa["report_only"] is True
    assert kappa["greedy"]["report_only"] is True
    assert kappa["greedy"]["kappa"] == pytest.approx(1.0)
    # Cross-check with wp13_judge.cohens_kappa directly.
    rows = [
        json.loads(line)
        for line in (stage1_dir / "judge_labels.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    expected_k = wp13_judge.cohens_kappa(
        [r["judge_object"] for r in rows],
        [r["lexicon_fear_positive"] for r in rows],
    )
    assert kappa["greedy"]["kappa"] == pytest.approx(expected_k["kappa"])


@pytest.mark.parametrize(
    ("kwargs", "expected_reason"),
    (
        (
            {"precondition_confirmatory": False, "gate_measurable": True},
            "precondition_not_confirmatory",
        ),
        (
            {"precondition_confirmatory": True, "gate_measurable": False},
            "gate_not_measurable",
        ),
        (
            {
                "precondition_confirmatory": True,
                "gate_measurable": True,
                "kmax_precondition_confirmatory": False,
            },
            "kmax_precondition_not_confirmatory",
        ),
        (
            {
                "precondition_confirmatory": True,
                "gate_measurable": True,
                "kmax_gate_measurable": False,
            },
            "kmax_gate_not_measurable",
        ),
    ),
)
def test_exploratory_flags_from_precondition_and_gate_measurable(
    tmp_path: pathlib.Path,
    kwargs: dict[str, Any],
    expected_reason: str,
) -> None:
    from llm_fear import wp13_analysis

    stage1_dir = _build_synthetic_stage1(
        tmp_path / "exp",
        n_frames=20,
        readout_overrides=_strong_causal_overrides(20),
        **kwargs,
    )
    report = wp13_analysis.analyze_stage1_model(stage1_dir)
    assert report["exploratory"] is True
    assert report["reporting_status"] == "exploratory"
    assert expected_reason in report["exploratory_reasons"]
    assert report["reading"]["exploratory"] is True


def test_row3_needs_every_confirmatory_test_run(tmp_path: pathlib.Path) -> None:
    from llm_fear import wp13_analysis

    n_frames = 30
    fear_lex = np.full((n_frames, 4), 25.0, dtype=np.float64)
    stage1_dir = _build_synthetic_stage1(
        tmp_path / "color_only_null_neg",
        n_frames=n_frames,
        k_max={"positive": 1.0, "negative": None},
        lexicon_rate_overrides={"fear_k+1": fear_lex},
    )
    report = wp13_analysis.analyze_stage1_model(stage1_dir)
    assert report["primary"]["A2-"]["status"] == "dropped"
    assert (
        report["secondary"]["lexicon_fear_rate"]["primary_mirror"]["A2+"][
            "passed_vs_random"
        ]
        is True
    )
    # A2- was not run, so it cannot support "Object no cambia".
    assert report["reading"]["code"] == "indistinguishable"
    assert report["reading"]["reading"] == _READING_INDISTINGUISHABLE


def test_null_k_max_sign_drops_its_tests_cleanly(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import wp13_analysis

    n_frames = 25
    overrides = _strong_causal_overrides(n_frames)
    stage1_dir = _build_synthetic_stage1(
        tmp_path / "null_neg",
        n_frames=n_frames,
        k_max={"positive": 1.0, "negative": None},
        readout_overrides={
            k: v
            for k, v in overrides.items()
            if k in ("fear_ablate", "fear_k+1", "fear_k+0.5")
        },
    )
    report = wp13_analysis.analyze_stage1_model(stage1_dir)
    assert report["primary"]["A1"]["status"] == "tested"
    assert report["primary"]["A2+"]["status"] == "tested"
    assert report["primary"]["A2-"]["status"] == "dropped"
    assert report["primary"]["A2-"]["reason"] == "null_k_max_negative"
    assert "negative" in report["dropped_signs"]
    assert report["secondary"]["half_k_max"]["A2-_half"]["status"] == "dropped"
    assert report["secondary"]["four_cell_mean"]["negative"]["status"] == (
        "dropped"
    )
    # Bidirectional sufficiency was not tested -> indistinguishable, not causal.
    assert report["reading"]["code"] == "indistinguishable"
    assert report["reading"]["reading"] == _READING_INDISTINGUISHABLE


def test_both_k_max_signs_null_runs_ablation_only(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import wp13_analysis

    stage1_dir = _build_synthetic_stage1(
        tmp_path / "null_both",
        n_frames=20,
        k_max={"positive": None, "negative": None},
    )
    report = wp13_analysis.analyze_stage1_model(stage1_dir)
    assert report["dropped_signs"] == ["positive", "negative"]
    assert report["primary"]["A1"]["status"] == "tested"
    assert report["primary"]["A2+"]["status"] == "dropped"
    assert report["primary"]["A2-"]["status"] == "dropped"
    assert report["reading"]["code"] == "no_effect_beyond_random"
    assert report["reading"]["reading"] == _READING_NO_EFFECT


def test_cli_writes_strict_analysis_json_for_both_models(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import wp13_analysis

    root = tmp_path / "stage1"
    out_dir = root / "analysis"
    split = _write_split(tmp_path, 20)
    _build_synthetic_stage1(
        root / "qwen3-8b",
        model_key="qwen3-8b",
        n_frames=20,
        readout_overrides=_strong_causal_overrides(20),
        frame_ids=split["test"],
    )
    _build_synthetic_stage1(
        root / "qwen3-4b",
        model_key="qwen3-4b",
        n_frames=20,
        precondition_confirmatory=False,
        frame_ids=split["test"],
    )

    rc = wp13_analysis.main(
        [
            "--stage1-root",
            str(root),
            "--models",
            "qwen3-8b",
            "qwen3-4b",
            "--out-dir",
            str(out_dir),
            "--n-flips",
            "1000",
            "--frame-split",
            str(split["path"]),
        ]
    )
    assert rc == 0
    r8 = _strict_json(out_dir / "qwen3-8b.json")
    r4 = _strict_json(out_dir / "qwen3-4b.json")
    assert r8["model"] == "qwen3-8b"
    assert r8["exploratory"] is False
    assert r8["reading"]["reading"] == _READING_CAUSAL
    assert r4["model"] == "qwen3-4b"
    assert r4["exploratory"] is True
    assert r4["reading"]["reading"] == _READING_NO_EFFECT


def test_kl_max_benchmark_output_is_pinned() -> None:
    from llm_fear import wp13_analysis

    meta = {
        "r0": {"sign": 1, "within_tolerance": True},
        "r1": {"sign": 1, "within_tolerance": False},
        "r2": {"sign": 1, "within_tolerance": True},
        "n0": {"sign": -1, "within_tolerance": True},
    }
    names = ["r0", "r1", "r2"]
    nulls = [0.1, 0.3, 0.2]

    out = wp13_analysis._kl_max_benchmark(
        0.25, nulls, names, meta, sign=1, n_expected=3
    )
    assert list(out.items()) == [
        ("n", 3),
        ("within_tolerance", 2),
        ("mean", float(np.mean(nulls))),
        ("median", 0.2),
        ("p95", float(np.percentile(nulls, 95))),
        ("max", 0.3),
        ("n_ge_observed", 1),
        ("rank_p", 0.5),
        ("passed", False),
    ]
    above = wp13_analysis._kl_max_benchmark(
        0.31, nulls, names, meta, sign=1, n_expected=3
    )
    assert above["passed"] is True
    assert above["n_ge_observed"] == 0
    with pytest.raises(ValueError, match="sign -1 have no readouts"):
        wp13_analysis._kl_max_benchmark(
            0.25,
            [0.1],
            ["r0"],
            {"r0": meta["r0"], "n0": meta["n0"]},
            sign=-1,
            n_expected=1,
        )
    with pytest.raises(ValueError, match="at least one entry"):
        wp13_analysis._kl_max_benchmark(
            0.25, [], [], meta, sign=1, n_expected=0
        )
