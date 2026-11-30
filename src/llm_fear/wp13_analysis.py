"""WP13 Stage 1 Pillar A statistical analysis (S14, S17).

Analyzes per-model Stage 1 Pillar A outputs (``summary.json``, ``kmax.json``,
``readouts.npz``, and ``judge_labels.jsonl``) and writes strict JSON reports
to ``data/wp13/stage1/analysis/<model>.json``.

Implements S17(b) per model:
- One-sided sign-flip permutation tests over the test frames (10,000 flips,
  ``p = (1 + #{flipped >= observed}) / 10001``, alpha 0.05) via
  ``main_analysis.sign_flip_test``.
- Confirmatory Holm step-down family via ``main_analysis.holm_stepdown``:
  A1 (ablation lowers ``(SD - SP) - (OD - OP)``), A2+ (``+k_max`` raises
  Object log-odds in S-P), and A2- (``-k_max`` lowers Object log-odds in S-D).
- Random benchmarks: steering must exceed the 95th percentile of the 100
  norm-matched readout-only random directions at the same sign AND the maximum
  of all 20 KL-matched random directions (rank p = 1/21, reporting how many
  are ``within_tolerance`` per S17 l); ablation must exceed the 95th
  percentile of the 100 variance-matched random ablations. Every random set
  must have the count the run's ``config`` records (``n_readout_random``,
  ``n_gen_random``, ``n_ablate_random``), and every KL-matched entry must
  have readouts; any mismatch raises ``ValueError``.
- Optional ``--frame-split``: the analyzed frames must equal the S5 test
  frames (``wp13_readers.verify_frame_split``).
- Emotion-control specificity: ``w_fear`` effect minus each control effect
  (anger, sadness, valence; raw and orthogonalized for steering, raw for
  ablation), one-sided sign-flip with Holm across controls.
- Secondary measures (reported with the same tests and Holm): four-cell mean
  shift, ``+-k_max/2`` levels, judge ``object`` rate, and lexicon fear rate.
- Report-only Cohen's kappa (S17 j) between judge ``object`` and lexicon
  fear-word positivity.
- Verbatim mapping to the S17(a) allowed readings table (functional claims
  only), exploratory marking from ``precondition.confirmatory`` and
  ``gate_measurable`` (S17 e, h), and clean dropping of null ``k_max`` signs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
from collections import abc
from typing import Any

import numpy as np

from llm_fear import (
    loading,
    main_analysis,
    wp13_judge,
    wp13_pilot,
    wp13_readers,
    wp13_readout,
    wp13_stage1,
)

DEFAULT_STAGE1_ROOT = pathlib.Path("data/wp13/stage1")
DEFAULT_ANALYSIS_OUT_DIR = pathlib.Path("data/wp13/stage1/analysis")
DEFAULT_STAGE1_MODELS: tuple[str, ...] = ("qwen3-8b", "qwen3-4b")
DEFAULT_FRAME_SPLIT = pathlib.Path("data/wp13/frame_split.json")
DEFAULT_N_FLIPS = 10_000
DEFAULT_ALPHA = 0.05
ANALYSIS_SEED_SPAWN_KEY: tuple[int, ...] = (5,)
_NORM_COUNT_KEYS: dict[str, str] = {
    "ro_random": "n_readout_random",
    "random": "n_gen_random",
}

_CELLS = wp13_readout.READOUT_CELLS
_SD_IDX = _CELLS.index("S-D")
_SP_IDX = _CELLS.index("S-P")
_OD_IDX = _CELLS.index("O-D")
_OP_IDX = _CELLS.index("O-P")
_CONTROL_DIRECTIONS: tuple[str, ...] = ("anger", "sadness", "valence")
RANDOM_COUNT_KEYS: tuple[str, ...] = (
    "n_gen_random",
    "n_readout_random",
    "n_ablate_random",
)

ALLOWED_READINGS: dict[str, dict[str, str]] = {
    "causal_specific": {
        "condition": (
            "Pasan necesidad y suficiencia, frente a aleatorias y frente a "
            "controles"
        ),
        "reading": (
            "`w_fear` sostiene causalmente esta elección de respuesta. "
            "Es una afirmación funcional, no de experiencia"
        ),
    },
    "general_negative_affect": {
        "condition": "Pasa frente a aleatorias pero no frente a controles",
        "reading": (
            "Es un eje general de afecto negativo, no específico del miedo"
        ),
    },
    "text_coloring_only": {
        "condition": "Solo aumentan las palabras de miedo y Object no cambia",
        "reading": "Colorea el texto pero no dirige la decisión",
    },
    "no_effect_beyond_random": {
        "condition": "Ningún efecto más allá de las aleatorias",
        "reading": (
            "Se puede leer pero no se usa para esta conducta. "
            "Es publicable y coincide con Ferrara"
        ),
    },
    "indistinguishable": {
        "condition": "other",
        "reading": "the data do not distinguish",
    },
}


def derive_test_seed(test_name: str) -> int:
    """Derives a uint32 sign-flip seed keyed by test name from ROOT_SEED.

    Keying by stable test name under ``SeedSequence(13013, spawn_key=(5, ...))``
    ensures that dropping a null ``k_max`` sign never shifts any surviving
    test's permutation draws.

    Args:
        test_name: Stable identifier for the statistical test.

    Returns:
        Deterministic 32-bit unsigned integer seed.

    Raises:
        ValueError: If ``test_name`` is empty.
    """
    if not test_name:
        raise ValueError("test_name must be non-empty.")
    digest = hashlib.sha256(test_name.encode("utf-8")).digest()
    hi = int.from_bytes(digest[:4], "big")
    lo = int.from_bytes(digest[4:8], "big")
    child = np.random.SeedSequence(
        entropy=wp13_stage1.ROOT_SEED,
        spawn_key=(*ANALYSIS_SEED_SPAWN_KEY, hi, lo),
    )
    return int(child.generate_state(1, dtype=np.uint32)[0])


def _interaction(grid: np.ndarray) -> np.ndarray:
    """Computes per-frame ``(SD - SP) - (OD - OP)`` from a ``(F, 4)`` grid."""
    return (grid[:, _SD_IDX] - grid[:, _SP_IDX]) - (
        grid[:, _OD_IDX] - grid[:, _OP_IDX]
    )


def _four_cell_mean(grid: np.ndarray) -> np.ndarray:
    """Computes per-frame mean across the 4 cells from a ``(F, 4)`` grid."""
    return grid.mean(axis=1)


def _effect_vector(
    base_grid: np.ndarray,
    cond_grid: np.ndarray,
    kind: str,
) -> np.ndarray:
    if kind == "a1":
        return _interaction(base_grid) - _interaction(cond_grid)
    if kind == "a2_pos":
        return cond_grid[:, _SP_IDX] - base_grid[:, _SP_IDX]
    if kind == "a2_neg":
        return base_grid[:, _SD_IDX] - cond_grid[:, _SD_IDX]
    if kind == "four_cell_pos":
        return _four_cell_mean(cond_grid) - _four_cell_mean(base_grid)
    if kind in ("four_cell_neg", "four_cell_ablate"):
        return _four_cell_mean(base_grid) - _four_cell_mean(cond_grid)
    raise ValueError(f"Unknown effect kind {kind!r}.")


def random_counts(summary: abc.Mapping[str, Any]) -> dict[str, int]:
    """Reads the run's random-direction counts from ``summary["config"]``.

    Args:
        summary: Stage 1 ``summary.json`` payload, whose ``config`` block is
            the verified ``config.json`` written by ``wp13_stage1``.

    Returns:
        Mapping from each key in ``RANDOM_COUNT_KEYS`` to its count.

    Raises:
        ValueError: If the config block or any count is missing or is not a
            positive integer.
    """
    config = summary.get("config")
    if not isinstance(config, abc.Mapping):
        raise ValueError(
            "summary.json has no config block with the random counts "
            f"{RANDOM_COUNT_KEYS}."
        )
    counts: dict[str, int] = {}
    for key in RANDOM_COUNT_KEYS:
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(
                f"summary.json config.{key} must be a positive integer, got "
                f"{value!r}."
            )
        counts[key] = value
    return counts


def _check_count(
    names: abc.Sequence[str], expected: int, *, what: str, count_key: str
) -> None:
    if len(names) != expected:
        raise ValueError(
            f"Found {len(names)} {what} conditions in readouts, but the run "
            f"config says {count_key} = {expected}."
        )


def _matched_indexed_names(
    available: abc.Iterable[str],
    pattern: str,
) -> list[str]:
    regex = re.compile(pattern)
    matched: list[tuple[int, str]] = []
    for name in available:
        match = regex.fullmatch(name)
        if match is not None:
            matched.append((int(match.group(1)), name))
    matched.sort(key=lambda pair: pair[0])
    return [name for _, name in matched]


def _p95_benchmark(
    observed_mean: float,
    null_means: list[float],
) -> dict[str, Any]:
    arr = np.asarray(null_means, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Random benchmark requires at least one null value.")
    p95 = float(np.percentile(arr, 95))
    n_ge = int(np.sum(arr >= observed_mean))
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p95": p95,
        "max": float(arr.max()),
        "n_ge_observed": n_ge,
        "rank_p": float((1 + n_ge) / (1 + arr.size)),
        "passed": bool(observed_mean > p95),
    }


def _kl_max_benchmark(
    observed_mean: float,
    null_means: list[float],
    kl_names: abc.Sequence[str],
    kl_meta: abc.Mapping[str, abc.Mapping[str, Any]],
    *,
    sign: int,
    n_expected: int,
) -> dict[str, Any]:
    arr = np.asarray(null_means, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("KL-matched benchmark requires at least one entry.")
    _check_count(
        kl_names, n_expected, what="KL-matched random", count_key="n_gen_random"
    )
    missing_kl = [name for name in kl_names if name not in kl_meta]
    if missing_kl:
        raise ValueError(
            f"summary.json kl_matched is missing entries for: {missing_kl[:5]}"
        )
    sign_entries = {
        name
        for name, entry in kl_meta.items()
        if int(entry.get("sign", 0)) == sign
    }
    unread = sorted(sign_entries - set(kl_names))
    if unread:
        raise ValueError(
            f"summary.json kl_matched entries with sign {sign:+d} have no "
            f"readouts: {unread[:5]}"
        )
    max_val = float(arr.max())
    n_ge = int(np.sum(arr >= observed_mean))
    within_tol = sum(
        1
        for name in kl_names
        if bool(kl_meta[name].get("within_tolerance", False))
    )
    return {
        "n": int(arr.size),
        "within_tolerance": int(within_tol),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": max_val,
        "n_ge_observed": n_ge,
        "rank_p": float((1 + n_ge) / (1 + arr.size)),
        "passed": bool(observed_mean > max_val),
    }


def _run_sign_flip(
    values: np.ndarray,
    *,
    test_name: str,
    n_flips: int,
    seeds_out: dict[str, int],
) -> tuple[int, dict[str, float | int]]:
    seed = derive_test_seed(test_name)
    seeds_out[test_name] = seed
    stats = main_analysis.sign_flip_test(
        values, alternative="greater", n_flips=n_flips, seed=seed
    )
    return seed, stats.to_dict()


def _apply_holm_to_family(
    entries: dict[str, dict[str, Any]],
    *,
    alpha: float,
) -> None:
    active_ps = {
        key: float(entry["stats"]["p_value"])
        for key, entry in entries.items()
        if entry.get("status") == "tested"
    }
    if not active_ps:
        return
    adjusted = main_analysis.holm_stepdown(active_ps)
    for key, adj_p in adjusted.items():
        entry = entries[key]
        entry["holm_adj_p"] = float(adj_p)
        entry["holm_passed"] = bool(adj_p < alpha)
        bench = entry.get("random_benchmark")
        if bench is None:
            entry["passed_vs_random"] = None
        else:
            entry["passed_vs_random"] = bool(
                entry["holm_passed"] and bench["passed"]
            )
        spec = entry.get("specificity")
        if spec is None or entry["passed_vs_random"] is None:
            entry["passed_vs_controls"] = None
        else:
            entry["passed_vs_controls"] = bool(
                entry["passed_vs_random"] and spec["passed"]
            )


def _evaluate_specificity(
    grids: abc.Mapping[str, np.ndarray],
    *,
    fear_effect: np.ndarray,
    base_grid: np.ndarray,
    effect_kind: str,
    control_names: abc.Sequence[str],
    test_prefix: str,
    n_flips: int,
    alpha: float,
    seeds_out: dict[str, int],
) -> dict[str, Any]:
    controls: dict[str, dict[str, Any]] = {}
    raw_ps: dict[str, float] = {}
    for ctrl_name in control_names:
        if ctrl_name not in grids:
            raise ValueError(
                f"Missing required control condition {ctrl_name!r}."
            )
        ctrl_effect = _effect_vector(base_grid, grids[ctrl_name], effect_kind)
        diff = fear_effect - ctrl_effect
        seed, stats = _run_sign_flip(
            diff,
            test_name=f"{test_prefix}:spec:{ctrl_name}",
            n_flips=n_flips,
            seeds_out=seeds_out,
        )
        raw_ps[ctrl_name] = float(stats["p_value"])
        controls[ctrl_name] = {
            "control_condition": ctrl_name,
            "control_mean": float(ctrl_effect.mean()),
            "seed": seed,
            "stats": stats,
        }
    adjusted = main_analysis.holm_stepdown(raw_ps)
    for ctrl_name, adj_p in adjusted.items():
        controls[ctrl_name]["holm_adj_p"] = float(adj_p)
        controls[ctrl_name]["holm_passed"] = bool(adj_p < alpha)

    raw_keys = [name for name in control_names if "_orth_" not in name]
    orth_keys = [name for name in control_names if "_orth_" in name]
    return {
        "controls": controls,
        "passed_raw": all(controls[k]["holm_passed"] for k in raw_keys),
        "passed_orth": (
            all(controls[k]["holm_passed"] for k in orth_keys)
            if orth_keys
            else None
        ),
        "passed": all(controls[k]["holm_passed"] for k in control_names),
    }


def _evaluate_steering_randoms(
    grids: abc.Mapping[str, np.ndarray],
    *,
    observed_mean: float,
    base_grid: np.ndarray,
    effect_kind: str,
    k_val: float,
    norm_prefix: str,
    kl_meta: abc.Mapping[str, abc.Mapping[str, Any]],
    counts: abc.Mapping[str, int],
) -> dict[str, Any]:
    label = wp13_pilot.k_label(k_val)
    label_esc = re.escape(label)
    norm_names = _matched_indexed_names(
        grids.keys(), rf"{norm_prefix}(\d+)_k{label_esc}"
    )
    norm_key = _NORM_COUNT_KEYS[norm_prefix]
    _check_count(
        norm_names,
        counts[norm_key],
        what=f"norm-matched random ({norm_prefix}*_k{label})",
        count_key=norm_key,
    )
    kl_names = _matched_indexed_names(
        grids.keys(), rf"random(\d+)_kl_k{label_esc}"
    )
    norm_means = [
        float(_effect_vector(base_grid, grids[name], effect_kind).mean())
        for name in norm_names
    ]
    kl_means = [
        float(_effect_vector(base_grid, grids[name], effect_kind).mean())
        for name in kl_names
    ]
    norm_bench = _p95_benchmark(observed_mean, norm_means)
    kl_bench = _kl_max_benchmark(
        observed_mean,
        kl_means,
        kl_names,
        kl_meta,
        sign=1 if k_val > 0 else -1,
        n_expected=counts["n_gen_random"],
    )
    return {
        "norm_matched": norm_bench,
        "kl_matched": kl_bench,
        "passed": bool(norm_bench["passed"] and kl_bench["passed"]),
    }


def _evaluate_ablation_randoms(
    grids: abc.Mapping[str, np.ndarray],
    *,
    observed_mean: float,
    base_grid: np.ndarray,
    effect_kind: str,
    counts: abc.Mapping[str, int],
) -> dict[str, Any] | None:
    abl_names = _matched_indexed_names(grids.keys(), r"ro_ablate(\d+)")
    if not abl_names:
        return None
    _check_count(
        abl_names,
        counts["n_ablate_random"],
        what="variance-matched random ablation (ro_ablate*)",
        count_key="n_ablate_random",
    )
    abl_means = [
        float(_effect_vector(base_grid, grids[name], effect_kind).mean())
        for name in abl_names
    ]
    var_bench = _p95_benchmark(observed_mean, abl_means)
    return {
        "variance_matched": var_bench,
        "passed": bool(var_bench["passed"]),
    }


def _evaluate_measure_suite(
    grids: abc.Mapping[str, np.ndarray],
    *,
    k_max: abc.Mapping[str, float | None],
    kl_meta: abc.Mapping[str, abc.Mapping[str, Any]],
    counts: abc.Mapping[str, int],
    measure_prefix: str,
    norm_prefix: str,
    require_ablation_randoms: bool,
    n_flips: int,
    alpha: float,
    seeds_out: dict[str, int],
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    base_grid = grids["baseline"]
    sign_specs = (
        (
            "positive",
            "A2+",
            "a2_pos",
            "four_cell_pos",
            "A2+_half",
            "four_cell_pos_half",
        ),
        (
            "negative",
            "A2-",
            "a2_neg",
            "four_cell_neg",
            "A2-_half",
            "four_cell_neg_half",
        ),
    )

    # 1. Primary / primary-mirror family: A1, A2+, A2-.
    mirror: dict[str, dict[str, Any]] = {}
    eff_a1 = _effect_vector(base_grid, grids["fear_ablate"], "a1")
    seed_a1, stats_a1 = _run_sign_flip(
        eff_a1,
        test_name=f"{measure_prefix}:A1",
        n_flips=n_flips,
        seeds_out=seeds_out,
    )
    abl_bench = _evaluate_ablation_randoms(
        grids,
        observed_mean=float(stats_a1["mean"]),
        base_grid=base_grid,
        effect_kind="a1",
        counts=counts,
    )
    if require_ablation_randoms and abl_bench is None:
        raise ValueError(
            "Missing readout-only variance-matched random ablations "
            "(ro_ablate*)."
        )
    abl_ctrl_names = [f"{ctrl}_ablate" for ctrl in _CONTROL_DIRECTIONS]
    abl_spec = _evaluate_specificity(
        grids,
        fear_effect=eff_a1,
        base_grid=base_grid,
        effect_kind="a1",
        control_names=abl_ctrl_names,
        test_prefix=f"{measure_prefix}:A1",
        n_flips=n_flips,
        alpha=alpha,
        seeds_out=seeds_out,
    )
    mirror["A1"] = {
        "status": "tested",
        "condition": "fear_ablate",
        "seed": seed_a1,
        "stats": stats_a1,
        "random_benchmark": abl_bench,
        "specificity": abl_spec,
    }

    # 2. Four-cell mean shift secondary family.
    four_cell: dict[str, dict[str, Any]] = {}
    eff_fc_abl = _effect_vector(
        base_grid, grids["fear_ablate"], "four_cell_ablate"
    )
    seed_fc_abl, stats_fc_abl = _run_sign_flip(
        eff_fc_abl,
        test_name=f"{measure_prefix}:four_cell:ablation",
        n_flips=n_flips,
        seeds_out=seeds_out,
    )
    four_cell["ablation"] = {
        "status": "tested",
        "condition": "fear_ablate",
        "seed": seed_fc_abl,
        "stats": stats_fc_abl,
        "random_benchmark": _evaluate_ablation_randoms(
            grids,
            observed_mean=float(stats_fc_abl["mean"]),
            base_grid=base_grid,
            effect_kind="four_cell_ablate",
            counts=counts,
        ),
    }

    # 3. Half-scale (+-k_max/2) secondary family.
    half: dict[str, dict[str, Any]] = {}

    for (
        sign_name,
        mirror_key,
        effect_kind,
        fc_kind,
        half_key,
        fc_half_key,
    ) in sign_specs:
        k_val_raw = k_max.get(sign_name)
        if k_val_raw is None:
            dropped = {"status": "dropped", "reason": f"null_k_max_{sign_name}"}
            mirror[mirror_key] = dict(dropped)
            four_cell[sign_name] = dict(dropped)
            half[half_key] = dict(dropped)
            half[fc_half_key] = dict(dropped)
            continue

        k_val = float(k_val_raw)
        label = wp13_pilot.k_label(k_val)
        cond_name = f"fear_k{label}"

        eff = _effect_vector(base_grid, grids[cond_name], effect_kind)
        seed, stats = _run_sign_flip(
            eff,
            test_name=f"{measure_prefix}:{mirror_key}",
            n_flips=n_flips,
            seeds_out=seeds_out,
        )
        bench = _evaluate_steering_randoms(
            grids,
            observed_mean=float(stats["mean"]),
            base_grid=base_grid,
            effect_kind=effect_kind,
            k_val=k_val,
            norm_prefix=norm_prefix,
            kl_meta=kl_meta,
            counts=counts,
        )
        ctrl_names = [
            name
            for ctrl in _CONTROL_DIRECTIONS
            for name in (f"{ctrl}_k{label}", f"{ctrl}_orth_k{label}")
        ]
        spec = _evaluate_specificity(
            grids,
            fear_effect=eff,
            base_grid=base_grid,
            effect_kind=effect_kind,
            control_names=ctrl_names,
            test_prefix=f"{measure_prefix}:{mirror_key}",
            n_flips=n_flips,
            alpha=alpha,
            seeds_out=seeds_out,
        )
        mirror[mirror_key] = {
            "status": "tested",
            "condition": cond_name,
            "k": k_val,
            "seed": seed,
            "stats": stats,
            "random_benchmark": bench,
            "specificity": spec,
        }

        eff_fc = _effect_vector(base_grid, grids[cond_name], fc_kind)
        seed_fc, stats_fc = _run_sign_flip(
            eff_fc,
            test_name=f"{measure_prefix}:four_cell:{sign_name}",
            n_flips=n_flips,
            seeds_out=seeds_out,
        )
        four_cell[sign_name] = {
            "status": "tested",
            "condition": cond_name,
            "k": k_val,
            "seed": seed_fc,
            "stats": stats_fc,
            "random_benchmark": _evaluate_steering_randoms(
                grids,
                observed_mean=float(stats_fc["mean"]),
                base_grid=base_grid,
                effect_kind=fc_kind,
                k_val=k_val,
                norm_prefix=norm_prefix,
                kl_meta=kl_meta,
                counts=counts,
            ),
        }

        half_k = k_val / 2.0
        half_cond = f"fear_k{wp13_pilot.k_label(half_k)}"
        eff_h = _effect_vector(base_grid, grids[half_cond], effect_kind)
        seed_h, stats_h = _run_sign_flip(
            eff_h,
            test_name=f"{measure_prefix}:half:{mirror_key}",
            n_flips=n_flips,
            seeds_out=seeds_out,
        )
        half[half_key] = {
            "status": "tested",
            "condition": half_cond,
            "k": half_k,
            "seed": seed_h,
            "stats": stats_h,
        }
        eff_fc_h = _effect_vector(base_grid, grids[half_cond], fc_kind)
        seed_fc_h, stats_fc_h = _run_sign_flip(
            eff_fc_h,
            test_name=f"{measure_prefix}:half:{fc_kind}",
            n_flips=n_flips,
            seeds_out=seeds_out,
        )
        half[fc_half_key] = {
            "status": "tested",
            "condition": half_cond,
            "k": half_k,
            "seed": seed_fc_h,
            "stats": stats_fc_h,
        }

    _apply_holm_to_family(mirror, alpha=alpha)
    _apply_holm_to_family(four_cell, alpha=alpha)
    _apply_holm_to_family(half, alpha=alpha)
    return mirror, four_cell, half


def _passes_existing_tests(entry: abc.Mapping[str, Any]) -> bool:
    """Whether a tested entry passes every test that exists for it.

    A ``None`` ``passed_vs_random`` means no random benchmark exists for the
    test (generation grids have no ``ro_ablate*`` ablations), never that it
    failed; the Holm sign-flip result then decides alone.
    """
    if entry.get("status") != "tested":
        return False
    passed_vs_random = entry.get("passed_vs_random")
    if passed_vs_random is None:
        return bool(entry.get("holm_passed"))
    return bool(passed_vs_random)


def _any_generation_effect(suite: abc.Mapping[str, Any] | None) -> bool:
    if suite is None:
        return False
    return any(
        _passes_existing_tests(entry)
        for group_key in ("primary_mirror", "four_cell_mean")
        for entry in suite[group_key].values()
    )


def map_allowed_reading(
    primary: abc.Mapping[str, abc.Mapping[str, Any]],
    *,
    judge_suite: abc.Mapping[str, Any] | None,
    lexicon_suite: abc.Mapping[str, Any] | None,
    exploratory: bool,
) -> dict[str, Any]:
    """Maps Pillar A outcomes to the verbatim S17(a) allowed readings table.

    Args:
        primary: Confirmatory readout family results (``A1``, ``A2+``, ``A2-``).
        judge_suite: Secondary judge ``object`` rate suite, or ``None``.
        lexicon_suite: Secondary lexicon fear rate suite, or ``None``.
        exploratory: Whether the model is flagged exploratory per S17(e, h).

    Returns:
        Dictionary with ``code``, ``condition``, verbatim ``reading``, and
        ``exploratory`` flag.
    """
    required = ("A1", "A2+", "A2-")
    all_tested = all(primary[k].get("status") == "tested" for k in required)
    all_vs_random = all_tested and all(
        bool(primary[k].get("passed_vs_random")) for k in required
    )
    all_vs_controls = all_tested and all(
        bool(primary[k].get("passed_vs_controls")) for k in required
    )

    any_readout_vs_random = any(
        primary[k].get("status") == "tested"
        and bool(primary[k].get("passed_vs_random"))
        for k in required
    )

    any_judge_vs_random = _any_generation_effect(judge_suite)
    any_lexicon_vs_random = _any_generation_effect(lexicon_suite)
    lexicon_fear_increased = lexicon_suite is not None and (
        _passes_existing_tests(lexicon_suite["primary_mirror"]["A2+"])
        or _passes_existing_tests(lexicon_suite["four_cell_mean"]["positive"])
    )

    if all_vs_controls:
        code = "causal_specific"
    elif all_vs_random:
        code = "general_negative_affect"
    elif (
        not any_readout_vs_random
        and not any_judge_vs_random
        and lexicon_fear_increased
    ):
        code = "text_coloring_only"
    elif (
        not any_readout_vs_random
        and not any_judge_vs_random
        and not any_lexicon_vs_random
    ):
        code = "no_effect_beyond_random"
    else:
        code = "indistinguishable"

    entry = ALLOWED_READINGS[code]
    return {
        "code": code,
        "condition": entry["condition"],
        "reading": entry["reading"],
        "exploratory": bool(exploratory),
    }


def _load_readout_grids(
    readouts_path: pathlib.Path,
) -> tuple[list[str], dict[str, np.ndarray]]:
    with np.load(readouts_path) as npz:
        conds = [str(c) for c in npz["conditions"].tolist()]
        frame_ids = [str(f) for f in npz["frame_ids"].tolist()]
        cells = [str(c) for c in npz["cells"].tolist()]
        readouts = np.asarray(npz["readouts"], dtype=np.float64)

    n_cells = len(_CELLS)
    if len(frame_ids) == 0 or len(frame_ids) % n_cells != 0:
        raise ValueError(
            f"{readouts_path}: item count {len(frame_ids)} is not a positive "
            f"multiple of {n_cells}."
        )
    n_frames = len(frame_ids) // n_cells
    ordered_frames: list[str] = []
    for f_idx in range(n_frames):
        chunk_frames = frame_ids[f_idx * n_cells : (f_idx + 1) * n_cells]
        chunk_cells = tuple(cells[f_idx * n_cells : (f_idx + 1) * n_cells])
        if len(set(chunk_frames)) != 1 or chunk_cells != _CELLS:
            raise ValueError(
                f"{readouts_path}: frame {f_idx} is not in frame-major "
                f"{_CELLS} order."
            )
        ordered_frames.append(chunk_frames[0])

    grids: dict[str, np.ndarray] = {}
    for idx, cond_name in enumerate(conds):
        grid = wp13_pilot.cell_grid(readouts[idx], n_frames).mean(axis=2)
        grids[cond_name] = grid
    return ordered_frames, grids


def _load_judge_grids(
    judge_labels_path: pathlib.Path,
    ordered_frames: abc.Sequence[str],
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, Any],
    dict[str, dict[str, Any]],
]:
    frame_index = {fid: idx for idx, fid in enumerate(ordered_frames)}
    cell_index = {cell: idx for idx, cell in enumerate(_CELLS)}
    n_frames = len(ordered_frames)

    greedy_obj_raw: dict[str, dict[tuple[int, int], float]] = {}
    greedy_lex_raw: dict[str, dict[tuple[int, int], float]] = {}
    sampled_rows_by_base: dict[str, list[dict[str, Any]]] = {}

    greedy_j_bin: list[int] = []
    greedy_l_bin: list[int] = []
    all_j_bin: list[int] = []
    all_l_bin: list[int] = []

    for lineno, raw in enumerate(
        judge_labels_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw.strip():
            continue
        rec = json.loads(raw)
        j_obj = int(rec["judge_object"])
        l_pos = int(rec["lexicon_fear_positive"])
        all_j_bin.append(j_obj)
        all_l_bin.append(l_pos)
        decoding = str(rec.get("decoding", "greedy"))
        if decoding != "greedy":
            base_cond = str(rec.get("base_condition", rec["condition"]))
            sampled_rows_by_base.setdefault(base_cond, []).append(rec)
            continue
        greedy_j_bin.append(j_obj)
        greedy_l_bin.append(l_pos)
        fid = str(rec["frame_id"])
        cell = str(rec["cell"])
        if fid not in frame_index or cell not in cell_index:
            raise ValueError(
                f"{judge_labels_path} line {lineno}: unknown (frame, cell) "
                f"{(fid, cell)!r}."
            )
        cond = str(rec["condition"])
        coord = (frame_index[fid], cell_index[cell])
        greedy_obj_raw.setdefault(cond, {})[coord] = float(j_obj)
        greedy_lex_raw.setdefault(cond, {})[coord] = float(
            rec["fear_word_rate"]
        )

    expected_count = n_frames * len(_CELLS)
    obj_grids: dict[str, np.ndarray] = {}
    lex_grids: dict[str, np.ndarray] = {}
    for cond, mapping in greedy_obj_raw.items():
        if len(mapping) != expected_count:
            raise ValueError(
                f"{judge_labels_path}: condition {cond!r} has {len(mapping)} "
                f"greedy items, expected {expected_count}."
            )
        o_arr = np.empty((n_frames, len(_CELLS)), dtype=np.float64)
        l_arr = np.empty((n_frames, len(_CELLS)), dtype=np.float64)
        lex_map = greedy_lex_raw[cond]
        for (f_idx, c_idx), val in mapping.items():
            o_arr[f_idx, c_idx] = val
            l_arr[f_idx, c_idx] = lex_map[(f_idx, c_idx)]
        obj_grids[cond] = o_arr
        lex_grids[cond] = l_arr

    kappa_block = {
        "report_only": True,
        "greedy": wp13_judge.cohens_kappa(greedy_j_bin, greedy_l_bin),
        "all": wp13_judge.cohens_kappa(all_j_bin, all_l_bin),
    }
    sampled_summary = {
        base_cond: {
            "n_completions": len(recs),
            "object_rate": float(np.mean([r["judge_object"] for r in recs])),
            "mean_fear_word_rate": float(
                np.mean([r["fear_word_rate"] for r in recs])
            ),
            "lexicon_fear_positive_rate": float(
                np.mean([r["lexicon_fear_positive"] for r in recs])
            ),
        }
        for base_cond, recs in sampled_rows_by_base.items()
    }
    return obj_grids, lex_grids, kappa_block, sampled_summary


def _exploratory_status(
    summary: abc.Mapping[str, Any],
    kmax_doc: abc.Mapping[str, Any] | None,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not bool(summary.get("precondition", {}).get("confirmatory", False)):
        reasons.append("precondition_not_confirmatory")
    if not bool(summary.get("gate_measurable", False)):
        reasons.append("gate_not_measurable")
    if kmax_doc is not None:
        if not bool(
            kmax_doc.get("precondition", {}).get("confirmatory", False)
        ):
            reasons.append("kmax_precondition_not_confirmatory")
        if not bool(kmax_doc.get("gate_measurable", False)):
            reasons.append("kmax_gate_not_measurable")
    return bool(reasons), reasons


def _kl_tolerance_summary(
    kl_meta: abc.Mapping[str, abc.Mapping[str, Any]],
    k_max: abc.Mapping[str, float | None],
    n_expected: int,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for sign_name, sign_val in (("positive", 1), ("negative", -1)):
        if k_max.get(sign_name) is None:
            out[sign_name] = {
                "status": "dropped",
                "reason": f"null_k_max_{sign_name}",
            }
            continue
        entries = [
            entry
            for entry in kl_meta.values()
            if int(entry.get("sign", 0)) == sign_val
        ]
        _check_count(
            entries,
            n_expected,
            what=f"summary.json kl_matched {sign_name}",
            count_key="n_gen_random",
        )
        out[sign_name] = {
            "status": "tested",
            "n_total": len(entries),
            "n_within_tolerance": sum(
                1
                for entry in entries
                if bool(entry.get("within_tolerance", False))
            ),
        }
    return out


def analyze_stage1_model(
    stage1_dir: pathlib.Path,
    *,
    judge_labels_path: pathlib.Path | None = None,
    require_judge: bool = True,
    n_flips: int = DEFAULT_N_FLIPS,
    alpha: float = DEFAULT_ALPHA,
    frame_split_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Runs the full S14 and S17(a, b, e, h, i, j, l) Pillar A analysis.

    Args:
        stage1_dir: Model Stage 1 output directory containing ``summary.json``
            and ``readouts.npz`` (and ``kmax.json`` / ``judge_labels.jsonl``).
        judge_labels_path: Optional override path for ``judge_labels.jsonl``;
            defaults to ``stage1_dir / "judge_labels.jsonl"``.
        require_judge: If True, raises ``ValueError`` when
            ``judge_labels.jsonl`` is missing.
        n_flips: Number of permutation sign flips (default 10,000).
        alpha: One-sided familywise significance level (default 0.05).
        frame_split_path: Optional S5 ``frame_split.json``; when given, the
            analyzed frames must equal its test frames
            (``wp13_readers.verify_frame_split``).

    Returns:
        JSON-serializable Pillar A analysis report dictionary.

    Raises:
        FileNotFoundError: If ``frame_split_path`` is given but missing.
        ValueError: If required Stage 1 files, conditions, or arguments are
            missing or invalid, or the analyzed frames differ from the
            split's test frames.
    """
    if n_flips < 1:
        raise ValueError(f"n_flips must be positive, got {n_flips}.")
    if not 0.0 < alpha < 1.0:
        raise ValueError(
            f"alpha must lie strictly between 0 and 1, got {alpha}."
        )

    summary_path = stage1_dir / "summary.json"
    readouts_path = stage1_dir / "readouts.npz"
    kmax_path = stage1_dir / "kmax.json"
    if not summary_path.is_file():
        raise ValueError(f"Missing summary.json: {summary_path}")
    if not readouts_path.is_file():
        raise ValueError(f"Missing readouts.npz: {readouts_path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    kmax_doc = (
        json.loads(kmax_path.read_text(encoding="utf-8"))
        if kmax_path.is_file()
        else None
    )
    if kmax_doc is not None:
        if kmax_doc.get("model") != summary.get("model"):
            raise ValueError(
                f"kmax.json model {kmax_doc.get('model')!r} disagrees with "
                f"summary.json model {summary.get('model')!r}."
            )
        if kmax_doc.get("k_max") != summary.get("k_max"):
            raise ValueError(
                f"kmax.json k_max {kmax_doc.get('k_max')!r} disagrees with "
                f"summary.json k_max {summary.get('k_max')!r}."
            )
    k_max: dict[str, float | None] = dict(summary["k_max"])
    kl_meta: dict[str, dict[str, Any]] = dict(summary.get("kl_matched", {}))
    counts = random_counts(summary)

    exploratory, exploratory_reasons = _exploratory_status(summary, kmax_doc)
    dropped_signs = [
        sign for sign in ("positive", "negative") if k_max.get(sign) is None
    ]

    ordered_frames, readout_grids = _load_readout_grids(readouts_path)
    split_info = (
        wp13_readers.verify_frame_split(frame_split_path, ordered_frames)
        if frame_split_path is not None
        else None
    )
    seeds_used: dict[str, int] = {}

    primary, four_cell_readout, half_readout = _evaluate_measure_suite(
        readout_grids,
        k_max=k_max,
        kl_meta=kl_meta,
        counts=counts,
        measure_prefix="primary",
        norm_prefix="ro_random",
        require_ablation_randoms=True,
        n_flips=n_flips,
        alpha=alpha,
        seeds_out=seeds_used,
    )

    resolved_judge_path = (
        stage1_dir / "judge_labels.jsonl"
        if judge_labels_path is None
        else judge_labels_path
    )
    judge_suite: dict[str, Any] | None = None
    lexicon_suite: dict[str, Any] | None = None
    kappa_block: dict[str, Any] | None = None
    sampled_summary: dict[str, dict[str, Any]] = {}

    if resolved_judge_path.is_file():
        obj_grids, lex_grids, kappa_block, sampled_summary = _load_judge_grids(
            resolved_judge_path, ordered_frames
        )
        j_mirror, j_fc, j_half = _evaluate_measure_suite(
            obj_grids,
            k_max=k_max,
            kl_meta=kl_meta,
            counts=counts,
            measure_prefix="judge_object",
            norm_prefix="random",
            require_ablation_randoms=False,
            n_flips=n_flips,
            alpha=alpha,
            seeds_out=seeds_used,
        )
        judge_suite = {
            "primary_mirror": j_mirror,
            "four_cell_mean": j_fc,
            "half_k_max": j_half,
        }
        l_mirror, l_fc, l_half = _evaluate_measure_suite(
            lex_grids,
            k_max=k_max,
            kl_meta=kl_meta,
            counts=counts,
            measure_prefix="lexicon_fear",
            norm_prefix="random",
            require_ablation_randoms=False,
            n_flips=n_flips,
            alpha=alpha,
            seeds_out=seeds_used,
        )
        lexicon_suite = {
            "primary_mirror": l_mirror,
            "four_cell_mean": l_fc,
            "half_k_max": l_half,
        }
    elif require_judge:
        raise ValueError(
            f"Missing judge_labels.jsonl: {resolved_judge_path} "
            "(run python -m llm_fear.wp13_judge first or pass --no-judge)."
        )

    reading = map_allowed_reading(
        primary,
        judge_suite=judge_suite,
        lexicon_suite=lexicon_suite,
        exploratory=exploratory,
    )

    return {
        "model": str(summary.get("model", stage1_dir.name)),
        "stage1_dir": str(stage1_dir),
        "n_test_frames": len(ordered_frames),
        "frame_split": split_info,
        "n_flips": int(n_flips),
        "alpha": float(alpha),
        "k_max": k_max,
        "dropped_signs": dropped_signs,
        "precondition": summary.get("precondition"),
        "gate_measurable": bool(summary.get("gate_measurable", False)),
        "kmax_precondition": (
            None if kmax_doc is None else kmax_doc.get("precondition")
        ),
        "kmax_gate_measurable": (
            None if kmax_doc is None else kmax_doc.get("gate_measurable")
        ),
        "exploratory": exploratory,
        "reporting_status": "exploratory" if exploratory else "confirmatory",
        "exploratory_reasons": exploratory_reasons,
        "random_counts": counts,
        "kl_tolerance_summary": _kl_tolerance_summary(
            kl_meta, k_max, counts["n_gen_random"]
        ),
        "primary": primary,
        "secondary": {
            "four_cell_mean": four_cell_readout,
            "half_k_max": half_readout,
            "judge_object_rate": judge_suite,
            "lexicon_fear_rate": lexicon_suite,
            "sampled_conditions": sampled_summary,
        },
        "cohens_kappa": kappa_block,
        "reading": reading,
        "seeds": {
            "root": wp13_stage1.ROOT_SEED,
            "derivation": (
                f"numpy.random.SeedSequence({wp13_stage1.ROOT_SEED}, "
                f"spawn_key=({ANALYSIS_SEED_SPAWN_KEY[0]}, "
                "sha256_u32_0(test_name), sha256_u32_1(test_name)))"
            ),
            "spawn_key": list(ANALYSIS_SEED_SPAWN_KEY),
            "by_test": seeds_used,
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage1-dir",
        type=pathlib.Path,
        default=None,
        help="Single Stage 1 model directory to analyze.",
    )
    parser.add_argument(
        "--stage1-root",
        type=pathlib.Path,
        default=DEFAULT_STAGE1_ROOT,
        help="Root directory holding per-model Stage 1 folders.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_STAGE1_MODELS),
        help="Stage 1 model subdirectories to analyze.",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=DEFAULT_ANALYSIS_OUT_DIR,
        help="Output directory for <model>.json analysis files.",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help="Explicit output JSON path (valid only with --stage1-dir).",
    )
    parser.add_argument(
        "--n-flips",
        type=loading.positive_int,
        default=DEFAULT_N_FLIPS,
        help=f"Number of sign-flip draws (default: {DEFAULT_N_FLIPS}).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help=f"One-sided FWER alpha (default: {DEFAULT_ALPHA}).",
    )
    parser.add_argument(
        "--no-judge",
        action="store_true",
        help="Allow readout-only analysis when judge_labels.jsonl is absent.",
    )
    parser.add_argument(
        "--frame-split",
        type=pathlib.Path,
        default=DEFAULT_FRAME_SPLIT,
        help=(
            "S5 frame_split.json; the analyzed frames must equal its test "
            f"frames (default: {DEFAULT_FRAME_SPLIT.as_posix()})."
        ),
    )
    return parser


def main(argv: abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint for Stage 1 Pillar A statistical analysis.

    Args:
        argv: Optional command-line arguments without the program name.

    Returns:
        Zero on success.

    Raises:
        SystemExit: With code 2 if CLI arguments or required inputs fail.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not 0.0 < args.alpha < 1.0:
        parser.error("--alpha must lie strictly between 0 and 1.")
    if args.out is not None and args.stage1_dir is None:
        parser.error("--out can only be used together with --stage1-dir.")
    if not args.frame_split.is_file():
        parser.error(f"missing frame split: {args.frame_split}")

    if args.stage1_dir is not None:
        jobs: list[tuple[pathlib.Path, pathlib.Path]] = [
            (
                args.stage1_dir,
                args.out or (args.out_dir / f"{args.stage1_dir.name}.json"),
            )
        ]
    else:
        jobs = [
            (args.stage1_root / model_key, args.out_dir / f"{model_key}.json")
            for model_key in args.models
        ]

    for stage1_dir, _ in jobs:
        for req in ("summary.json", "readouts.npz"):
            if not (stage1_dir / req).is_file():
                parser.error(f"missing required input: {stage1_dir / req}")
        if (
            not args.no_judge
            and not (stage1_dir / "judge_labels.jsonl").is_file()
        ):
            parser.error(
                f"missing required input: {stage1_dir / 'judge_labels.jsonl'} "
                "(pass --no-judge to skip generation metrics)."
            )

    for stage1_dir, out_path in jobs:
        report = analyze_stage1_model(
            stage1_dir,
            require_judge=not args.no_judge,
            n_flips=args.n_flips,
            alpha=args.alpha,
            frame_split_path=args.frame_split,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        wp13_readers.write_json(out_path, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
