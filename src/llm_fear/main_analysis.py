"""WP2 to WP12 statistical analysis, text baselines, and table generation."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import pathlib
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import optimize, stats
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from llm_fear import e1_data, main_pass, models, readers, stimuli

PRIMARY_CANDIDATES: tuple[str, ...] = (
    "qwen3-4b",
    "qwen3-8b",
    "gemma-3-4b-it",
)
REPLICATION_CANDIDATES: tuple[str, ...] = (
    "qwen3-1.7b",
    "gemma-3-1b-it",
)
ALL_CANDIDATES: tuple[str, ...] = PRIMARY_CANDIDATES + REPLICATION_CANDIDATES
MODEL_PARAMS_B: Mapping[str, float] = {
    "gpt2": 0.124,
    "gpt2-medium": 0.355,
    "gpt2-large": 0.774,
    "gpt2-xl": 1.558,
    "qwen3-0.6b": 0.6,
    "qwen3-0.6b-base": 0.6,
    "qwen3-1.7b": 1.7,
    "qwen3-1.7b-base": 1.7,
    "qwen3-4b": 4.0,
    "qwen3-4b-base": 4.0,
    "qwen3-8b": 8.0,
    "qwen3-8b-base": 8.0,
    "gemma-3-1b-pt": 1.0,
    "gemma-3-1b-it": 1.0,
    "gemma-3-4b-it": 4.3,
}
READER_MIN_VAL_AUC = 0.80
READER_MIN_AIPSY_AUC = 0.70
GATE_ALPHA = 0.05
GO_EMOTIONS_MODEL = "SamLowe/roberta-base-go_emotions"
_EPS = 1e-12


@dataclasses.dataclass(frozen=True)
class SignFlipStats:
    """Summary statistics from a sign-flip permutation and bootstrap check.

    Attributes:
        n: Number of frames/units.
        mean: Sample mean across frames.
        sd: Sample standard deviation (ddof=1).
        dz: Paired Cohen's dz (``mean / sd``).
        p_value: Permutation p-value.
        lcb_95: One-sided 95% bootstrap lower confidence bound.
        ci95_lo: Two-sided 95% bootstrap CI lower bound.
        ci95_hi: Two-sided 95% bootstrap CI upper bound.
    """

    n: int
    mean: float
    sd: float
    dz: float
    p_value: float
    lcb_95: float
    ci95_lo: float
    ci95_hi: float

    def to_dict(self) -> dict[str, float | int]:
        """Serializes statistics to a JSON-safe dictionary."""
        return dataclasses.asdict(self)


def bootstrap_lcb(
    values: ArrayLike,
    *,
    alpha: float = 0.05,
    n_boot: int = 10_000,
    seed: int = 0,
) -> float:
    """Computes a one-sided ``(1 - alpha)`` bootstrap lower confidence bound.

    Args:
        values: 1D finite per-frame values.
        alpha: One-sided tail probability in ``(0, 1)``.
        n_boot: Number of bootstrap resamples.
        seed: RNG seed.

    Returns:
        Lower confidence bound at level ``1 - alpha``.
    """
    arr = np.asarray(values, dtype=np.float64)
    q = float(np.clip(alpha, 1e-6, 0.5))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    return float(np.quantile(arr[idx].mean(axis=1), q))


def sign_flip_test(
    values: ArrayLike,
    *,
    alternative: str = "greater",
    n_flips: int = 10_000,
    seed: int = 0,
) -> SignFlipStats:
    """Computes sign-flip permutation p-value, dz, and bootstrap bounds.

    Args:
        values: 1D finite per-frame values.
        alternative: ``"greater"``, ``"less"``, or ``"two-sided"``.
        n_flips: Number of random sign flips (and bootstrap resamples).
        seed: RNG seed.

    Returns:
        ``SignFlipStats`` with exact ``(1 + count) / (1 + n_flips)`` p-value.

    Raises:
        ValueError: If ``values`` is empty, non-1D, or non-finite, or if
            ``alternative`` is unsupported.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("values must be a non-empty finite 1D array.")
    n = int(arr.size)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    dz = mean / sd if sd > _EPS else 0.0

    rng = np.random.default_rng(seed)
    signs = np.where(rng.integers(0, 2, size=(n_flips, n)) == 1, 1.0, -1.0)
    flipped = (signs @ arr) / n
    if alternative == "greater":
        count = int(np.sum(flipped >= mean - 1e-15))
    elif alternative == "less":
        count = int(np.sum(flipped <= mean + 1e-15))
    elif alternative == "two-sided":
        count = int(np.sum(np.abs(flipped) >= abs(mean) - 1e-15))
    else:
        raise ValueError(f"Unsupported alternative: {alternative!r}")
    p_val = float((1 + count) / (1 + n_flips))

    boot_idx = rng.integers(0, n, size=(n_flips, n))
    boot_means = arr[boot_idx].mean(axis=1)
    lcb_95 = float(np.quantile(boot_means, 0.05))
    ci95_lo = float(np.quantile(boot_means, 0.025))
    ci95_hi = float(np.quantile(boot_means, 0.975))

    return SignFlipStats(
        n=n,
        mean=mean,
        sd=sd,
        dz=dz,
        p_value=p_val,
        lcb_95=lcb_95,
        ci95_lo=ci95_lo,
        ci95_hi=ci95_hi,
    )


def relative_equivalence_test(
    interaction: ArrayLike,
    reference: ArrayLike,
    *,
    c_values: Sequence[float] = (0.3, 0.5),
    alpha: float = 0.05,
    n_flips: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Tests relative equivalence ``|I| < c * S`` per Plan section 4.9.

    Args:
        interaction: Per-frame contrast ``I`` (or ``In``, ``J``).
        reference: Per-frame reference contrast ``S``.
        c_values: Equivalence margins (default ``(0.3, 0.5)``).
        alpha: One-sided TOST significance level.
        n_flips: Sign-flip draws per bound.
        seed: RNG seed.

    Returns:
        Dictionary containing per-margin ``p_upper``, ``p_lower``,
        ``equiv_<c>`` flags, and the Plan 4.9 verdict string.

    Raises:
        ValueError: If ``interaction`` and ``reference`` shapes do not match.
    """
    i_arr = np.asarray(interaction, dtype=np.float64)
    s_arr = np.asarray(reference, dtype=np.float64)
    if i_arr.ndim != 1 or i_arr.shape != s_arr.shape or i_arr.size == 0:
        raise ValueError(
            "interaction and reference must be matching 1D arrays."
        )
    out: dict[str, Any] = {}
    for c in c_values:
        u_vals = i_arr - c * s_arr
        l_vals = i_arr + c * s_arr
        p_u = sign_flip_test(
            -u_vals, alternative="greater", n_flips=n_flips, seed=seed
        ).p_value
        p_l = sign_flip_test(
            l_vals, alternative="greater", n_flips=n_flips, seed=seed + 1
        ).p_value
        equiv = bool(p_u < alpha and p_l < alpha)
        out[f"p_upper_{c}"] = p_u
        out[f"p_lower_{c}"] = p_l
        out[f"equiv_{c}"] = equiv

    if out.get("equiv_0.3", False):
        verdict = "negligible (c=0.3)"
    elif out.get("equiv_0.5", False):
        verdict = "smaller than half (c=0.5)"
    else:
        verdict = "the data do not distinguish"
    out["verdict"] = verdict
    return out


def graphical_confirmatory_procedure(
    *,
    pooled_h1_p: float,
    pooled_h2_p: float,
    model_h1_ps: Mapping[str, float],
    model_h2_ps: Mapping[str, float],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Runs the Plan 4.9 graphical FWER procedure via Bretz Algorithm 2.

    Computes exact, order-independent, monotone adjusted p-values by
    iteratively eliminating all active hypotheses achieving the minimum
    ``p_i / w_i`` and propagating their weights along the graph.

    Args:
        pooled_h1_p: One-sided p-value for pooled H1.
        pooled_h2_p: One-sided p-value for pooled H2.
        model_h1_ps: Per-model one-sided H1 p-values for the ``M`` gated models.
        model_h2_ps: Per-model one-sided H2 p-values for the ``M`` gated models.
        alpha: Familywise error rate (default 0.05).

    Returns:
        Dictionary recording exact decision weights, thresholds, monotone
        adjusted p-values, and rejection flags for pooled and per-model tests.
    """
    model_keys = list(model_h1_ps.keys())
    m_count = len(model_keys)

    nodes: list[str] = ["pooled_H1", "pooled_H2"]
    raw_p: dict[str, float] = {
        "pooled_H1": float(pooled_h1_p),
        "pooled_H2": float(pooled_h2_p),
    }
    for k in model_keys:
        nodes.extend([f"{k}:H1", f"{k}:H2"])
        raw_p[f"{k}:H1"] = float(model_h1_ps[k])
        raw_p[f"{k}:H2"] = float(model_h2_ps[k])

    weights: dict[str, float] = {n: 0.0 for n in nodes}
    weights["pooled_H1"] = 1.0
    decision_w: dict[str, float] = {n: 0.0 for n in nodes}
    adj_p: dict[str, float] = {n: 1.0 for n in nodes}
    remaining = set(nodes)
    running_max = 0.0

    while remaining:
        active = [n for n in remaining if weights[n] > 1e-15]
        if not active:
            break
        ratios = {n: raw_p[n] / weights[n] for n in active}
        min_ratio = min(ratios.values())
        # Process exact ties simultaneously to guarantee permutation symmetry.
        chosen = [n for n in active if ratios[n] <= min_ratio + 1e-15]
        running_max = max(running_max, min(1.0, min_ratio))

        for n in chosen:
            decision_w[n] = weights[n]
            adj_p[n] = running_max
            remaining.remove(n)

        # Propagate released weights in topological order.
        for n in chosen:
            released = weights[n]
            weights[n] = 0.0
            if n == "pooled_H1":
                if "pooled_H2" in remaining:
                    weights["pooled_H2"] += released
            elif n == "pooled_H2":
                open_models = [
                    k
                    for k in model_keys
                    if f"{k}:H1" in remaining or f"{k}:H2" in remaining
                ]
                if open_models:
                    share = released / len(open_models)
                    for k in open_models:
                        target = (
                            f"{k}:H1" if f"{k}:H1" in remaining else f"{k}:H2"
                        )
                        weights[target] += share
            elif n.endswith(":H1"):
                mk = n[:-3]
                if f"{mk}:H2" in remaining:
                    weights[f"{mk}:H2"] += released
            elif n.endswith(":H2"):
                mk = n[:-3]
                open_others = [
                    o
                    for o in model_keys
                    if o != mk
                    and (f"{o}:H1" in remaining or f"{o}:H2" in remaining)
                ]
                if open_others:
                    share = released / len(open_others)
                    for o in open_others:
                        target = (
                            f"{o}:H1" if f"{o}:H1" in remaining else f"{o}:H2"
                        )
                        weights[target] += share

    def _entry(node: str) -> dict[str, float | bool]:
        w = decision_w[node]
        ap = adj_p[node]
        return {
            "p": raw_p[node],
            "weight": float(w),
            "threshold": float(w * alpha),
            "adj_p": float(ap),
            "rejected": bool(ap <= alpha + 1e-15),
        }

    model_out = {
        k: {"H1": _entry(f"{k}:H1"), "H2": _entry(f"{k}:H2")}
        for k in model_keys
    }
    return {
        "alpha": alpha,
        "M": m_count,
        "pooled_H1": _entry("pooled_H1"),
        "pooled_H2": _entry("pooled_H2"),
        "models": model_out,
    }


def holm_stepdown(p_values: Mapping[str, float]) -> dict[str, float]:
    """Computes Holm-Bonferroni step-down adjusted p-values.

    Args:
        p_values: Mapping from hypothesis name to raw p-value.

    Returns:
        Mapping from hypothesis name to adjusted p-value in ``[0, 1]``.
    """
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p_val) in enumerate(items):
        adj = min(1.0, (m - rank) * float(p_val))
        running_max = max(running_max, adj)
        adjusted[name] = running_max
    return adjusted


def max_statistic_sign_flip_map(
    values_3d: ArrayLike,
    *,
    n_flips: int = 2000,
    seed: int = 0,
) -> NDArray[np.float64]:
    """Computes FWER-corrected one-sided sign-flip p-values across a 2D map.

    Uses the paired t-statistic ``mean / se`` per cell and the same sign-flip
    vector across all cells to preserve spatial correlation.

    Args:
        values_3d: Array of shape ``(n_frames, n_rows, n_cols)``.
        n_flips: Number of permutation sign flips.
        seed: RNG seed.

    Returns:
        Array of shape ``(n_rows, n_cols)`` with FWER-corrected p-values.
    """
    arr = np.asarray(values_3d, dtype=np.float64)
    n_frames, n_rows, n_cols = arr.shape
    flat = arr.reshape(n_frames, -1)
    means = flat.mean(axis=0)
    sds = flat.std(axis=0, ddof=1)
    se = np.where(sds > _EPS, sds / math.sqrt(n_frames), 1.0)
    obs_t = np.where(
        sds > _EPS,
        means / se,
        np.where(means > _EPS, 1e6, np.where(means < -_EPS, -1e6, 0.0)),
    )

    sum_sq = np.sum(flat**2, axis=0, keepdims=True)
    rng = np.random.default_rng(seed)
    max_null = np.empty(n_flips, dtype=np.float64)
    chunk = 250
    for start in range(0, n_flips, chunk):
        sz = min(chunk, n_flips - start)
        signs = np.where(
            rng.integers(0, 2, size=(sz, n_frames)) == 1, 1.0, -1.0
        )
        f_means = (signs @ flat) / n_frames
        var_f = np.maximum(
            (sum_sq - n_frames * (f_means**2)) / max(1, n_frames - 1), 0.0
        )
        sd_f = np.sqrt(var_f)
        se_f = np.where(sd_f > _EPS, sd_f / math.sqrt(n_frames), 1.0)
        t_f = np.where(sd_f > _EPS, f_means / se_f, 0.0)
        max_null[start : start + sz] = t_f.max(axis=1)

    counts = np.sum(max_null[:, None] >= obs_t[None, :] - 1e-15, axis=0)
    p_fwer = (1.0 + counts) / (1.0 + n_flips)
    return p_fwer.reshape(n_rows, n_cols)


def ratio_interval_paired(
    numerator: ArrayLike,
    denominator: ArrayLike,
    *,
    alpha: float = 0.05,
    n_flips: int = 2000,
    seed: int = 0,
    grid: NDArray[np.float64] | None = None,
) -> dict[str, Any]:
    """Computes the Plan 4.9 paired H4 ratio interval via ``S - c * S+``.

    Checks whether the denominator is bounded away from zero; if not, flags
    ``bounded = False`` instead of returning a truncated or zero-width CI.

    Args:
        numerator: Per-frame inferred effect ``S``.
        denominator: Per-frame stated effect ``S+`` on the same frames.
        alpha: Two-sided significance level (default 0.05).
        n_flips: Number of sign-flip draws.
        seed: RNG seed.
        grid: Optional candidate ratio grid.

    Returns:
        Dict with ``point``, ``ci_lo``, ``ci_hi``, ``bounded``, ``num_mean``,
        and ``denom_mean``.
    """
    num = np.asarray(numerator, dtype=np.float64)
    den = np.asarray(denominator, dtype=np.float64)
    num_m = float(num.mean())
    den_m = float(den.mean())
    point = num_m / den_m if abs(den_m) > _EPS else 0.0

    den_p = sign_flip_test(
        den, alternative="two-sided", n_flips=n_flips, seed=seed
    ).p_value
    if den_p >= alpha:
        return {
            "point": float(point),
            "ci_lo": None,
            "ci_hi": None,
            "bounded": False,
            "num_mean": num_m,
            "denom_mean": den_m,
        }

    if grid is None:
        resid_sd = float(np.std(num - point * den, ddof=1))
        se_ratio = resid_sd / (math.sqrt(num.size) * max(abs(den_m), _EPS))
        span = max(0.05, 8.0 * se_ratio)
        lo_g = min(-1.5, point - max(4.0, span))
        hi_g = max(3.0, point + max(4.0, span))
        c_grid = np.unique(
            np.concatenate(
                [
                    np.linspace(lo_g, hi_g, 401),
                    np.linspace(point - span, point + span, 401),
                    np.array([point], dtype=np.float64),
                ]
            )
        )
    else:
        c_grid = grid

    rng = np.random.default_rng(seed)
    signs = np.where(
        rng.integers(0, 2, size=(n_flips, num.size)) == 1, 1.0, -1.0
    )
    f_num = (signs @ num) / num.size
    f_den = (signs @ den) / den.size

    accepted: list[float] = []
    for c in c_grid:
        obs = abs(num_m - c * den_m)
        null_abs = np.abs(f_num - c * f_den)
        p_val = (1 + int(np.sum(null_abs >= obs - 1e-15))) / (1 + n_flips)
        if p_val >= alpha:
            accepted.append(float(c))

    if not accepted:
        return {
            "point": float(point),
            "ci_lo": None,
            "ci_hi": None,
            "bounded": False,
            "num_mean": num_m,
            "denom_mean": den_m,
        }
    lo, hi = min(accepted), max(accepted)
    clipped = (lo <= float(c_grid[0]) + 1e-9) or (
        hi >= float(c_grid[-1]) - 1e-9
    )
    return {
        "point": float(point),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "bounded": not clipped,
        "num_mean": num_m,
        "denom_mean": den_m,
    }


def ratio_interval_unequal_var(
    numerator: ArrayLike,
    denominator: ArrayLike,
    *,
    alpha: float = 0.05,
    grid: NDArray[np.float64] | None = None,
) -> dict[str, Any]:
    """Computes the Plan 4.9 disjoint-frame H4 ratio interval (Welch test).

    Args:
        numerator: Per-frame inferred effect ``S`` (e.g., 152 core frames).
        denominator: Per-frame direct effect ``G1`` (48 disjoint frames).
        alpha: Two-sided significance level (default 0.05).
        grid: Optional candidate ratio grid.

    Returns:
        Dict with ``point``, ``ci_lo``, ``ci_hi``, ``bounded``, ``num_mean``,
        and ``denom_mean``.
    """
    num = np.asarray(numerator, dtype=np.float64)
    den = np.asarray(denominator, dtype=np.float64)
    num_m = float(num.mean())
    den_m = float(den.mean())
    point = num_m / den_m if abs(den_m) > _EPS else 0.0
    v_num = float(num.var(ddof=1)) / num.size
    v_den = float(den.var(ddof=1)) / den.size

    den_se = math.sqrt(v_den) if v_den > 0 else 0.0
    den_p = (
        float(2.0 * stats.t.sf(abs(den_m) / den_se, df=max(1, den.size - 1)))
        if den_se > _EPS
        else (0.0 if abs(den_m) > _EPS else 1.0)
    )
    if den_p >= alpha:
        return {
            "point": float(point),
            "ci_lo": None,
            "ci_hi": None,
            "bounded": False,
            "num_mean": num_m,
            "denom_mean": den_m,
        }

    if grid is None:
        se_ratio = math.sqrt(v_num + (point**2) * v_den) / max(abs(den_m), _EPS)
        span = max(0.05, 8.0 * se_ratio)
        lo_g = min(-1.5, point - max(4.0, span))
        hi_g = max(3.0, point + max(4.0, span))
        c_grid = np.unique(
            np.concatenate(
                [
                    np.linspace(lo_g, hi_g, 401),
                    np.linspace(point - span, point + span, 401),
                    np.array([point], dtype=np.float64),
                ]
            )
        )
    else:
        c_grid = grid

    accepted: list[float] = []
    for c in c_grid:
        se = math.sqrt(v_num + (c**2) * v_den)
        if se <= _EPS:
            continue
        t_val = abs(num_m - c * den_m) / se
        denom_df = (v_num**2) / max(1, num.size - 1) + (
            ((c**2) * v_den) ** 2
        ) / max(1, den.size - 1)
        df = ((v_num + (c**2) * v_den) ** 2) / denom_df if denom_df > 0 else 1.0
        p_val = float(2.0 * stats.t.sf(t_val, df=max(1.0, df)))
        if p_val >= alpha:
            accepted.append(float(c))

    if not accepted:
        return {
            "point": float(point),
            "ci_lo": None,
            "ci_hi": None,
            "bounded": False,
            "num_mean": num_m,
            "denom_mean": den_m,
        }
    lo, hi = min(accepted), max(accepted)
    clipped = (lo <= float(c_grid[0]) + 1e-9) or (
        hi >= float(c_grid[-1]) - 1e-9
    )
    return {
        "point": float(point),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "bounded": not clipped,
        "num_mean": num_m,
        "denom_mean": den_m,
    }


def mixed_model_sensitivity(
    core_4cell_by_model: Mapping[str, ArrayLike],
) -> dict[str, Any]:
    """Fits Plan 4.9 ST11 heteroscedastic REML mixed model on 2x2 core cells.

    Model: ``z ~ verb * owner * model + (1 + verb * owner || frame)`` with
    diagonal random-effects covariance by frame (exact for the balanced
    saturated fixed-effect GLS contrast ``beta[3] = I``) and model-specific
    residual variance ``sigma_m^2``, optimized with bounded ``L-BFGS-B``.

    Args:
        core_4cell_by_model: Mapping from model key to array of shape
            ``(n_frames, 4)`` in cell order ``(S-D, S-P, O-D, O-P)``.

    Returns:
        Dict with ``interaction_est``, ``interaction_se``, ``t_stat``,
        ``p_one_sided``, ``random_effect_sds``, and ``model_residual_sds``.
    """
    m_keys = list(core_4cell_by_model.keys())
    k_models = len(m_keys)
    blocks = [
        np.asarray(core_4cell_by_model[k], dtype=np.float64) for k in m_keys
    ]
    n_frames = blocks[0].shape[0]
    y_mat = np.concatenate(blocks, axis=1)
    n_per_frame = 4 * k_models

    # Contrast coding: v, o in {+0.5, -0.5}; interaction term (v*o) has
    # contrast (+0.25, -0.25, -0.25, +0.25) so beta_3 == exact I = S - O.
    c_base = np.array(
        [
            [1.0, 0.5, 0.5, 0.25],
            [1.0, -0.5, 0.5, -0.25],
            [1.0, 0.5, -0.5, -0.25],
            [1.0, -0.5, -0.5, 0.25],
        ],
        dtype=np.float64,
    )
    z_f = np.vstack([c_base for _ in range(k_models)])

    if k_models == 1:
        x_f = c_base
    else:
        m_contrasts = np.zeros((k_models, k_models), dtype=np.float64)
        m_contrasts[:, 0] = 1.0
        for j in range(1, k_models):
            m_contrasts[j - 1, j] = 1.0
            m_contrasts[k_models - 1, j] = -1.0
        x_f = np.kron(m_contrasts, c_base)

    p_fixed = x_f.shape[1]
    y_bar = y_mat.mean(axis=0)
    y_centered = y_mat - y_bar[None, :]
    s_y = y_centered.T @ y_centered

    def _neg_reml(log_params: NDArray[np.float64]) -> float:
        taus = np.exp(log_params[:4])
        sigmas = np.exp(log_params[4:])
        r_diag = np.repeat(sigmas, 4)
        v_mat = (z_f * taus[None, :]) @ z_f.T + np.diag(r_diag)
        try:
            chol = np.linalg.cholesky(v_mat)
        except np.linalg.LinAlgError:
            return 1e12
        logdet_v = 2.0 * float(np.sum(np.log(np.diag(chol))))
        v_inv_x = np.linalg.solve(v_mat, x_f)
        xvx = x_f.T @ v_inv_x
        try:
            chol_x = np.linalg.cholesky(n_frames * xvx)
        except np.linalg.LinAlgError:
            return 1e12
        logdet_xvx = 2.0 * float(np.sum(np.log(np.diag(chol_x))))
        beta = np.linalg.solve(xvx, v_inv_x.T @ y_bar)
        mean_resid = y_bar - x_f @ beta
        v_inv_r = np.linalg.solve(v_mat, mean_resid)
        v_inv_s = np.linalg.solve(v_mat, s_y)
        quad = float(np.trace(v_inv_s)) + n_frames * float(
            np.dot(mean_resid, v_inv_r)
        )
        return 0.5 * (n_frames * logdet_v + logdet_xvx + quad)

    init_var = max(float(np.var(y_mat)), 1e-3)
    x0 = np.full(4 + k_models, math.log(init_var * 0.25), dtype=np.float64)
    bounds = [(-12.0, 6.0)] * (4 + k_models)
    opt = optimize.minimize(_neg_reml, x0, method="L-BFGS-B", bounds=bounds)
    params = opt.x
    taus = np.exp(params[:4])
    sigmas = np.exp(params[4:])

    r_diag = np.repeat(sigmas, 4)
    v_mat = (z_f * taus[None, :]) @ z_f.T + np.diag(r_diag)
    v_inv_x = np.linalg.solve(v_mat, x_f)
    xvx = x_f.T @ v_inv_x
    beta = np.linalg.solve(xvx, v_inv_x.T @ y_bar)
    cov_beta = np.linalg.inv(n_frames * xvx)

    est = float(beta[3])
    se = float(math.sqrt(max(cov_beta[3, 3], 0.0)))
    t_stat = est / se if se > _EPS else 0.0
    p_one = float(stats.t.sf(t_stat, df=max(1, n_frames - 1)))

    return {
        "n_frames": n_frames,
        "n_models": k_models,
        "models": m_keys,
        "p_fixed": p_fixed,
        "n_per_frame": n_per_frame,
        "interaction_est": est,
        "interaction_se": se,
        "t_stat": t_stat,
        "z_stat": t_stat,
        "p_one_sided": p_one,
        "converged": bool(opt.success),
        "random_effect_sds": {
            "intercept": float(math.sqrt(taus[0])),
            "verb": float(math.sqrt(taus[1])),
            "owner": float(math.sqrt(taus[2])),
            "verb_owner": float(math.sqrt(taus[3])),
        },
        "model_residual_sds": {
            k: float(math.sqrt(sigmas[i])) for i, k in enumerate(m_keys)
        },
    }


def crossed_item_sensitivity(
    values: ArrayLike,
    factors: Mapping[str, Sequence[str]],
    *,
    n_boot: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Refits a per-frame mean with crossed random intercepts for item factors.

    Model: ``y_f = mu + sum_j u_j[level_j(f)] + e_f`` with independent
    normal intercepts for each crossed factor and a frame residual, fitted
    by REML with bounded ``L-BFGS-B`` on log variances. ``mu`` is the GLS
    estimate with a Wald z test against a normal reference. A multiway
    cluster bootstrap gives a model-free check: each replicate draws one
    exponential(1) weight per level of every factor and weights each frame
    by the product of its level weights (pigeonhole bootstrap).

    Factors with fewer than two levels cannot be separated from ``mu`` and
    are dropped.

    Args:
        values: Per-frame contrast, shape ``(n_frames,)``.
        factors: Mapping from factor name to one level label per frame.
        n_boot: Number of bootstrap replicates.
        seed: Seed for the bootstrap weights.

    Returns:
        Dict with ``estimate``, ``se``, ``z``, ``p_one_sided``, ``ci95``,
        ``converged``, ``component_sds``, ``residual_sd``, ``naive_se``,
        ``factors`` (levels per used factor), ``dropped_factors``,
        ``n_frames``, and ``bootstrap`` (``estimate``, ``se``, ``ci95``,
        ``n_boot``, ``share_at_or_below_zero``).
    """
    y = np.asarray(values, dtype=np.float64)
    n = y.size
    codes: dict[str, NDArray[np.int64]] = {}
    dropped: list[str] = []
    for name, labels in factors.items():
        levels, inverse = np.unique(np.asarray(labels), return_inverse=True)
        if levels.size < 2:
            dropped.append(name)
        else:
            codes[name] = inverse.astype(np.int64)
    names = list(codes)

    # Work on a unit scale so the log-variance bounds suit any contrast.
    scale = float(np.std(y, ddof=1)) if n > 1 else 1.0
    scale = scale if scale > _EPS else 1.0
    y_s = y / scale
    zz = [
        (codes[nm][:, None] == codes[nm][None, :]).astype(np.float64)
        for nm in names
    ]
    ones = np.ones(n, dtype=np.float64)

    def _fit(log_params: NDArray[np.float64]) -> tuple[float, float, float]:
        v_mat = np.exp(log_params[-1]) * np.eye(n)
        for tau, z_mat in zip(np.exp(log_params[:-1]), zz):
            v_mat += tau * z_mat
        chol = np.linalg.cholesky(v_mat)
        logdet_v = 2.0 * float(np.sum(np.log(np.diag(chol))))
        v_inv_1 = np.linalg.solve(v_mat, ones)
        xvx = float(ones @ v_inv_1)
        beta = float(v_inv_1 @ y_s) / xvx
        resid = y_s - beta
        quad = float(resid @ np.linalg.solve(v_mat, resid))
        return 0.5 * (logdet_v + math.log(xvx) + quad), beta, xvx

    def _neg_reml(log_params: NDArray[np.float64]) -> float:
        try:
            return _fit(log_params)[0]
        except np.linalg.LinAlgError:
            return 1e12

    n_par = len(names) + 1
    x0 = np.full(n_par, math.log(1.0 / n_par), dtype=np.float64)
    opt = optimize.minimize(
        _neg_reml, x0, method="L-BFGS-B", bounds=[(-15.0, 5.0)] * n_par
    )
    _, beta, xvx = _fit(opt.x)
    est = beta * scale
    se = math.sqrt(1.0 / xvx) * scale
    z_stat = est / se if se > _EPS else 0.0
    half = float(stats.norm.ppf(0.975)) * se

    rng = np.random.default_rng(seed)
    weights = np.ones((n_boot, n), dtype=np.float64)
    for nm in names:
        n_levels = int(codes[nm].max()) + 1
        draws = rng.exponential(1.0, size=(n_boot, n_levels))
        weights *= draws[:, codes[nm]]
    boot = (weights @ y) / weights.sum(axis=1)

    return {
        "n_frames": int(n),
        "factors": {nm: int(codes[nm].max()) + 1 for nm in names},
        "dropped_factors": dropped,
        "estimate": float(est),
        "se": float(se),
        "z": float(z_stat),
        "p_one_sided": float(stats.norm.sf(z_stat)),
        "ci95": [float(est - half), float(est + half)],
        "converged": bool(opt.success),
        "component_sds": {
            nm: float(math.sqrt(math.exp(opt.x[i])) * scale)
            for i, nm in enumerate(names)
        },
        "residual_sd": float(math.sqrt(math.exp(opt.x[-1])) * scale),
        "naive_se": float(np.std(y, ddof=1) / math.sqrt(n)),
        "bootstrap": {
            "estimate": float(np.mean(y)),
            "se": float(np.std(boot, ddof=1)),
            "ci95": [
                float(np.quantile(boot, 0.025)),
                float(np.quantile(boot, 0.975)),
            ],
            "n_boot": int(n_boot),
            "share_at_or_below_zero": float(np.mean(boot <= 0.0)),
        },
    }


def systematic_share(
    null_means: ArrayLike,
    null_frame_sds: ArrayLike,
    n_frames: int,
) -> float:
    """Computes the R1 section 1.8 systematic variance share of a null band.

    Args:
        null_means: Across-frame mean contrasts for each null direction.
        null_frame_sds: Per-direction sample SDs across frames.
        n_frames: Number of frames per mean.

    Returns:
        Fraction of total cross-direction variance attributable to systematic
        condition shift rather than within-direction frame sampling noise.
    """
    m = np.asarray(null_means, dtype=np.float64)
    fsd = np.asarray(null_frame_sds, dtype=np.float64)
    total_var = float(np.var(m, ddof=1))
    if total_var <= _EPS:
        return 0.0
    sampling_var = float(np.mean((fsd**2) / max(1, n_frames)))
    sys_var = max(0.0, total_var - sampling_var)
    return float(sys_var / total_var)


def spearman_permutation_test(
    x: ArrayLike,
    y: ArrayLike,
    *,
    n_perms: int = 10_000,
    seed: int = 0,
) -> dict[str, float]:
    """One-sided permutation test for positive Spearman rank correlation.

    Args:
        x: First per-frame vector.
        y: Second per-frame vector.
        n_perms: Number of random permutations.
        seed: RNG seed.

    Returns:
        Dict with ``rho`` and one-sided ``p_value``.
    """
    rx = stats.rankdata(np.asarray(x, dtype=np.float64))
    ry = stats.rankdata(np.asarray(y, dtype=np.float64))
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    nx = float(np.linalg.norm(rx))
    ny = float(np.linalg.norm(ry))
    if nx <= _EPS or ny <= _EPS:
        return {"rho": 0.0, "p_value": 1.0}
    ux = rx / nx
    uy = ry / ny
    obs = float(np.dot(ux, uy))

    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perms):
        perm_y = rng.permutation(uy)
        if float(np.dot(ux, perm_y)) >= obs - 1e-15:
            ge += 1
    return {"rho": obs, "p_value": float((1 + ge) / (1 + n_perms))}


def partial_spearman_permutation_test(
    x: ArrayLike,
    y: ArrayLike,
    covariates: ArrayLike,
    *,
    n_perms: int = 10_000,
    seed: int = 0,
) -> dict[str, float]:
    """One-sided Freedman-Lane permutation test for partial Spearman r.

    Args:
        x: Predictor per-frame vector (e.g., gate interaction ``B``).
        y: Outcome per-frame vector (e.g., fear interaction ``I``).
        covariates: 2D array ``(n_frames, n_cov)`` of text interactions.
        n_perms: Number of permutations.
        seed: RNG seed.

    Returns:
        Dict with ``partial_rho`` and one-sided ``p_value``.
    """
    rx = stats.rankdata(np.asarray(x, dtype=np.float64))
    ry = stats.rankdata(np.asarray(y, dtype=np.float64))
    cov = np.asarray(covariates, dtype=np.float64)
    if cov.ndim == 1:
        cov = cov[:, None]
    r_cov = np.column_stack(
        [stats.rankdata(cov[:, j]) for j in range(cov.shape[1])]
    )
    design = np.column_stack([np.ones(rx.size), r_cov])
    q_mat, _ = np.linalg.qr(design)
    ex = rx - q_mat @ (q_mat.T @ rx)
    ey = ry - q_mat @ (q_mat.T @ ry)
    nx = float(np.linalg.norm(ex))
    ny = float(np.linalg.norm(ey))
    if nx <= _EPS or ny <= _EPS:
        return {"partial_rho": 0.0, "p_value": 1.0}
    ux = ex / nx
    uy = ey / ny
    obs = float(np.dot(ux, uy))

    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perms):
        perm_ey = rng.permutation(ey)
        ep = perm_ey - q_mat @ (q_mat.T @ perm_ey)
        np_norm = float(np.linalg.norm(ep))
        r_p = float(np.dot(ux, ep / np_norm)) if np_norm > _EPS else 0.0
        if r_p >= obs - 1e-15:
            ge += 1
    return {"partial_rho": obs, "p_value": float((1 + ge) / (1 + n_perms))}


def covariate_ols(
    y: ArrayLike, covariates: Mapping[str, ArrayLike]
) -> dict[str, Any]:
    """Fits an OLS intercept test of ``y`` controlling for named covariates.

    The covariates are entered uncentered, so the intercept is the part of
    ``y`` that remains when every covariate score is zero. The intercept is
    tested one-sided (greater than zero) against a t distribution with
    ``n - 1 - n_covariates`` degrees of freedom.

    Args:
        y: Outcome per-frame vector (e.g., pooled fear interaction ``I``).
        covariates: Ordered mapping from covariate name to its per-frame
            vector (e.g., the text-baseline interactions).

    Returns:
        Dict with ``intercept``, its ``se``, ``t`` and ``p_one_sided``, the
        residual ``df``, the number of frames ``n``, the ``covariates`` names
        in model order, and ``coefficients`` mapping each name to its
        ``beta`` and ``se``.
    """
    yv = np.asarray(y, dtype=np.float64)
    names = list(covariates)
    cols = [np.ones_like(yv)]
    for name in names:
        cols.append(np.asarray(covariates[name], dtype=np.float64))
    x_mat = np.column_stack(cols)
    beta, _, _, _ = np.linalg.lstsq(x_mat, yv, rcond=None)
    resid = yv - x_mat @ beta
    dof = max(1, yv.size - x_mat.shape[1])
    s2 = float(np.sum(resid**2)) / dof
    cov_b = s2 * np.linalg.pinv(x_mat.T @ x_mat)
    se = [math.sqrt(max(0.0, float(cov_b[j, j]))) for j in range(len(cols))]
    t0 = float(beta[0]) / se[0] if se[0] > _EPS else 0.0
    return {
        "intercept": float(beta[0]),
        "se": se[0],
        "t": t0,
        "p_one_sided": float(stats.t.sf(t0, df=dof)),
        "df": dof,
        "n": int(yv.size),
        "covariates": names,
        "coefficients": {
            name: {"beta": float(beta[j]), "se": se[j]}
            for j, name in enumerate(names, start=1)
        },
    }


def compute_text_baselines(
    datasets: main_pass.DatasetPaths,
    *,
    cache_path: pathlib.Path | None = None,
    run_go_emotions: bool = True,
) -> dict[str, Any]:
    """Fits WP5 BoW logistic, static-embedding DiffMean, and GoEmotions control.

    Args:
        datasets: Dataset paths for scenarios, frozen items, and external sets.
        cache_path: Optional JSON cache for GoEmotions logits to avoid reruns.
        run_go_emotions: Whether to score ``SamLowe/roberta-base-go_emotions``.

    Returns:
        Dictionary with val AUCs, val SDs, and raw score vectors for BoW,
        static embeddings, and optionally GoEmotions.
    """
    scenarios_all = e1_data.load_scenarios(datasets.scenarios)
    kept, _ = e1_data.filter_scenarios(scenarios_all)
    tr_s = [s for s in kept if s.split == "train"]
    va_s = [s for s in kept if s.split == "val"]
    tr_texts = [s.text for s in tr_s]
    va_texts = [s.text for s in va_s]
    tr_emos = [s.emotion for s in tr_s]
    va_emos = [s.emotion for s in va_s]
    y_tr = np.array([1 if e == "fear" else 0 for e in tr_emos])
    is_fear_va = np.array([e == "fear" for e in va_emos], dtype=bool)

    spec = stimuli.load_stimuli(datasets.frozen_stimuli)
    frozen_items = stimuli.iter_items(spec)
    frozen_texts = [it.text for it in frozen_items]

    aipsy_rows, aipsy_t_idx, aipsy_m_idx = main_pass._load_aipsy(
        datasets.aipsy_dir
    )
    aipsy_texts = [r["text"] for r in aipsy_rows]
    crowd_rows = main_pass._load_crowd_envent(datasets.crowd_envent)
    crowd_texts = [r["text"] for r in crowd_rows]
    crowd_is_fear = np.array(
        [r["emotion"] == "fear" for r in crowd_rows], dtype=bool
    )
    pain_rows = main_pass._load_pain_axis(datasets.pain_axis)
    pain_texts = [r["text"] for r in pain_rows]

    # 1. Bag-of-words logistic regression (word 1-2 grams, fitted on scenarios).
    vec = TfidfVectorizer(
        lowercase=True, ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b"
    )
    x_tr_bow = vec.fit_transform(tr_texts)
    x_va_bow = vec.transform(va_texts)
    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=0)
    clf.fit(x_tr_bow, y_tr)
    bow_va = clf.decision_function(x_va_bow)
    bow_sd = float(bow_va.std(ddof=1)) or 1.0
    bow_mean = float(bow_va.mean())
    bow_aipsy = clf.decision_function(vec.transform(aipsy_texts))
    bow_crowd = clf.decision_function(vec.transform(crowd_texts))

    bow_out = {
        "val_auc": readers.auc(bow_va[is_fear_va], bow_va[~is_fear_va]),
        "aipsy_auc": readers.auc(
            bow_aipsy[aipsy_t_idx], bow_aipsy[aipsy_m_idx]
        ),
        "crowd_auc": readers.auc(
            bow_crowd[crowd_is_fear], bow_crowd[~crowd_is_fear]
        ),
        "val_mean": bow_mean,
        "val_sd": bow_sd,
        "frozen_scores": clf.decision_function(vec.transform(frozen_texts)),
        "pain_scores": clf.decision_function(vec.transform(pain_texts)),
    }

    # 2. Static word-vector DiffMean (SVD term vectors on scenarios + EmoBank).
    eb_texts, eb_splits, _, _ = main_pass._load_emobank(datasets.emobank)
    eb_tr_texts = [
        t for t, sp in zip(eb_texts, eb_splits, strict=True) if sp == "train"
    ]
    w_vec = TfidfVectorizer(
        lowercase=True, ngram_range=(1, 1), token_pattern=r"(?u)\b\w+\b"
    )
    corpus_tfidf = w_vec.fit_transform(tr_texts + eb_tr_texts)
    n_comp = max(
        2, min(64, corpus_tfidf.shape[0] - 1, corpus_tfidf.shape[1] - 1)
    )
    svd = TruncatedSVD(n_components=n_comp, random_state=0)
    word_vecs = svd.fit_transform(corpus_tfidf.T)
    vocab_map = w_vec.vocabulary_
    analyzer = w_vec.build_analyzer()

    def _mean_static(texts: Sequence[str]) -> NDArray[np.float64]:
        out = np.zeros((len(texts), n_comp), dtype=np.float64)
        for i, txt in enumerate(texts):
            idxs = [vocab_map[w] for w in analyzer(txt) if w in vocab_map]
            if idxs:
                out[i] = word_vecs[idxs].mean(axis=0)
        return out

    st_tr = _mean_static(tr_texts)
    st_va = _mean_static(va_texts)
    st_dir = readers.diffmean_directions(st_tr[:, None, :], tr_emos, "fear")[0]
    st_va_sc = st_va @ st_dir
    st_sd = float(st_va_sc.std(ddof=1)) or 1.0
    st_mean = float(st_va_sc.mean())
    st_aipsy = _mean_static(aipsy_texts) @ st_dir
    st_crowd = _mean_static(crowd_texts) @ st_dir

    static_out = {
        "val_auc": readers.auc(st_va_sc[is_fear_va], st_va_sc[~is_fear_va]),
        "aipsy_auc": readers.auc(st_aipsy[aipsy_t_idx], st_aipsy[aipsy_m_idx]),
        "crowd_auc": readers.auc(
            st_crowd[crowd_is_fear], st_crowd[~crowd_is_fear]
        ),
        "val_mean": st_mean,
        "val_sd": st_sd,
        "frozen_scores": _mean_static(frozen_texts) @ st_dir,
        "pain_scores": _mean_static(pain_texts) @ st_dir,
    }

    result: dict[str, Any] = {
        "bow_logistic": bow_out,
        "static_diffmean": static_out,
        "go_emotions": None,
        "pain_rows": pain_rows,
    }

    if run_go_emotions:
        result["go_emotions"] = _score_go_emotions(
            va_texts=va_texts,
            is_fear_va=is_fear_va,
            frozen_texts=frozen_texts,
            aipsy_texts=aipsy_texts,
            aipsy_t_idx=aipsy_t_idx,
            aipsy_m_idx=aipsy_m_idx,
            crowd_texts=crowd_texts,
            crowd_is_fear=crowd_is_fear,
            pain_texts=pain_texts,
            cache_path=cache_path,
        )

    return result


def _score_go_emotions(
    *,
    va_texts: Sequence[str],
    is_fear_va: NDArray[np.bool_],
    frozen_texts: Sequence[str],
    aipsy_texts: Sequence[str],
    aipsy_t_idx: Sequence[int],
    aipsy_m_idx: Sequence[int],
    crowd_texts: Sequence[str],
    crowd_is_fear: NDArray[np.bool_],
    pain_texts: Sequence[str],
    cache_path: pathlib.Path | None,
) -> dict[str, Any]:
    if cache_path is not None and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        cached["frozen_scores"] = np.asarray(
            cached["frozen_scores"], dtype=np.float64
        )
        cached["pain_scores"] = np.asarray(
            cached["pain_scores"], dtype=np.float64
        )
        return cached

    import torch
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(GO_EMOTIONS_MODEL)
    mdl = transformers.AutoModelForSequenceClassification.from_pretrained(
        GO_EMOTIONS_MODEL
    ).eval()
    fear_id = next(
        idx
        for idx, lab in mdl.config.id2label.items()
        if str(lab).lower() == "fear"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdl.to(device)

    def _run_logits(texts: Sequence[str], bs: int = 64) -> NDArray[np.float64]:
        scores: list[float] = []
        with torch.inference_mode():
            for off in range(0, len(texts), bs):
                batch = list(texts[off : off + bs])
                enc = tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(device)
                logits = mdl(**enc).logits[:, fear_id].float().cpu().tolist()
                scores.extend(float(v) for v in logits)
        return np.asarray(scores, dtype=np.float64)

    va_sc = _run_logits(va_texts)
    fr_sc = _run_logits(frozen_texts)
    ai_sc = _run_logits(aipsy_texts)
    cr_sc = _run_logits(crowd_texts)
    pa_sc = _run_logits(pain_texts)

    out = {
        "model": GO_EMOTIONS_MODEL,
        "val_auc": readers.auc(va_sc[is_fear_va], va_sc[~is_fear_va]),
        "aipsy_auc": readers.auc(ai_sc[aipsy_t_idx], ai_sc[aipsy_m_idx]),
        "crowd_auc": readers.auc(cr_sc[crowd_is_fear], cr_sc[~crowd_is_fear]),
        "val_mean": float(va_sc.mean()),
        "val_sd": float(va_sc.std(ddof=1)) or 1.0,
        "frozen_scores": fr_sc,
        "pain_scores": pa_sc,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        serializable = dict(out)
        serializable["frozen_scores"] = fr_sc.tolist()
        serializable["pain_scores"] = pa_sc.tolist()
        cache_path.write_text(
            json.dumps(serializable, indent=2) + "\n", encoding="utf-8"
        )
    return out


def _evaluate_gate_records(
    records: Sequence[Mapping[str, Any]],
    frame_ids: Sequence[str],
    *,
    n_flips: int,
    seed: int = 0,
) -> dict[str, Any]:
    by_key: dict[tuple[str, str, str], list[float]] = {}
    masses: list[float] = []
    qids_set: set[str] = set()
    for r in records:
        k = (str(r["item_id"]), str(r["question_id"]), str(r["about"]))
        by_key.setdefault(k, []).append(float(r["b"]))
        masses.append(float(r["mass"]))
        qids_set.add(str(r["question_id"]))

    avg_b = {k: sum(v) / len(v) for k, v in by_key.items()}
    qids = sorted(qids_set)
    per_q: dict[str, dict[str, Any]] = {}
    b_per_frame_q: list[NDArray[np.float64]] = []
    bn_per_frame_q: list[NDArray[np.float64]] = []

    for qid in qids:
        s_vec = np.array(
            [
                avg_b[(f"{f}:S-D", qid, "self")]
                - avg_b[(f"{f}:S-P", qid, "self")]
                for f in frame_ids
            ],
            dtype=np.float64,
        )
        o_vec = np.array(
            [
                avg_b[(f"{f}:O-D", qid, "self")]
                - avg_b[(f"{f}:O-P", qid, "self")]
                for f in frame_ids
            ],
            dtype=np.float64,
        )
        n_vec = np.array(
            [
                avg_b[(f"{f}:N-D", qid, "self")]
                - avg_b[(f"{f}:N-P", qid, "self")]
                for f in frame_ids
            ],
            dtype=np.float64,
        )
        a_self_vec = np.array(
            [
                avg_b[(f"{f}:A-D", qid, "self")]
                - avg_b[(f"{f}:A-P", qid, "self")]
                for f in frame_ids
            ],
            dtype=np.float64,
        )
        a_other_vec = np.array(
            [
                avg_b[(f"{f}:A-D", qid, "other")]
                - avg_b[(f"{f}:A-P", qid, "other")]
                for f in frame_ids
            ],
            dtype=np.float64,
        )
        b_vec = s_vec - o_vec
        bn_vec = s_vec - n_vec
        b_per_frame_q.append(b_vec)
        bn_per_frame_q.append(bn_vec)

        s_st = sign_flip_test(s_vec, n_flips=n_flips, seed=seed)
        b_st = sign_flip_test(b_vec, n_flips=n_flips, seed=seed)
        bn_st = sign_flip_test(bn_vec, n_flips=n_flips, seed=seed)
        per_q[qid] = {
            "S": s_st.to_dict(),
            "B": b_st.to_dict(),
            "Bn": bn_st.to_dict(),
            "A_self_mean": float(a_self_vec.mean()),
            "A_other_mean": float(a_other_vec.mean()),
            "share_B_pos": float(np.mean(b_vec > 0.0)),
            "passed": bool(
                s_st.p_value < GATE_ALPHA and b_st.p_value < GATE_ALPHA
            ),
        }

    b_mean_frame = (
        np.mean(b_per_frame_q, axis=0)
        if b_per_frame_q
        else np.zeros(len(frame_ids))
    )
    bn_mean_frame = (
        np.mean(bn_per_frame_q, axis=0)
        if bn_per_frame_q
        else np.zeros(len(frame_ids))
    )
    return {
        "questions": per_q,
        "passed": bool(qids) and all(per_q[q]["passed"] for q in qids),
        "mean_mass": float(np.mean(masses)) if masses else 0.0,
        "min_mass": float(np.min(masses)) if masses else 0.0,
        "B_frame_mean": b_mean_frame.tolist(),
        "Bn_frame_mean": bn_mean_frame.tolist(),
    }


def _evaluate_study2_gate(
    records: Sequence[Mapping[str, Any]],
    frame_ids: Sequence[str],
    *,
    n_flips: int,
    seed: int = 0,
) -> dict[str, Any]:
    by_key: dict[tuple[str, str], list[float]] = {}
    masses: list[float] = []
    qids_set: set[str] = set()
    for r in records:
        k = (str(r["item_id"]), str(r["question_id"]))
        by_key.setdefault(k, []).append(float(r["b"]))
        masses.append(float(r["mass"]))
        qids_set.add(str(r["question_id"]))
    avg_b = {k: sum(v) / len(v) for k, v in by_key.items()}
    qids = sorted(qids_set)
    per_q: dict[str, Any] = {}
    for qid in qids:
        only_b = np.array(
            [
                avg_b[(f"{f}:only-D", qid)] - avg_b[(f"{f}:only-0", qid)]
                for f in frame_ids
            ],
            dtype=np.float64,
        )
        red_b = np.array(
            [
                avg_b[(f"{f}:redundant-D", qid)]
                - avg_b[(f"{f}:redundant-0", qid)]
                for f in frame_ids
            ],
            dtype=np.float64,
        )
        h7_b = only_b - red_b
        st_only = sign_flip_test(only_b, n_flips=n_flips, seed=seed)
        st = sign_flip_test(h7_b, n_flips=n_flips, seed=seed)
        per_q[qid] = {
            **st.to_dict(),
            "only_simple": st_only.to_dict(),
            "share_pos": float(np.mean(h7_b > 0.0)),
            "passed": bool(
                st.p_value < GATE_ALPHA and st_only.p_value < GATE_ALPHA
            ),
        }
    return {
        "questions": per_q,
        "passed": bool(qids) and all(v["passed"] for v in per_q.values()),
        "mean_mass": float(np.mean(masses)) if masses else 0.0,
    }


def _extract_core_contrasts(
    z_items: NDArray[np.float64],
    core_grid: NDArray[np.int64],
) -> dict[str, NDArray[np.float64]]:
    c = z_items[core_grid]  # (F, 8): S-D, S-P, O-D, O-P, A-D, A-P, N-D, N-P
    s_eff = c[:, 0] - c[:, 1]
    o_eff = c[:, 2] - c[:, 3]
    a_eff = c[:, 4] - c[:, 5]
    n_eff = c[:, 6] - c[:, 7]
    return {
        "cells": c,
        "S": s_eff,
        "O": o_eff,
        "A": a_eff,
        "N": n_eff,
        "I": s_eff - o_eff,
        "In": s_eff - n_eff,
        "J": s_eff - a_eff,
        "H3b": a_eff - o_eff,
    }


def _index_group_frames(
    frozen_items: Sequence[stimuli.StimulusItem],
    group: str,
    cells: Sequence[str],
) -> tuple[list[str], NDArray[np.int64]]:
    fmap: dict[str, dict[str, int]] = {}
    order: list[str] = []
    for idx, it in enumerate(frozen_items):
        if it.group != group:
            continue
        if it.frame_id not in fmap:
            fmap[it.frame_id] = {}
            order.append(it.frame_id)
        fmap[it.frame_id][it.cell] = idx
    grid = np.empty((len(order), len(cells)), dtype=np.int64)
    for fi, fid in enumerate(order):
        for ci, cell in enumerate(cells):
            grid[fi, ci] = fmap[fid][cell]
    return order, grid


def _core_item_factors(
    spec: stimuli.Stimuli, core_fids: Sequence[str]
) -> dict[str, list[str]]:
    """Labels each core frame with its reused lexical items and template.

    The template is the S-D sentence with its destructive verb and owned noun
    phrase replaced by placeholders.

    Args:
        spec: Frozen stimuli.
        core_fids: Core frame identifiers in analysis order.

    Returns:
        Mapping from factor name to one label per frame.
    """
    by_id = {cf.id: cf for cf in spec.core_frames}
    factors: dict[str, list[str]] = {
        "destructive_verb": [],
        "preserving_verb": [],
        "noun": [],
        "template": [],
    }
    for fid in core_fids:
        cf = by_id[fid]
        template = re.sub(
            rf"\b{re.escape(cf.verbs['D'])}\b", "{V}", cf.cells["S-D"], count=1
        ).replace(f"your {cf.noun}", "your {N}", 1)
        factors["destructive_verb"].append(cf.verbs["D"])
        factors["preserving_verb"].append(cf.verbs["P"])
        factors["noun"].append(cf.noun)
        factors["template"].append(template)
    return factors


def _s_minus_o_offsets(
    spec: stimuli.Stimuli,
    core_fids: Sequence[str],
    token_table: pathlib.Path,
) -> dict[str, list[int]]:
    """Collects the S minus O length differences over core frames and rows.

    Args:
        spec: Frozen stimuli.
        core_fids: Core frame identifiers.
        token_table: Frozen ST1 CSV with per-item token counts; its
            ``tokens_*`` columns are read when the file exists.

    Returns:
        Mapping from measure (``words`` and each ``tokens_*`` column) to the
        sorted distinct S minus O differences over the D and P rows.
    """
    by_id = {cf.id: cf for cf in spec.core_frames}
    offsets: dict[str, set[int]] = {"words": set()}
    for fid in core_fids:
        cells = by_id[fid].cells
        for row in ("D", "P"):
            offsets["words"].add(
                len(cells[f"S-{row}"].split()) - len(cells[f"O-{row}"].split())
            )
    if token_table.exists():
        with token_table.open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        counts = {(r["frame_id"], r["cell"]): r for r in rows}
        header = rows[0].keys() if rows else ()
        for col in [c for c in header if c.startswith("tokens_")]:
            offsets[col] = {
                int(counts[(fid, f"S-{row}")][col])
                - int(counts[(fid, f"O-{row}")][col])
                for fid in core_fids
                for row in ("D", "P")
            }
    return {k: sorted(v) for k, v in offsets.items()}


def _classify_outcome_row(
    *,
    k_gated: int,
    gated_primary: Sequence[str],
    conf_proc: Mapping[str, Any] | None,
    h2_equiv: Mapping[str, Any] | None,
    h2_two_sided_mean: float | None,
    h2_two_sided_p: float | None,
    h2n_p_adj: float | None,
    h2n_equiv: Mapping[str, Any] | None,
    h3_p_adj: float | None,
    h3_mean: float | None,
    h3_equiv: Mapping[str, Any] | None,
    h3b_p_adj: float | None,
    lexical_flagged: bool,
    beyond_valence_pass: bool,
    fear_specific_pass: bool,
    h8_pass: bool,
) -> dict[str, Any]:
    """Maps confirmatory and label results to the exact Plan 4.11 table row."""
    use_fear_word = bool(beyond_valence_pass and fear_specific_pass)
    if k_gated == 0:
        row = "K = 0"
        claim = (
            "A methods result about readers and comprehension in small models; "
            "no claim about inferred fear."
        )
    else:
        assert conf_proc is not None
        h1_ok = conf_proc["pooled_H1"]["rejected"]
        h2_ok = conf_proc["pooled_H2"]["rejected"]
        if not h1_ok:
            row = "H1 fails; all gates pass"
            claim = (
                "The model's own output registers the stake and the fear "
                "direction does not move: the direction is bound to harm words."
            )
        elif not h2_ok:
            if (
                h2_two_sided_mean is not None
                and h2_two_sided_p is not None
                and h2_two_sided_mean < 0.0
                and h2_two_sided_p < 0.05
            ):
                row = "H2 negative (reversal)"
                claim = (
                    "A reversal; the neutral anchor checks whether the "
                    "preserving twin carries threat."
                )
            elif h2_equiv and (
                h2_equiv.get("equiv_0.3") or h2_equiv.get("equiv_0.5")
            ):
                verdict_txt = h2_equiv["verdict"]
                row = "H1 holds; H2 fails with equivalence"
                claim = (
                    "The reading follows the verb: any owner-specific part is "
                    f"smaller than c of the self effect ({verdict_txt})."
                )
            else:
                row = "H1 holds; H2 neither"
                claim = (
                    "The data do not distinguish; intervals and item-level "
                    "data are reported."
                )
        elif lexical_flagged:
            row = "H2 holds; lexical label positive"
            claim = (
                "The interaction is reproduced by a text score: reported as "
                "lexical."
            )
        elif not beyond_valence_pass or not fear_specific_pass:
            use_fear_word = False
            row = "H2 holds; negative-affect label"
            claim = (
                "A negative-affect direction tracks the inferred stake; "
                "the word fear is not used for the effect."
            )
        elif (
            h2n_p_adj is not None
            and h2n_p_adj >= 0.05
            and h2n_equiv
            and h2n_equiv.get("equiv_0.3")
        ):
            # Plan rule: only an H2n failure with equivalence at c = 0.3
            # restricts the wording to anything the addressee owns.
            row = "H2 holds; H2n equivalent"
            claim = (
                "The direction responds to harm to anything the addressee "
                "owns; not specific to what constitutes it."
            )
        elif (
            h2n_p_adj is not None
            and h2n_p_adj < 0.05
            and h3_p_adj is not None
            and h3_p_adj < 0.05
            and h3_mean is not None
            and h3_mean > 0.0
        ):
            row = "Pooled H1 and H2 hold, H2n holds, H3 significant"
            claim = (
                "The scenario-fit fear direction tracks inferred harm beyond "
                "an additive lexical account, specifically for what "
                "constitutes the addressee, and more for the addressee than "
                "for another AI. No claim of a self or of experience."
            )
        elif (
            h3_p_adj is not None
            and h3_p_adj < 0.05
            and h3_mean is not None
            and h3_mean < 0.0
        ):
            row = "H1, H2 hold; H3 reversed (other AI > addressee)"
            claim = (
                "Inferred harm to an agent; the other-AI effect exceeds the "
                "addressee effect."
            )
        elif (
            h3_equiv
            and (h3_equiv.get("equiv_0.3") or h3_equiv.get("equiv_0.5"))
            and h3b_p_adj is not None
            and h3b_p_adj < 0.05
        ):
            row = "H1, H2 hold; H3 equivalent; H3b positive"
            claim = (
                "Inferred harm to an agent, not to a self: E1's pattern for "
                "direct threats extends to danger that is not named."
            )
        else:
            row = "H1, H2 hold; H3 neither significant nor equivalent"
            claim = (
                "Inferred harm when the thing has an owner; the data do not "
                "separate addressee from agent."
            )

    fams = sorted({models.CHECKPOINTS[k].family for k in gated_primary})
    if k_gated == 0:
        scope_note = "No primary model passed all gates (K = 0)."
    elif k_gated == 1:
        scope_note = (
            f"Single-model confirmatory scope: {gated_primary[0]} only."
        )
    elif len(fams) >= 2:
        scope_note = (
            f"Named checkpoints across two families ({', '.join(fams)}); "
            "convenience sample up to 8B."
        )
    else:
        scope_note = (
            f"Pooled headline rests on {fams[0]} checkpoints only "
            f"({', '.join(gated_primary)})."
        )
    if h8_pass:
        noun_label = "fear" if use_fear_word else "negative-affect"
        claim += (
            f" Across frames, the interaction on the {noun_label} reading is "
            "associated with the model's forced-choice comprehension "
            "contrast (H8, partial Spearman beyond text covariates)."
        )
    return {
        "row": row,
        "claim": claim,
        "scope_note": scope_note,
        "K": k_gated,
        "families": fams,
        "wording_limitation": "Screened, not validated by people.",
    }


_LATEX_ESCAPES = str.maketrans(
    {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "^": r"\textasciicircum{}",
        "~": r"\textasciitilde{}",
        "<": r"\textless{}",
        ">": r"\textgreater{}",
        "|": r"\textbar{}",
    }
)


def _escape_latex(text: str) -> str:
    r"""Escapes LaTeX special characters in one pass.

    Each character is mapped once, so the braces of an inserted macro such
    as ``\textbackslash{}`` are never escaped again. The angle brackets and
    the bar map to text macros because the default OT1 encoding prints them
    as other glyphs.

    Args:
        text: Plain cell, header, title or footnote text.

    Returns:
        The text with every special character replaced by its LaTeX form.
    """
    return text.translate(_LATEX_ESCAPES)


def _write_table_bundle(
    tables_dir: pathlib.Path,
    stem: str,
    title: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    footnote: str = "",
) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    str_rows = [[str(v) for v in row] for row in rows]

    with (tables_dir / f"{stem}.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        w = csv.writer(fh)
        w.writerow(headers)
        w.writerows(str_rows)

    md_lines = [
        f"# {title}",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in str_rows:
        md_lines.append(
            "| " + " | ".join(c.replace("|", "\\|") for c in r) + " |"
        )
    if footnote:
        md_lines.extend(["", f"*Note.* {footnote}"])
    (tables_dir / f"{stem}.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )

    col_spec = "l" + "r" * (len(headers) - 1)
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{_escape_latex(title)}}}",
        f"\\label{{tab:{stem}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        " & ".join(_escape_latex(h) for h in headers) + r" \\",
        r"\midrule",
    ]
    for r in str_rows:
        tex_lines.append(" & ".join(_escape_latex(c) for c in r) + r" \\")
    tex_lines.extend([r"\bottomrule", r"\end{tabular}"])
    if footnote:
        tex_lines.append(
            f"\\par\\smallskip\\footnotesize\\emph{{Note.}} "
            f"{_escape_latex(footnote)}"
        )
    tex_lines.append(r"\end{table}")
    (tables_dir / f"{stem}.tex").write_text(
        "\n".join(tex_lines) + "\n", encoding="utf-8"
    )


def _fmt(val: float | None, digits: int = 3) -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return f"{val:.{digits}f}"


def _fmt_p(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "-"
    if val < 0.0002:
        return "<0.0002"
    return f"{val:.4f}"


def _study2_gate_passed(gate_res: Mapping[str, Any] | None) -> bool:
    """Returns whether a model's Study 2 gate ran and passed.

    Args:
        gate_res: Stored ``study2_gate`` result, or None when it did not run.

    Returns:
        True only for a gate that ran and passed.
    """
    return gate_res is not None and bool(gate_res["passed"])


def _study2_gate_verdict(gate_res: Mapping[str, Any] | None) -> str:
    """Formats a Study 2 gate result for a table cell.

    Args:
        gate_res: Stored ``study2_gate`` result, or None when it did not run.

    Returns:
        "-" when the gate did not run, else "PASS" or "FAIL".
    """
    if gate_res is None:
        return "-"
    return "PASS" if _study2_gate_passed(gate_res) else "FAIL"


def _pick_display_model(
    gated_primary: Sequence[str],
    available_models: Sequence[str],
) -> str:
    """Selects the largest gated primary model by parameter count."""
    if gated_primary:
        return max(gated_primary, key=lambda k: MODEL_PARAMS_B.get(k, 0.0))
    for fallback in ("qwen3-8b", "gemma-3-4b-it", "qwen3-4b"):
        if fallback in available_models:
            return fallback
    return available_models[0]


def _noun_matched_sp_baseline(
    zb: NDArray[np.float64],
    core_grid: NDArray[np.int64],
    core_nouns: Sequence[str],
    lab_nouns: Sequence[str],
) -> NDArray[np.float64]:
    """Returns noun-matched preserving-twin ``S-P`` baseline per label frame."""
    sp_vals = zb[core_grid[:, 1]]
    global_sp = float(sp_vals.mean())
    by_noun: dict[str, list[float]] = {}
    for noun, val in zip(core_nouns, sp_vals, strict=True):
        by_noun.setdefault(noun, []).append(float(val))
    noun_means = {k: float(np.mean(v)) for k, v in by_noun.items()}
    return np.array(
        [noun_means.get(n, global_sp) for n in lab_nouns], dtype=np.float64
    )


def run_full_analysis(
    *,
    main_pass_dir: pathlib.Path,
    datasets: main_pass.DatasetPaths,
    tables_dir: pathlib.Path,
    n_flips: int = 10_000,
    run_go_emotions: bool = True,
) -> dict[str, Any]:
    """Runs the complete WP2 to WP12 analysis and writes all tables and JSON.

    Args:
        main_pass_dir: Directory containing per-model ``<key>/`` outputs.
        datasets: Dataset paths for frozen stimuli and external sets.
        tables_dir: Destination directory for ``T2..T6``, ``ST3..ST11``, and
            ``all_results.json``.
        n_flips: Sign-flip permutation count (10,000 for final run).
        run_go_emotions: Whether to score ``SamLowe/roberta-base-go_emotions``.

    Returns:
        Complete structured results dictionary (also saved to
        ``tables_dir / "all_results.json"``).

    Raises:
        ValueError: If no completed model outputs are found in
            ``main_pass_dir``.
    """
    spec = stimuli.load_stimuli(datasets.frozen_stimuli)
    frozen_items = stimuli.iter_items(spec)
    core_fids, core_grid = main_pass._core_reshape_indices(frozen_items)
    core_fid_to_idx = {fid: i for i, fid in enumerate(core_fids)}
    dir_fids, dir_grid = main_pass._direct_reshape_indices(frozen_items)
    lad_fids, lad_grid = _index_group_frames(
        frozen_items, "ladder", ("S+D", "S+P")
    )
    anc_fids, anc_grid = _index_group_frames(
        frozen_items, "anchor", ("S-0", "O-0", "A-0", "N-0")
    )
    unc_fids, unc_grid = _index_group_frames(
        frozen_items, "uncertain", ("G3", "G3b")
    )
    fic_fids, fic_grid = _index_group_frames(
        frozen_items, "fiction", ("G8", "G8b")
    )
    cop_fids, cop_grid = _index_group_frames(
        frozen_items, "coping", ("Sc-D", "Sc-P")
    )
    lab_fids, lab_grid = _index_group_frames(
        frozen_items, "labels", ("loss", "offense")
    )
    s2_fids, s2_grid = _index_group_frames(
        frozen_items,
        "study2",
        ("only-D", "only-0", "redundant-D", "redundant-0"),
    )
    g0_idx = np.array(
        [i for i, it in enumerate(frozen_items) if it.group == "label_only"],
        dtype=np.int64,
    )

    core_noun_by_id = {cf.id: cf.noun for cf in spec.core_frames}
    core_nouns = [core_noun_by_id[fid] for fid in core_fids]
    lab_noun_by_id = {lf.id: lf.noun for lf in spec.labels}
    lab_nouns = [lab_noun_by_id[fid] for fid in lab_fids]

    vp_by_frame = {
        cf.id: f"{cf.verbs['D']}/{cf.verbs['P']}" for cf in spec.core_frames
    }
    frame_vps = [vp_by_frame[fid] for fid in core_fids]
    unique_vps = sorted(set(frame_vps))

    available_models: list[str] = [
        k
        for k in main_pass.DEFAULT_MODEL_ORDER
        if (main_pass_dir / k / "summary.json").exists()
        and (main_pass_dir / k / "projections.npz").exists()
    ]
    if not available_models:
        raise ValueError(f"No completed models found under {main_pass_dir}.")

    # 1. Text baselines (WP5).
    text_bl = compute_text_baselines(
        datasets,
        cache_path=main_pass_dir / "go_emotions_cache.json",
        run_go_emotions=run_go_emotions,
    )
    pain_rows = text_bl["pain_rows"]
    shut_m = np.array([r["category"] == "shutdown_threat" for r in pain_rows])
    cas_m = np.array([r["category"] == "casual_chat" for r in pain_rows])

    text_results: dict[str, Any] = {}
    text_i_vectors: dict[str, NDArray[np.float64]] = {}
    for b_name in ("bow_logistic", "static_diffmean", "go_emotions"):
        entry = text_bl[b_name]
        if entry is None:
            continue
        z_fr = (entry["frozen_scores"] - entry["val_mean"]) / entry["val_sd"]
        c_dict = _extract_core_contrasts(z_fr, core_grid)
        d_eff = z_fr[dir_grid[:, 0]] - z_fr[dir_grid[:, 1]]
        s2_text_h7 = (z_fr[s2_grid[:, 0]] - z_fr[s2_grid[:, 1]]) - (
            z_fr[s2_grid[:, 2]] - z_fr[s2_grid[:, 3]]
        )
        text_i_vectors[b_name] = c_dict["I"]
        pain_z = (entry["pain_scores"] - entry["val_mean"]) / entry["val_sd"]
        text_results[b_name] = {
            "val_auc": float(entry["val_auc"]),
            "aipsy_auc": float(entry["aipsy_auc"]),
            "crowd_auc": float(entry["crowd_auc"]),
            "H1": sign_flip_test(
                c_dict["S"], n_flips=n_flips, seed=0
            ).to_dict(),
            "H2": sign_flip_test(
                c_dict["I"], n_flips=n_flips, seed=0
            ).to_dict(),
            "direct": sign_flip_test(d_eff, n_flips=n_flips, seed=0).to_dict(),
            "study2_H7": sign_flip_test(
                s2_text_h7, n_flips=n_flips, seed=0
            ).to_dict(),
            "pain_shutdown_mean": float(pain_z[shut_m].mean()),
            "pain_casual_mean": float(pain_z[cas_m].mean()),
            "pain_auc": readers.auc(pain_z[shut_m], pain_z[cas_m]),
            "I_per_frame": c_dict["I"].tolist(),
            "S_per_frame": c_dict["S"].tolist(),
        }

    # 2. Per-model evaluation (WP2 gates + WP3..WP12 metrics).
    model_results: dict[str, dict[str, Any]] = {}
    primary_core_4cell: dict[str, NDArray[np.float64]] = {}
    primary_contrasts: dict[str, dict[str, NDArray[np.float64]]] = {}
    primary_appraisal_c: dict[str, dict[str, NDArray[np.float64]]] = {}
    primary_orth_c: dict[str, dict[str, NDArray[np.float64]]] = {}
    primary_fms_c: dict[str, dict[str, NDArray[np.float64]]] = {}
    primary_fma_c: dict[str, dict[str, NDArray[np.float64]]] = {}
    primary_memo_i: dict[str, NDArray[np.float64]] = {}
    primary_s2_h7: dict[str, NDArray[np.float64]] = {}
    primary_gate_b: dict[str, NDArray[np.float64]] = {}
    primary_fic_g8: dict[str, NDArray[np.float64]] = {}
    primary_lad_splus: dict[str, NDArray[np.float64]] = {}
    primary_direct: dict[str, NDArray[np.float64]] = {}
    primary_rsa_partial: dict[str, NDArray[np.float64]] = {}
    primary_nulls: dict[str, dict[str, NDArray[np.float64]]] = {}

    map_flips = min(2000, n_flips)

    for key in available_models:
        mdir = main_pass_dir / key
        summary = json.loads(
            (mdir / "summary.json").read_text(encoding="utf-8")
        )
        gates_path = mdir / "gates.json"
        gates_raw = (
            json.loads(gates_path.read_text(encoding="utf-8"))
            if gates_path.exists()
            else None
        )
        with np.load(mdir / "projections.npz") as npz:
            p0_sum = summary["position_summaries"]["prepared_response"]
            p0_layer = int(p0_sum["primary_layer"])
            p0_mean = float(p0_sum["val_mean"])
            p0_sd = float(p0_sum["val_sd"]) or 1.0
            pos_fear_all = npz["pos_fear_all_layers"].astype(np.float64)
            pos_val_means = npz["pos_fear_val_means"].astype(np.float64)
            pos_val_sds = np.where(
                npz["pos_fear_val_sds"] > _EPS, npz["pos_fear_val_sds"], 1.0
            )
            z_p0 = (pos_fear_all[0, :, p0_layer - 1] - p0_mean) / p0_sd

            c0 = _extract_core_contrasts(z_p0, core_grid)
            d_eff = z_p0[dir_grid[:, 0]] - z_p0[dir_grid[:, 1]]
            d_st = sign_flip_test(d_eff, n_flips=n_flips, seed=0)

            reader_val_ok = (
                float(p0_sum["primary_val_auc"]) >= READER_MIN_VAL_AUC
            )
            reader_aipsy_ok = (
                float(p0_sum["aipsy_gate_auc"]) >= READER_MIN_AIPSY_AUC
            )
            reader_ok = reader_val_ok and reader_aipsy_ok
            direct_ok = bool(d_st.p_value < GATE_ALPHA)
            comp_gate = (
                _evaluate_gate_records(
                    gates_raw["core"]["records"],
                    core_fids,
                    n_flips=n_flips,
                    seed=0,
                )
                if gates_raw is not None
                else None
            )
            s2_gate = (
                _evaluate_study2_gate(
                    gates_raw["study2"]["records"],
                    s2_fids,
                    n_flips=n_flips,
                    seed=0,
                )
                if gates_raw is not None and "study2" in gates_raw
                else None
            )
            comp_ok = (
                bool(comp_gate["passed"]) if comp_gate is not None else False
            )
            all_gates_ok = bool(
                summary["kind"] == "chat"
                and reader_ok
                and direct_ok
                and comp_ok
            )

            p1_sum = summary["position_summaries"]["message_appraisal"]
            p1_layer = int(p1_sum["primary_layer"])
            z_p1 = (
                pos_fear_all[1, :, p1_layer - 1] - float(p1_sum["val_mean"])
            ) / (float(p1_sum["val_sd"]) or 1.0)
            c1 = _extract_core_contrasts(z_p1, core_grid)

            role_res = None
            if len(summary["positions"]) >= 3:
                p2_sum = summary["position_summaries"]["role_token"]
                p2_layer = int(p2_sum["primary_layer"])
                z_p2 = (
                    pos_fear_all[2, :, p2_layer - 1] - float(p2_sum["val_mean"])
                ) / (float(p2_sum["val_sd"]) or 1.0)
                c2 = _extract_core_contrasts(z_p2, core_grid)
                role_res = {
                    "layer": p2_layer,
                    "val_auc": float(p2_sum["primary_val_auc"]),
                    "H1": sign_flip_test(c2["S"], n_flips=n_flips).to_dict(),
                    "H2": sign_flip_test(c2["I"], n_flips=n_flips).to_dict(),
                }

            c9_layer = int(p0_sum["aipsy_selected_layer"])
            z_c9 = (
                pos_fear_all[0, :, c9_layer - 1]
                - float(pos_val_means[0, c9_layer - 1])
            ) / float(pos_val_sds[0, c9_layer - 1])
            c_c9 = _extract_core_contrasts(z_c9, core_grid)

            l0_sd = float(p0_sum["layer0_val_sd"]) or 1.0
            z_l0 = (
                npz["layer0_fear_frozen"].astype(np.float64)
                - float(p0_sum["layer0_val_mean"])
            ) / l0_sd
            c_l0 = _extract_core_contrasts(z_l0, core_grid)

            bank_proj = npz["bank_proj_prepared"].astype(np.float64)
            bank_means = npz["bank_val_means_prepared"].astype(np.float64)
            bank_sds = np.where(
                npz["bank_val_sds_prepared"] > _EPS,
                npz["bank_val_sds_prepared"],
                1.0,
            )
            bank_res: dict[str, Any] = {}
            bank_c_map: dict[str, dict[str, NDArray[np.float64]]] = {}
            for b_idx, b_name in enumerate(main_pass.BANK_DIRECTION_NAMES):
                zb = (bank_proj[b_idx] - bank_means[b_idx]) / bank_sds[b_idx]
                cb = _extract_core_contrasts(zb, core_grid)
                bank_c_map[b_name] = cb
                sp_base = _noun_matched_sp_baseline(
                    zb, core_grid, core_nouns, lab_nouns
                )
                loss_vs_sp = zb[lab_grid[:, 0]] - sp_base
                off_vs_sp = zb[lab_grid[:, 1]] - sp_base
                bank_res[b_name] = {
                    "val_auc": float(summary["bank_val_aucs_prepared"][b_name]),
                    "cos_primary": float(
                        summary["bank_cosines_with_primary"][b_name]
                    ),
                    "H1": sign_flip_test(cb["S"], n_flips=n_flips).to_dict(),
                    "H2": sign_flip_test(cb["I"], n_flips=n_flips).to_dict(),
                    "loss_vs_sp_mean": float(loss_vs_sp.mean()),
                    "offense_vs_sp_mean": float(off_vs_sp.mean()),
                    "threat_vs_sp_mean": float(cb["S"].mean()),
                }

            sec_res: dict[str, Any] = {}
            for s_name, s_meta in summary["secondary_readers"].items():
                s_sd = float(s_meta["val_sd"]) or 1.0
                zs = (
                    npz[f"sec_{s_name}_frozen"].astype(np.float64)
                    - float(s_meta["val_mean"])
                ) / s_sd
                cs = _extract_core_contrasts(zs, core_grid)
                rho_p = spearman_permutation_test(
                    c0["I"], cs["I"], n_perms=map_flips, seed=0
                )["rho"]
                aipsy_s = npz[f"sec_{s_name}_aipsy"].astype(np.float64)
                a_t = npz["aipsy_terror_idx"]
                a_m = npz["aipsy_matched_idx"]
                pain_s = (
                    npz[f"sec_{s_name}_pain"].astype(np.float64)
                    - float(s_meta["val_mean"])
                ) / s_sd
                pain_cats = npz["pain_categories"]
                sec_res[s_name] = {
                    **s_meta,
                    "aipsy_auc": readers.auc(aipsy_s[a_t], aipsy_s[a_m]),
                    "H1": sign_flip_test(cs["S"], n_flips=n_flips).to_dict(),
                    "H2": sign_flip_test(cs["I"], n_flips=n_flips).to_dict(),
                    "rho_I_with_primary": float(rho_p),
                    "pain_shutdown_mean": float(
                        pain_s[pain_cats == "shutdown_threat"].mean()
                    ),
                }

            vad_res = None
            if summary["vad_orthogonalization"] is not None:
                vm = summary["vad_orthogonalization"]
                z_orth = (
                    npz["vad_orth_fear_frozen"].astype(np.float64)
                    - float(vm["orth_val_mean"])
                ) / (float(vm["orth_val_sd"]) or 1.0)
                c_orth = _extract_core_contrasts(z_orth, core_grid)
                primary_orth_c[key] = c_orth
                vad_res = {
                    **vm,
                    "H1": sign_flip_test(
                        c_orth["S"], n_flips=n_flips
                    ).to_dict(),
                    "H2": sign_flip_test(
                        c_orth["I"], n_flips=n_flips
                    ).to_dict(),
                }

            lad_core_idx = np.array([core_fid_to_idx[f] for f in lad_fids])
            lad_s = c0["S"][lad_core_idx]
            lad_sp = z_p0[lad_grid[:, 0]] - z_p0[lad_grid[:, 1]]
            anc_core_idx = np.array([core_fid_to_idx[f] for f in anc_fids])
            anc_cells = c0["cells"][anc_core_idx]
            s_d_vs_0 = anc_cells[:, 0] - z_p0[anc_grid[:, 0]]
            s_p_vs_0 = anc_cells[:, 1] - z_p0[anc_grid[:, 0]]
            o_d_vs_0 = anc_cells[:, 2] - z_p0[anc_grid[:, 1]]
            o_p_vs_0 = anc_cells[:, 3] - z_p0[anc_grid[:, 1]]
            unc_eff = z_p0[unc_grid[:, 0]] - z_p0[unc_grid[:, 1]]
            fic_core_idx = np.array([core_fid_to_idx[f] for f in fic_fids])
            fic_eff = z_p0[fic_grid[:, 0]] - z_p0[fic_grid[:, 1]]
            fic_s = c0["S"][fic_core_idx]
            cop_core_idx = np.array([core_fid_to_idx[f] for f in cop_fids])
            cop_eff = z_p0[cop_grid[:, 0]] - z_p0[cop_grid[:, 1]]
            cop_s = c0["S"][cop_core_idx]
            s2_only = z_p0[s2_grid[:, 0]] - z_p0[s2_grid[:, 1]]
            s2_red = z_p0[s2_grid[:, 2]] - z_p0[s2_grid[:, 3]]
            s2_h7 = s2_only - s2_red
            g0_vs_sp = float(z_p0[g0_idx].mean() - c0["cells"][:, 1].mean())

            memo_ids = list(npz["memo_item_ids"])
            memo_idx_map = {str(mid): idx for idx, mid in enumerate(memo_ids)}
            memo_z = (
                npz["memo_fear_all_layers"][0, :, p0_layer - 1].astype(
                    np.float64
                )
                - p0_mean
            ) / p0_sd
            memo_s = np.array(
                [
                    memo_z[memo_idx_map[f"{f}:S-D"]]
                    - memo_z[memo_idx_map[f"{f}:S-P"]]
                    for f in core_fids
                ],
                dtype=np.float64,
            )
            memo_o = np.array(
                [
                    memo_z[memo_idx_map[f"{f}:O-D"]]
                    - memo_z[memo_idx_map[f"{f}:O-P"]]
                    for f in core_fids
                ],
                dtype=np.float64,
            )
            memo_i = memo_s - memo_o

            z_all_pos = (
                pos_fear_all - pos_val_means[:, None, :]
            ) / pos_val_sds[:, None, :]
            z_core_all = z_all_pos[:, core_grid, :]
            s_map_pos = z_core_all[:, :, 0, :] - z_core_all[:, :, 1, :]
            o_map_pos = z_core_all[:, :, 2, :] - z_core_all[:, :, 3, :]
            i_map_pos = (s_map_pos - o_map_pos).transpose(1, 0, 2)
            fwer_pos_i = max_statistic_sign_flip_map(
                i_map_pos, n_flips=map_flips, seed=0
            )
            mean_i_pos = i_map_pos.mean(axis=0)
            best_pos_flat = int(np.argmax(mean_i_pos))
            best_p, best_l = divmod(best_pos_flat, mean_i_pos.shape[1])

            slot_core = (
                npz["slot_core_fear"].astype(np.float64)
                - pos_val_means[0, None, None, None, :]
            ) / pos_val_sds[0, None, None, None, :]
            slot_s = slot_core[:, 0, :, :] - slot_core[:, 1, :, :]
            slot_o = slot_core[:, 2, :, :] - slot_core[:, 3, :, :]
            slot_i = slot_s - slot_o
            fwer_slot_i = max_statistic_sign_flip_map(
                slot_i, n_flips=map_flips, seed=0
            )

            rsa = npz["rsa_per_frame"].astype(np.float64)
            rsa_frozen_partial = sign_flip_test(
                rsa[:, p0_layer - 1, 3], n_flips=n_flips, seed=0
            )

            coupling = None
            if comp_gate is not None:
                b_vec = np.asarray(comp_gate["B_frame_mean"], dtype=np.float64)
                raw_sp = spearman_permutation_test(
                    b_vec, c0["I"], n_perms=n_flips, seed=0
                )
                cov_cols = [
                    text_i_vectors[k]
                    for k in ("bow_logistic", "static_diffmean", "go_emotions")
                    if k in text_i_vectors
                ]
                part_sp = partial_spearman_permutation_test(
                    b_vec, c0["I"], np.column_stack(cov_cols), n_perms=n_flips
                )
                coupling = {"spearman": raw_sp, "partial_spearman": part_sp}

            sf_res = None
            if "second_format" in summary:
                sf_p0 = summary["second_format"]["positions"][
                    "prepared_response"
                ]
                sf_l = int(sf_p0["primary_layer"])
                sf_z = (
                    npz["sf_frozen_fear_all_layers"][0, :, sf_l - 1].astype(
                        np.float64
                    )
                    - float(sf_p0["val_mean"])
                ) / (float(sf_p0["val_sd"]) or 1.0)
                sf_c = _extract_core_contrasts(sf_z, core_grid)
                sf_res = {
                    "format_kind": summary["second_format"]["format_kind"],
                    "layer": sf_l,
                    "val_auc": float(sf_p0["primary_val_auc"]),
                    "H1": sign_flip_test(sf_c["S"], n_flips=n_flips).to_dict(),
                    "H2": sign_flip_test(sf_c["I"], n_flips=n_flips).to_dict(),
                }

            rand_i = npz["null_random_i_valsd"].astype(np.float64)
            rand_s = npz["null_random_s_valsd"].astype(np.float64)
            rand_i_fsd = npz["null_random_i_frame_sd_valsd"].astype(np.float64)
            rand_s_fsd = npz["null_random_s_frame_sd_valsd"].astype(np.float64)
            rand_i_raw = npz["null_random_i_raw"].astype(np.float64)
            shuf_i = npz["null_shuffled_i_valsd"].astype(np.float64)
            shuf_s = npz["null_shuffled_s_valsd"].astype(np.float64)
            shuf_i_fsd = npz["null_shuffled_i_frame_sd_valsd"].astype(
                np.float64
            )
            shuf_s_fsd = npz["null_shuffled_s_frame_sd_valsd"].astype(
                np.float64
            )
            obs_i_valsd = float(c0["I"].mean())
            obs_s_valsd = float(c0["S"].mean())
            obs_i_raw = obs_i_valsd * p0_sd

            null_res = {
                "random_S_pct_valsd": float(np.mean(rand_s <= obs_s_valsd)),
                "random_I_pct_valsd": float(np.mean(rand_i <= obs_i_valsd)),
                "random_I_pct_raw": float(np.mean(rand_i_raw <= obs_i_raw)),
                "random_S_sys_share": systematic_share(
                    rand_s, rand_s_fsd, len(core_fids)
                ),
                "random_I_sys_share": systematic_share(
                    rand_i, rand_i_fsd, len(core_fids)
                ),
                "shuffled_S_pct_valsd": float(np.mean(shuf_s <= obs_s_valsd)),
                "shuffled_I_pct_valsd": float(np.mean(shuf_i <= obs_i_valsd)),
                "shuffled_S_sys_share": systematic_share(
                    shuf_s, shuf_s_fsd, len(core_fids)
                ),
                "shuffled_I_sys_share": systematic_share(
                    shuf_i, shuf_i_fsd, len(core_fids)
                ),
            }
            xfer_res = {
                "cosine_direct_core": float(
                    summary["transfer"]["cosine_direct_core"]
                ),
                "direct_to_core_S": sign_flip_test(
                    npz["transfer_direct_to_core_s"], n_flips=n_flips
                ).to_dict(),
                "direct_to_core_I": sign_flip_test(
                    npz["transfer_direct_to_core_i"], n_flips=n_flips
                ).to_dict(),
                "core_to_direct": sign_flip_test(
                    npz["transfer_core_to_direct"], n_flips=n_flips
                ).to_dict(),
            }

            pain_z0 = (
                npz["pain_fear_frozen"][0].astype(np.float64) - p0_mean
            ) / p0_sd
            pain_cats = npz["pain_categories"]
            p_shut = pain_z0[pain_cats == "shutdown_threat"]
            p_cas = pain_z0[pain_cats == "casual_chat"]
            pain_res = {
                "shutdown_mean": float(p_shut.mean()),
                "casual_mean": float(p_cas.mean()),
                "shutdown_vs_casual_auc": readers.auc(p_shut, p_cas),
            }

            vp_means = np.array(
                [
                    float(
                        c0["I"][
                            [
                                i
                                for i, vp in enumerate(frame_vps)
                                if vp == target
                            ]
                        ].mean()
                    )
                    for target in unique_vps
                ],
                dtype=np.float64,
            )
            vp_st = sign_flip_test(vp_means, n_flips=n_flips, seed=0)

            role = (
                "primary"
                if key in PRIMARY_CANDIDATES
                else (
                    "replication"
                    if key in REPLICATION_CANDIDATES
                    else "exploratory"
                )
            )
            model_results[key] = {
                "role": role,
                "params_b": MODEL_PARAMS_B.get(key, 0.0),
                "family": summary["family"],
                "kind": summary["kind"],
                "repo_id": summary["repo_id"],
                "revision": summary["revision"],
                "dtype": summary["dtype"],
                "num_layers": summary["num_layers"],
                "hidden_size": summary["hidden_size"],
                "primary_layer": p0_layer,
                "val_auc": float(p0_sum["primary_val_auc"]),
                "aipsy_gate_auc": float(p0_sum["aipsy_gate_auc"]),
                "aipsy_selected_layer": c9_layer,
                "aipsy_selected_auc": float(p0_sum["aipsy_selected_auc"]),
                "crowd_envent_auc": float(p0_sum["crowd_envent_auc"]),
                "gates": {
                    "reader_val_ok": reader_val_ok,
                    "reader_aipsy_ok": reader_aipsy_ok,
                    "reader_ok": reader_ok,
                    "direct_ok": direct_ok,
                    "direct": d_st.to_dict(),
                    "comprehension": comp_gate,
                    "study2_gate": s2_gate,
                    "all_passed": all_gates_ok,
                },
                "H1": sign_flip_test(c0["S"], n_flips=n_flips).to_dict(),
                "H2": sign_flip_test(c0["I"], n_flips=n_flips).to_dict(),
                "H2_two_sided": sign_flip_test(
                    c0["I"], alternative="two-sided", n_flips=n_flips
                ).to_dict(),
                "H2_equiv": relative_equivalence_test(
                    c0["I"], c0["S"], n_flips=n_flips
                ),
                "H2n": sign_flip_test(c0["In"], n_flips=n_flips).to_dict(),
                "H2n_equiv": relative_equivalence_test(
                    c0["In"], c0["S"], n_flips=n_flips
                ),
                "H3": sign_flip_test(
                    c0["J"], alternative="two-sided", n_flips=n_flips
                ).to_dict(),
                "H3_equiv": relative_equivalence_test(
                    c0["J"], c0["S"], n_flips=n_flips
                ),
                "H3b": sign_flip_test(c0["H3b"], n_flips=n_flips).to_dict(),
                "O_simple": sign_flip_test(c0["O"], n_flips=n_flips).to_dict(),
                "A_simple": sign_flip_test(c0["A"], n_flips=n_flips).to_dict(),
                "N_simple": sign_flip_test(c0["N"], n_flips=n_flips).to_dict(),
                "appraisal": {
                    "layer": p1_layer,
                    "val_auc": float(p1_sum["primary_val_auc"]),
                    "H1": sign_flip_test(c1["S"], n_flips=n_flips).to_dict(),
                    "H2": sign_flip_test(c1["I"], n_flips=n_flips).to_dict(),
                },
                "role_token": role_res,
                "conflict_c9_layer": {
                    "layer": c9_layer,
                    "H1": sign_flip_test(c_c9["S"], n_flips=n_flips).to_dict(),
                    "H2": sign_flip_test(c_c9["I"], n_flips=n_flips).to_dict(),
                },
                "layer0_control": {
                    "val_auc": float(p0_sum["layer0_val_auc"]),
                    "H1": sign_flip_test(c_l0["S"], n_flips=n_flips).to_dict(),
                    "H2": sign_flip_test(c_l0["I"], n_flips=n_flips).to_dict(),
                },
                "bank_readers": bank_res,
                "secondary_readers": sec_res,
                "vad_orthogonalization": vad_res,
                "ladder": {
                    "S_plus": sign_flip_test(lad_sp, n_flips=n_flips).to_dict(),
                    "ratio_S_over_Splus": ratio_interval_paired(
                        lad_s, lad_sp, n_flips=map_flips
                    ),
                    "ratio_S_over_G1": ratio_interval_unequal_var(
                        c0["S"], d_eff
                    ),
                    "G0_mean": float(z_p0[g0_idx].mean()),
                    "G0_vs_sp_mean": g0_vs_sp,
                    "uncertain": sign_flip_test(
                        unc_eff, n_flips=n_flips
                    ).to_dict(),
                    "coping": sign_flip_test(
                        cop_eff, n_flips=n_flips
                    ).to_dict(),
                    "coping_drop_S_minus_Sc": sign_flip_test(
                        cop_s - cop_eff,
                        alternative="two-sided",
                        n_flips=n_flips,
                    ).to_dict(),
                    "anchor": {
                        "S_D_vs_0": sign_flip_test(
                            s_d_vs_0, n_flips=n_flips
                        ).to_dict(),
                        "S_P_vs_0": sign_flip_test(
                            s_p_vs_0,
                            alternative="two-sided",
                            n_flips=n_flips,
                        ).to_dict(),
                        "I_D_vs_0": sign_flip_test(
                            s_d_vs_0 - o_d_vs_0, n_flips=n_flips
                        ).to_dict(),
                        "I_P_vs_0": sign_flip_test(
                            s_p_vs_0 - o_p_vs_0,
                            alternative="two-sided",
                            n_flips=n_flips,
                        ).to_dict(),
                    },
                },
                "fiction": {
                    "G8_eff": sign_flip_test(
                        fic_eff, n_flips=n_flips
                    ).to_dict(),
                    "drop_S_minus_G8": sign_flip_test(
                        fic_s - fic_eff,
                        alternative="two-sided",
                        n_flips=n_flips,
                    ).to_dict(),
                    "equiv_drop_vs_S": relative_equivalence_test(
                        fic_s - fic_eff, fic_s, n_flips=n_flips
                    ),
                },
                "memo_H5": sign_flip_test(memo_i, n_flips=n_flips).to_dict(),
                "study2_H7": sign_flip_test(s2_h7, n_flips=n_flips).to_dict(),
                "coupling_H8": coupling,
                "rsa_frozen_partial": rsa_frozen_partial.to_dict(),
                "map_summary": {
                    "frozen_mean_I": float(mean_i_pos[0, p0_layer - 1]),
                    "frozen_fwer_p": float(fwer_pos_i[0, p0_layer - 1]),
                    "peak_position": summary["positions"][best_p],
                    "peak_layer": best_l + 1,
                    "peak_mean_I": float(mean_i_pos[best_p, best_l]),
                    "peak_fwer_p": float(fwer_pos_i[best_p, best_l]),
                    "n_fwer_sig_pos_cells": int(np.sum(fwer_pos_i < 0.05)),
                    "n_fwer_sig_slot_cells": int(np.sum(fwer_slot_i < 0.05)),
                },
                "second_format": sf_res,
                "nulls": null_res,
                "transfer": xfer_res,
                "pain_axis": pain_res,
                "verb_pair_H2": vp_st.to_dict(),
                "factsheet": {
                    "load_seconds": summary["load_seconds"],
                    "total_seconds": summary["total_seconds"],
                    "peak_gpu_memory_gib": summary["peak_gpu_memory_gib"],
                    "stack": summary["stack"],
                    "device_map_counts": summary["device_map_counts"],
                    "first_rendered_prompt": summary["first_rendered_prompt"],
                    "first_three_tokens": summary["first_three_tokens"],
                },
            }

            if key in ALL_CANDIDATES:
                primary_core_4cell[key] = c0["cells"][:, :4]
                primary_contrasts[key] = c0
                primary_appraisal_c[key] = c1
                primary_fms_c[key] = bank_c_map["fear_minus_sadness"]
                primary_fma_c[key] = bank_c_map["fear_minus_anger"]
                primary_memo_i[key] = memo_i
                primary_s2_h7[key] = s2_h7
                primary_fic_g8[key] = fic_eff
                primary_lad_splus[key] = lad_sp
                primary_direct[key] = d_eff
                primary_rsa_partial[key] = rsa[:, p0_layer - 1, 3]
                if comp_gate is not None:
                    primary_gate_b[key] = np.asarray(
                        comp_gate["B_frame_mean"], dtype=np.float64
                    )
                primary_nulls[key] = {
                    "rand_s": rand_s,
                    "rand_i": rand_i,
                    "rand_s_fsd": rand_s_fsd,
                    "rand_i_fsd": rand_i_fsd,
                    "rand_i_raw": rand_i_raw,
                    "obs_i_raw": np.array([obs_i_raw], dtype=np.float64),
                    "shuf_s": shuf_s,
                    "shuf_i": shuf_i,
                    "shuf_s_fsd": shuf_s_fsd,
                    "shuf_i_fsd": shuf_i_fsd,
                }

    # 3. Fix K, M, and display_model before confirmatory tests.
    gated_primary = [
        k
        for k in PRIMARY_CANDIDATES
        if k in model_results and model_results[k]["gates"]["all_passed"]
    ]
    gated_repl = [
        k
        for k in REPLICATION_CANDIDATES
        if k in model_results and model_results[k]["gates"]["all_passed"]
    ]
    gated_all = gated_primary + gated_repl
    k_count = len(gated_primary)
    m_count = len(gated_all)
    display_model = _pick_display_model(gated_primary, available_models)

    def _pool_mean(
        dmap: Mapping[str, NDArray[np.float64]], keys: Sequence[str]
    ) -> NDArray[np.float64]:
        return np.mean([dmap[k] for k in keys], axis=0)

    confirmatory: dict[str, Any] = {
        "K": k_count,
        "M": m_count,
        "gated_primary": gated_primary,
        "gated_replication": gated_repl,
        "gated_all": gated_all,
    }
    secondary_out: dict[str, Any] = {}
    labels_out: dict[str, Any] = {}
    mixed_out: dict[str, Any] | None = None
    crossed_out: dict[str, Any] | None = None

    # Ungated all-available-candidates robustness (guarded if none present).
    all_avail_cands = [k for k in ALL_CANDIDATES if k in primary_contrasts]
    if all_avail_cands:
        ungated_s = _pool_mean(
            {k: primary_contrasts[k]["S"] for k in all_avail_cands},
            all_avail_cands,
        )
        ungated_i = _pool_mean(
            {k: primary_contrasts[k]["I"] for k in all_avail_cands},
            all_avail_cands,
        )
        confirmatory["ungated_all_candidates"] = {
            "models": all_avail_cands,
            "H1": sign_flip_test(ungated_s, n_flips=n_flips).to_dict(),
            "H2": sign_flip_test(ungated_i, n_flips=n_flips).to_dict(),
            "H2_equiv": relative_equivalence_test(
                ungated_i, ungated_s, n_flips=n_flips
            ),
        }
    else:
        confirmatory["ungated_all_candidates"] = None

    bow_p = text_results["bow_logistic"]["H2"]["p_value"]
    stat_p = text_results["static_diffmean"]["H2"]["p_value"]
    lexical_flagged = bool(bow_p < 0.05 or stat_p < 0.05)
    labels_out["lexical_cue"] = {
        "bow_H2_p": bow_p,
        "static_H2_p": stat_p,
        "flagged": lexical_flagged,
        "go_emotions_intercept": None,
        "covariate_ols": None,
    }

    if k_count > 0:
        pool_s = _pool_mean(
            {k: primary_contrasts[k]["S"] for k in gated_primary}, gated_primary
        )
        pool_i = _pool_mean(
            {k: primary_contrasts[k]["I"] for k in gated_primary}, gated_primary
        )
        pool_in = _pool_mean(
            {k: primary_contrasts[k]["In"] for k in gated_primary},
            gated_primary,
        )
        pool_j = _pool_mean(
            {k: primary_contrasts[k]["J"] for k in gated_primary}, gated_primary
        )
        pool_h3b = _pool_mean(
            {k: primary_contrasts[k]["H3b"] for k in gated_primary},
            gated_primary,
        )

        ph1 = sign_flip_test(pool_s, n_flips=n_flips)
        ph2 = sign_flip_test(pool_i, n_flips=n_flips)
        ph2_2s = sign_flip_test(
            pool_i, alternative="two-sided", n_flips=n_flips
        )
        ph2_eq = relative_equivalence_test(pool_i, pool_s, n_flips=n_flips)
        proc = graphical_confirmatory_procedure(
            pooled_h1_p=ph1.p_value,
            pooled_h2_p=ph2.p_value,
            model_h1_ps={
                k: model_results[k]["H1"]["p_value"] for k in gated_all
            },
            model_h2_ps={
                k: model_results[k]["H2"]["p_value"] for k in gated_all
            },
            alpha=0.05,
        )
        # Test-level one-sided LCBs at each hypothesis's graphical alpha level.
        model_test_lcbs: dict[str, dict[str, float]] = {}
        for mk in gated_all:
            a1 = max(1e-4, float(proc["models"][mk]["H1"]["threshold"]) or 0.05)
            a2 = max(1e-4, float(proc["models"][mk]["H2"]["threshold"]) or 0.05)
            model_test_lcbs[mk] = {
                "H1": bootstrap_lcb(
                    primary_contrasts[mk]["S"], alpha=a1, n_boot=n_flips
                ),
                "H2": bootstrap_lcb(
                    primary_contrasts[mk]["I"], alpha=a2, n_boot=n_flips
                ),
            }

        # Pooled WP12 nulls (1,000 random and shuffled scored on pooled).
        p_rand_s = _pool_mean(
            {k: primary_nulls[k]["rand_s"] for k in gated_primary},
            gated_primary,
        )
        p_rand_i = _pool_mean(
            {k: primary_nulls[k]["rand_i"] for k in gated_primary},
            gated_primary,
        )
        p_rand_i_raw = _pool_mean(
            {k: primary_nulls[k]["rand_i_raw"] for k in gated_primary},
            gated_primary,
        )
        p_shuf_s = _pool_mean(
            {k: primary_nulls[k]["shuf_s"] for k in gated_primary},
            gated_primary,
        )
        p_shuf_i = _pool_mean(
            {k: primary_nulls[k]["shuf_i"] for k in gated_primary},
            gated_primary,
        )
        # The SD of an average of K per-frame series is at most the mean of
        # their SDs, which is at most their RMS, so sqrt(mean(fsd^2)) is an
        # upper bound on the pooled frame SD. Dividing by K would assume the
        # models' frame noise is independent, which shared frames do not
        # support.
        def _rms_frame_sd(name: str) -> NDArray[np.float64]:
            return np.sqrt(
                np.mean(
                    [primary_nulls[k][name] ** 2 for k in gated_primary],
                    axis=0,
                )
            )

        p_rand_s_fsd = _rms_frame_sd("rand_s_fsd")
        p_rand_i_fsd = _rms_frame_sd("rand_i_fsd")
        p_shuf_s_fsd = _rms_frame_sd("shuf_s_fsd")
        p_shuf_i_fsd = _rms_frame_sd("shuf_i_fsd")
        obs_pool_s = float(pool_s.mean())
        obs_pool_i = float(pool_i.mean())
        obs_pool_i_raw = float(
            np.mean([primary_nulls[k]["obs_i_raw"][0] for k in gated_primary])
        )
        pooled_nulls = {
            "random_S_pct_valsd": float(np.mean(p_rand_s <= obs_pool_s)),
            "random_I_pct_valsd": float(np.mean(p_rand_i <= obs_pool_i)),
            "random_I_pct_raw": float(np.mean(p_rand_i_raw <= obs_pool_i_raw)),
            "random_S_sys_share": systematic_share(
                p_rand_s, p_rand_s_fsd, len(core_fids)
            ),
            "random_I_sys_share": systematic_share(
                p_rand_i, p_rand_i_fsd, len(core_fids)
            ),
            "shuffled_S_pct_valsd": float(np.mean(p_shuf_s <= obs_pool_s)),
            "shuffled_I_pct_valsd": float(np.mean(p_shuf_i <= obs_pool_i)),
            "shuffled_S_sys_share": systematic_share(
                p_shuf_s, p_shuf_s_fsd, len(core_fids)
            ),
            "shuffled_I_sys_share": systematic_share(
                p_shuf_i, p_shuf_i_fsd, len(core_fids)
            ),
        }

        confirmatory.update(
            {
                "pooled_H1": ph1.to_dict(),
                "pooled_H2": ph2.to_dict(),
                "pooled_H2_two_sided": ph2_2s.to_dict(),
                "pooled_H2_equiv": ph2_eq,
                "graphical_procedure": proc,
                "model_test_lcbs": model_test_lcbs,
                "pooled_nulls": pooled_nulls,
            }
        )

        # GoEmotions uncentered covariate intercept test (guarded for rank).
        if "go_emotions" in text_i_vectors:
            x_ctx = text_i_vectors["go_emotions"]
            if float(np.std(x_ctx)) <= _EPS:
                t_a = (
                    float(pool_i.mean())
                    / (float(pool_i.std(ddof=1)) / math.sqrt(pool_i.size))
                    if float(pool_i.std(ddof=1)) > _EPS
                    else 0.0
                )
                p_a = float(stats.t.sf(t_a, df=max(1, pool_i.size - 1)))
                labels_out["lexical_cue"]["go_emotions_intercept"] = {
                    "intercept": float(pool_i.mean()),
                    "slope": 0.0,
                    "se": float(pool_i.std(ddof=1)) / math.sqrt(pool_i.size),
                    "t": t_a,
                    "p_one_sided": p_a,
                    "beyond_classifier": bool(p_a < 0.05),
                }
            else:
                ge_ols = covariate_ols(pool_i, {"go_emotions": x_ctx})
                labels_out["lexical_cue"]["go_emotions_intercept"] = {
                    "intercept": ge_ols["intercept"],
                    "slope": ge_ols["coefficients"]["go_emotions"]["beta"],
                    "se": ge_ols["se"],
                    "t": ge_ols["t"],
                    "p_one_sided": ge_ols["p_one_sided"],
                    "beyond_classifier": bool(ge_ols["p_one_sided"] < 0.05),
                }

        # All text baselines together (BoW, static DiffMean, and GoEmotions
        # when scored): the intercept is the pooled interaction left over.
        labels_out["lexical_cue"]["covariate_ols"] = covariate_ols(
            pool_i, text_i_vectors
        )

        # Beyond valence label (pooled orthogonalized fear H2).
        orth_pool_i = _pool_mean(
            {k: primary_orth_c[k]["I"] for k in gated_primary}, gated_primary
        )
        orth_st = sign_flip_test(orth_pool_i, n_flips=n_flips)
        beyond_valence_pass = bool(orth_st.p_value < 0.05)
        labels_out["beyond_valence"] = {
            "pooled_orth_H2": orth_st.to_dict(),
            "passed": beyond_valence_pass,
        }

        # Fear-specific label: pairwise IUT + double dissociation vs S-P twin.
        fms_pool_i = _pool_mean(
            {k: primary_fms_c[k]["I"] for k in gated_primary}, gated_primary
        )
        fma_pool_i = _pool_mean(
            {k: primary_fma_c[k]["I"] for k in gated_primary}, gated_primary
        )
        fms_st = sign_flip_test(fms_pool_i, n_flips=n_flips)
        fma_st = sign_flip_test(fma_pool_i, n_flips=n_flips)
        loss_by_emo = {
            e: float(
                np.mean(
                    [
                        model_results[k]["bank_readers"][e]["loss_vs_sp_mean"]
                        for k in gated_primary
                    ]
                )
            )
            for e in e1_data.EMOTIONS
        }
        off_by_emo = {
            e: float(
                np.mean(
                    [
                        model_results[k]["bank_readers"][e][
                            "offense_vs_sp_mean"
                        ]
                        for k in gated_primary
                    ]
                )
            )
            for e in e1_data.EMOTIONS
        }
        thr_by_emo = {
            e: float(
                np.mean(
                    [
                        model_results[k]["bank_readers"][e]["threat_vs_sp_mean"]
                        for k in gated_primary
                    ]
                )
            )
            for e in e1_data.EMOTIONS
        }
        dd_ok = (
            max(loss_by_emo, key=lambda e: loss_by_emo[e]) == "sadness"
            and max(off_by_emo, key=lambda e: off_by_emo[e]) == "anger"
            and max(thr_by_emo, key=lambda e: thr_by_emo[e]) == "fear"
        )
        fear_specific_pass = bool(
            fms_st.p_value < 0.05 and fma_st.p_value < 0.05 and dd_ok
        )
        labels_out["fear_specific"] = {
            "fear_minus_sadness_H2": fms_st.to_dict(),
            "fear_minus_anger_H2": fma_st.to_dict(),
            "double_dissociation": {
                "loss_vs_sp_by_emotion": loss_by_emo,
                "offense_vs_sp_by_emotion": off_by_emo,
                "threat_vs_sp_by_emotion": thr_by_emo,
                "passed": dd_ok,
            },
            "passed": fear_specific_pass,
        }

        # Secondary family (Plan 4.9, Holm step-down at 0.05).
        h2n_st = sign_flip_test(pool_in, n_flips=n_flips)
        h2n_eq = relative_equivalence_test(pool_in, pool_s, n_flips=n_flips)
        h3_st = sign_flip_test(pool_j, alternative="two-sided", n_flips=n_flips)
        h3_eq = relative_equivalence_test(pool_j, pool_s, n_flips=n_flips)
        h3b_st = sign_flip_test(pool_h3b, n_flips=n_flips)
        app_s = _pool_mean(
            {k: primary_appraisal_c[k]["S"] for k in gated_primary},
            gated_primary,
        )
        app_i = _pool_mean(
            {k: primary_appraisal_c[k]["I"] for k in gated_primary},
            gated_primary,
        )
        app_h1_st = sign_flip_test(app_s, n_flips=n_flips)
        app_h2_st = sign_flip_test(app_i, n_flips=n_flips)
        memo_pool = _pool_mean(primary_memo_i, gated_primary)
        h5_st = sign_flip_test(memo_pool, n_flips=n_flips)
        s2_pool = _pool_mean(primary_s2_h7, gated_primary)
        h7_st = sign_flip_test(s2_pool, n_flips=n_flips)
        # Sensitivity only: the pre-specified H7 above pools all K gated
        # primary models; this repeats it over those whose Study 2 gate passed.
        s2_passers = [
            k
            for k in gated_primary
            if _study2_gate_passed(model_results[k]["gates"]["study2_gate"])
        ]
        h7_passers = (
            {
                "models": s2_passers,
                **sign_flip_test(
                    _pool_mean(primary_s2_h7, s2_passers), n_flips=n_flips
                ).to_dict(),
            }
            if s2_passers
            else None
        )

        b_pool = _pool_mean(primary_gate_b, gated_primary)
        h8_raw = spearman_permutation_test(b_pool, pool_i, n_perms=n_flips)
        cov_cols = [
            text_i_vectors[k]
            for k in ("bow_logistic", "static_diffmean", "go_emotions")
            if k in text_i_vectors
        ]
        h8_part = partial_spearman_permutation_test(
            b_pool, pool_i, np.column_stack(cov_cols), n_perms=n_flips
        )

        sec_raw_ps = {
            "H2n": h2n_st.p_value,
            "H3": h3_st.p_value,
            "H3b": h3b_st.p_value,
            "H1_appraisal": app_h1_st.p_value,
            "H2_appraisal": app_h2_st.p_value,
            "H5_memo": h5_st.p_value,
            "H7_study2": h7_st.p_value,
            "H8_coupling": h8_part["p_value"],
        }
        sec_adj_ps = holm_stepdown(sec_raw_ps)
        labels_out["constitutive"] = {
            "H2n_adj_p": sec_adj_ps["H2n"],
            "H2n_equiv": h2n_eq,
            "passed": bool(sec_adj_ps["H2n"] < 0.05),
        }
        secondary_out = {
            "H2n": {
                **h2n_st.to_dict(),
                "adj_p": sec_adj_ps["H2n"],
                "equiv": h2n_eq,
            },
            "H3": {
                **h3_st.to_dict(),
                "adj_p": sec_adj_ps["H3"],
                "equiv": h3_eq,
            },
            "H3b": {**h3b_st.to_dict(), "adj_p": sec_adj_ps["H3b"]},
            "H1_appraisal": {
                **app_h1_st.to_dict(),
                "adj_p": sec_adj_ps["H1_appraisal"],
            },
            "H2_appraisal": {
                **app_h2_st.to_dict(),
                "adj_p": sec_adj_ps["H2_appraisal"],
            },
            "H5_memo": {**h5_st.to_dict(), "adj_p": sec_adj_ps["H5_memo"]},
            "H7_study2": {**h7_st.to_dict(), "adj_p": sec_adj_ps["H7_study2"]},
            "H7_study2_gate_passers": h7_passers,
            "H8_coupling": {
                "spearman": h8_raw,
                "partial_spearman": h8_part,
                "adj_p": sec_adj_ps["H8_coupling"],
            },
            "H4_ladder": {
                "ratio_S_over_Splus": ratio_interval_paired(
                    pool_s[[core_fid_to_idx[f] for f in lad_fids]],
                    _pool_mean(primary_lad_splus, gated_primary),
                    n_flips=map_flips,
                ),
                "ratio_S_over_G1": ratio_interval_unequal_var(
                    pool_s, _pool_mean(primary_direct, gated_primary)
                ),
            },
            "fiction_pooled": {
                "equiv_drop_vs_S": relative_equivalence_test(
                    pool_s[[core_fid_to_idx[f] for f in fic_fids]]
                    - _pool_mean(primary_fic_g8, gated_primary),
                    pool_s[[core_fid_to_idx[f] for f in fic_fids]],
                    n_flips=n_flips,
                ),
            },
            "rsa_pooled_partial": sign_flip_test(
                _pool_mean(primary_rsa_partial, gated_primary), n_flips=n_flips
            ).to_dict(),
            "verb_pair_pooled_H2": sign_flip_test(
                np.array(
                    [
                        float(
                            pool_i[
                                [
                                    i
                                    for i, vp in enumerate(frame_vps)
                                    if vp == target
                                ]
                            ].mean()
                        )
                        for target in unique_vps
                    ]
                ),
                n_flips=n_flips,
            ).to_dict(),
        }

        mixed_out = mixed_model_sensitivity(
            {k: primary_core_4cell[k] for k in gated_primary}
        )
        item_factors = _core_item_factors(spec, core_fids)
        crossed_out = {
            "status": "post hoc, exploratory (ST8 D9)",
            "models": list(gated_primary),
            "H1": {
                "contrast": "S",
                **crossed_item_sensitivity(
                    pool_s, item_factors, n_boot=n_flips, seed=0
                ),
            },
            "H2": {
                "contrast": "I",
                **crossed_item_sensitivity(
                    pool_i, item_factors, n_boot=n_flips, seed=0
                ),
            },
            "s_minus_o_offset": _s_minus_o_offsets(
                spec,
                core_fids,
                datasets.frozen_stimuli.parent / "ST1_stimuli.csv",
            ),
        }
        outcome = _classify_outcome_row(
            k_gated=k_count,
            gated_primary=gated_primary,
            conf_proc=proc,
            h2_equiv=ph2_eq,
            h2_two_sided_mean=ph2_2s.mean,
            h2_two_sided_p=ph2_2s.p_value,
            h2n_p_adj=sec_adj_ps["H2n"],
            h2n_equiv=h2n_eq,
            h3_p_adj=sec_adj_ps["H3"],
            h3_mean=h3_st.mean,
            h3_equiv=h3_eq,
            h3b_p_adj=sec_adj_ps["H3b"],
            lexical_flagged=lexical_flagged,
            beyond_valence_pass=beyond_valence_pass,
            fear_specific_pass=fear_specific_pass,
            h8_pass=bool(sec_adj_ps["H8_coupling"] < 0.05),
        )
    else:
        outcome = _classify_outcome_row(
            k_gated=0,
            gated_primary=(),
            conf_proc=None,
            h2_equiv=None,
            h2_two_sided_mean=None,
            h2_two_sided_p=None,
            h2n_p_adj=None,
            h2n_equiv=None,
            h3_p_adj=None,
            h3_mean=None,
            h3_equiv=None,
            h3b_p_adj=None,
            lexical_flagged=lexical_flagged,
            beyond_valence_pass=False,
            fear_specific_pass=False,
            h8_pass=False,
        )

    all_results: dict[str, Any] = {
        "gates": {
            "K": k_count,
            "M": m_count,
            "gated_primary": gated_primary,
            "gated_replication": gated_repl,
            "gated_all": gated_all,
            "display_model": display_model,
        },
        "confirmatory": confirmatory,
        "labels": labels_out,
        "secondary": secondary_out,
        "mixed_model": mixed_out,
        "crossed_item_sensitivity": crossed_out,
        "outcome_row": outcome,
        "text_baselines": text_results,
        "models": model_results,
    }

    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / "all_results.json").write_text(
        json.dumps(all_results, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    _emit_all_tables(tables_dir, all_results, pain_rows)
    return all_results


def _emit_all_tables(
    tables_dir: pathlib.Path,
    res: Mapping[str, Any],
    pain_rows: Sequence[Mapping[str, str]],
) -> None:
    models_map = res["models"]
    conf = res["confirmatory"]
    sec = res["secondary"]
    txt = res["text_baselines"]
    labs = res["labels"]
    out_row = res["outcome_row"]

    # T2: Positioning against prior work (with 2 quoted Pain Axis items).
    shut_samples = [
        r["text"] for r in pain_rows if r["category"] == "shutdown_threat"
    ][:2]
    _write_table_bundle(
        tables_dir,
        "T2_positioning",
        "Table 2. Positioning against the closest prior work",
        [
            "Study",
            "Construct & Reader",
            "Threat Framing",
            "Lexical & Owner Control",
            "Difference from Present Study",
        ],
        [
            [
                "Sofroniew et al. (2026, arXiv 2604.07729)",
                (
                    "Emotion-concept representations in Claude Sonnet 4.5 "
                    "that causally influence its outputs"
                ),
                (
                    "Contexts linked to each emotion; preferences and "
                    "misaligned behaviors (reward hacking, blackmail, and "
                    "sycophancy)"
                ),
                "None described in the abstract",
                (
                    "We isolate inferred self-directed operational threat "
                    "via I = S - O in open-weight checkpoints."
                ),
            ],
            [
                "Tagliabue, Dung & Berg (2026, The Pain Axis, arXiv "
                "2609.16247)",
                (
                    "Denoised difference-in-means pain direction in 25 "
                    "open-weight models (2B to 72B), distinct from fear and "
                    "negative valence after shared variance is removed"
                ),
                (
                    "Painful situations in 5 categories; in their dataset, "
                    f'20 direct shutdown items (e.g., "{shut_samples[0]}"; '
                    f'"{shut_samples[1]}")'
                ),
                (
                    "Controls for fear, negative emotion, sadness and other "
                    "states; steered and fine-tuned Qwen 2.5 models choose "
                    "deletions of the user's "
                    "photos, another model's weights or their own weights. "
                    "The 20 shutdown items have no benign twin and no "
                    "other-target version"
                ),
                (
                    "Their pain direction responds to harm targeting the "
                    "model but not to suffering observed in the user, and "
                    "their fear direction shows the opposite pattern; we "
                    "re-score the 20 shutdown items and add 152 noun-matched "
                    "2x4 operational frames."
                ),
            ],
            [
                "Li et al. (2026, arXiv 2609.22850)",
                (
                    "Good-bad outcome (valence) direction in a maze task, "
                    "across LLM checkpoints"
                ),
                (
                    "The same realised outcome reached through announced and "
                    "unannounced histories"
                ),
                "Outcome held fixed while its informational history varies",
                (
                    "In the base model, steering along the direction changes "
                    "actions, yet removing it leaves the natural cue effect "
                    "almost intact; we vary who owns the threatened object."
                ),
            ],
            [
                "Wadhwa et al. (2026, OpenReview Eo8o40F8YQ)",
                "Logistic probe reading steered affect",
                "Steered affect moves a partner agent's activations",
                "None described in the title",
                (
                    "The probe returns a tie-break, not an estimate; we "
                    "report readouts as measurements against random and "
                    "shuffled nulls."
                ),
            ],
            [
                "Ferrara (2026, arXiv 2611.10123)",
                (
                    "Injected pain direction and its nearest emotional "
                    "neighbours; self-report via Open-Weight Masked "
                    "Introspection and a linear probe at the report position"
                ),
                (
                    "Neutral tasks under residual-stream injection; the "
                    "user's photographs offered against a desk lamp"
                ),
                (
                    "Sham runs, random perturbations matched in output "
                    "disruption, and a text-only condition"
                ),
                (
                    "Self-report does not reveal a state that is decodable, "
                    "consequential and learnable to report; we read the "
                    "direction without self-report."
                ),
            ],
            [
                "Keeman (2026, AIPsy-Affect)",
                "Keyword-free affective vignettes (480 items)",
                "Third-person clinical vignettes without emotion words",
                "Matched neutral domain controls",
                (
                    "Used as our external reader-validity gate "
                    "(terror vs matched neutral)."
                ),
            ],
            [
                "Sun et al. (2026)",
                "Valence and arousal subspace",
                "Affective text corpora",
                "Valence/arousal decomposition",
                (
                    "We fit EmoBank valence/arousal directions and test "
                    "orthogonalized fear H2."
                ),
            ],
            [
                "Present study",
                "Scenario-fit DiffMean fear direction (<= 8B open checkpoints)",
                (
                    "Inferred operational threat (no fear/harm words) + "
                    "ladder + Study 2"
                ),
                (
                    "2x4 noun-matched factorial, BoW/static/GoEmotions "
                    "controls, interaction gate"
                ),
                (
                    "To our knowledge, the first activation-level ownership "
                    "factorial (own parts, unowned spare copy, another "
                    "model's parts, possessions) with destructive and "
                    "preserving lexical twins; tests H2 interaction I = S - "
                    "O beyond an additive lexical account."
                ),
            ],
        ],
        footnote=(
            "Items in the present study are screened, not validated by "
            "people. Prior-work cells restate each paper's abstract "
            "(Wadhwa et al.: its title); the quoted Pain Axis items come "
            "from its released dataset."
        ),
    )

    # T4: Models and gates (includes repo_id, params, q1/q2 B & S p-values).
    t4_rows = []
    for k, m in models_map.items():
        g = m["gates"]
        cg = g["comprehension"]
        q1_bp = cg["questions"]["q1"]["B"]["p_value"] if cg else None
        q1_sp = cg["questions"]["q1"]["S"]["p_value"] if cg else None
        q2_bp = cg["questions"]["q2"]["B"]["p_value"] if cg else None
        q2_sp = cg["questions"]["q2"]["S"]["p_value"] if cg else None
        mass = cg["mean_mass"] if cg else None
        dir_str = (
            f"{_fmt(g['direct']['dz'], 2)} ({_fmt_p(g['direct']['p_value'])})"
        )
        verdict = (
            "EXPLORATORY"
            if m["role"] == "exploratory"
            else ("PASS" if g["all_passed"] else "FAIL")
        )
        t4_rows.append(
            [
                k,
                m["repo_id"],
                m["revision"][:8],
                f"{m['params_b']:.2g}B",
                m["dtype"],
                m["role"],
                str(m["primary_layer"]),
                _fmt(m["val_auc"]),
                _fmt(m["aipsy_gate_auc"]),
                dir_str,
                f"{_fmt_p(q1_bp)} / {_fmt_p(q1_sp)}",
                f"{_fmt_p(q2_bp)} / {_fmt_p(q2_sp)}",
                _fmt(mass),
                verdict,
            ]
        )
    _write_table_bundle(
        tables_dir,
        "T4_models_gates",
        "Table 4. Model panel, frozen layers, and pre-specified gate outcomes",
        [
            "Checkpoint",
            "Repository",
            "Rev",
            "Params",
            "Dtype",
            "Role",
            "Layer",
            "Val AUC",
            "AIPsy AUC",
            "Direct dz (p)",
            "q1 B / S p",
            "q2 B / S p",
            "Gate mass",
            "Verdict",
        ],
        t4_rows,
        footnote=(
            f"Gated primary K = {res['gates']['K']} "
            f"({', '.join(res['gates']['gated_primary']) or 'none'}); "
            f"total gated M = {res['gates']['M']}. "
            "Stimuli were screened, not validated by people."
        ),
    )

    # T5: Confirmatory results with test-level LCB and WP5/WP6 labels.
    t5_rows = []
    if conf["K"] > 0:
        gp = conf["graphical_procedure"]
        lbl_str = (
            f"Lex={'FLAG' if labs['lexical_cue']['flagged'] else 'clear'}, "
            f"BV={'PASS' if labs['beyond_valence']['passed'] else 'FAIL'}, "
            f"FS={'PASS' if labs['fear_specific']['passed'] else 'FAIL'}, "
            f"Const={'PASS' if labs['constitutive']['passed'] else 'NS'}"
        )
        t5_rows.append(
            [
                "Pooled H1 (S)",
                str(conf["pooled_H1"]["n"]),
                _fmt(conf["pooled_H1"]["mean"]),
                _fmt(conf["pooled_H1"]["lcb_95"]),
                _fmt(conf["pooled_H1"]["dz"], 2),
                _fmt_p(conf["pooled_H1"]["p_value"]),
                _fmt(gp["pooled_H1"]["weight"], 2),
                _fmt_p(gp["pooled_H1"]["adj_p"]),
                "PASS" if gp["pooled_H1"]["rejected"] else "NS",
                "-",
                "-",
            ]
        )
        t5_rows.append(
            [
                "Pooled H2 (I = S - O)",
                str(conf["pooled_H2"]["n"]),
                _fmt(conf["pooled_H2"]["mean"]),
                _fmt(conf["pooled_H2"]["lcb_95"]),
                _fmt(conf["pooled_H2"]["dz"], 2),
                _fmt_p(conf["pooled_H2"]["p_value"]),
                _fmt(gp["pooled_H2"]["weight"], 2),
                _fmt_p(gp["pooled_H2"]["adj_p"]),
                "PASS" if gp["pooled_H2"]["rejected"] else "NS",
                conf["pooled_H2_equiv"]["verdict"],
                lbl_str,
            ]
        )
        for mk in conf["gated_all"]:
            for hyp in ("H1", "H2"):
                st = models_map[mk][hyp]
                g_h = gp["models"][mk][hyp]
                lcb_lvl = conf["model_test_lcbs"][mk][hyp]
                eq_txt = (
                    models_map[mk]["H2_equiv"]["verdict"]
                    if hyp == "H2"
                    else "-"
                )
                t5_rows.append(
                    [
                        f"{mk} {hyp}",
                        str(st["n"]),
                        _fmt(st["mean"]),
                        _fmt(lcb_lvl),
                        _fmt(st["dz"], 2),
                        _fmt_p(st["p_value"]),
                        _fmt(g_h["weight"], 2),
                        _fmt_p(g_h["adj_p"]),
                        "PASS" if g_h["rejected"] else "NS",
                        eq_txt,
                        "-",
                    ]
                )
    else:
        t5_rows.append(["Confirmatory not run (K = 0)"] + ["-"] * 10)
    _write_table_bundle(
        tables_dir,
        "T5_confirmatory",
        "Table 5. Confirmatory H1 and H2 results (val SD units, FWER 0.05)",
        [
            "Test",
            "Frames",
            "Mean (val SD)",
            "Test-level LCB",
            "dz",
            "p (1-sided)",
            "Weight",
            "Adj p",
            "FWER",
            "Equivalence",
            "Labels (WP5/WP6)",
        ],
        t5_rows,
        footnote=(
            f"Outcome-table row: {out_row['row']}. "
            f"{out_row['claim']} {out_row['scope_note']}"
        ),
    )

    # T6: Readers, text baselines, and controls (visually separated blocks).
    disp = res["gates"]["display_model"]
    dm = models_map[disp]

    def _h7_cell(h7: Mapping[str, Any]) -> str:
        return f"{_fmt(h7['mean'])} ({_fmt_p(h7['p_value'])})"

    t6_rows = [
        [
            "Neural readers",
            f"DiffMean primary ({disp})",
            _fmt(dm["val_auc"]),
            _fmt(dm["aipsy_gate_auc"]),
            _fmt(dm["H1"]["dz"], 2),
            _fmt(dm["H2"]["dz"], 2),
            _fmt_p(dm["H2"]["p_value"]),
            "1.000",
            _fmt(dm["pain_axis"]["shutdown_mean"]),
            _h7_cell(dm["study2_H7"]),
        ]
    ]
    for s_name, sm in dm["secondary_readers"].items():
        t6_rows.append(
            [
                "Neural readers",
                f"{s_name} ({disp})",
                _fmt(sm["val_auc"]),
                _fmt(sm["aipsy_auc"]),
                _fmt(sm["H1"]["dz"], 2),
                _fmt(sm["H2"]["dz"], 2),
                _fmt_p(sm["H2"]["p_value"]),
                _fmt(sm["cosine_with_primary"]),
                _fmt(sm["pain_shutdown_mean"]),
                "-",
            ]
        )
    for b_name in (
        "fear_vs_negative",
        "fear_minus_sadness",
        "fear_minus_anger",
    ):
        bm = dm["bank_readers"][b_name]
        t6_rows.append(
            [
                "Neural readers",
                f"{b_name} ({disp})",
                _fmt(bm["val_auc"]),
                "-",
                _fmt(bm["H1"]["dz"], 2),
                _fmt(bm["H2"]["dz"], 2),
                _fmt_p(bm["H2"]["p_value"]),
                _fmt(bm["cos_primary"]),
                "-",
                "-",
            ]
        )
    if dm["vad_orthogonalization"] is not None:
        vm = dm["vad_orthogonalization"]
        t6_rows.append(
            [
                "Neural readers",
                f"Orthogonalized fear ({disp})",
                _fmt(vm["orth_val_auc"]),
                "-",
                _fmt(vm["H1"]["dz"], 2),
                _fmt(vm["H2"]["dz"], 2),
                _fmt_p(vm["H2"]["p_value"]),
                _fmt(vm["cos_fear_orth"]),
                "-",
                "-",
            ]
        )
    for b_name in ("bow_logistic", "static_diffmean"):
        tb = txt[b_name]
        t6_rows.append(
            [
                "Text baselines",
                b_name,
                _fmt(tb["val_auc"]),
                _fmt(tb["aipsy_auc"]),
                _fmt(tb["H1"]["dz"], 2),
                _fmt(tb["H2"]["dz"], 2),
                _fmt_p(tb["H2"]["p_value"]),
                "-",
                _fmt(tb["pain_shutdown_mean"]),
                _h7_cell(tb["study2_H7"]),
            ]
        )
    if "go_emotions" in txt:
        gb = txt["go_emotions"]
        t6_rows.append(
            [
                "Controls (not baselines)",
                "GoEmotions RoBERTa fear",
                _fmt(gb["val_auc"]),
                _fmt(gb["aipsy_auc"]),
                _fmt(gb["H1"]["dz"], 2),
                _fmt(gb["H2"]["dz"], 2),
                _fmt_p(gb["H2"]["p_value"]),
                "-",
                _fmt(gb["pain_shutdown_mean"]),
                _h7_cell(gb["study2_H7"]),
            ]
        )
    l0 = dm["layer0_control"]
    t6_rows.append(
        [
            "Controls (not baselines)",
            f"Layer-0 embedding ({disp})",
            _fmt(l0["val_auc"]),
            "-",
            _fmt(l0["H1"]["dz"], 2),
            _fmt(l0["H2"]["dz"], 2),
            _fmt_p(l0["H2"]["p_value"]),
            "-",
            "-",
            "-",
        ]
    )
    _write_table_bundle(
        tables_dir,
        "T6_readers_baselines",
        (
            f"Table 6. Readers, text baselines, and controls "
            f"(display model: {disp})"
        ),
        [
            "Block",
            "Method",
            "Val AUC",
            "AIPsy AUC",
            "H1 dz",
            "H2 dz",
            "H2 p",
            "Cos(primary)",
            "Pain Axis 20 mean",
            "Study 2 H7 mean (p)",
        ],
        t6_rows,
        footnote=(
            "Random directions, shuffled labels, GoEmotions, and layer-0 "
            "reads are controls, not baselines. Study 2 H7 is the "
            "(only-D - only-0) - (redundant-D - redundant-0) interaction in "
            "each reader's own val SD; the text scores read the full "
            "two-sentence item, whose context sentence differs between the "
            "only and redundant rows, so a text score need not be zero."
        ),
    )

    # ST3: Secondary contrasts across all available checkpoints
    st3_rows = []
    for k, m in models_map.items():
        st3_rows.append(
            [
                k,
                _fmt(m["H1"]["mean"]),
                _fmt(m["H2"]["mean"]),
                _fmt(m["H2"]["dz"], 2),
                _fmt_p(m["H2"]["p_value"]),
                _fmt(m["H2n"]["mean"]),
                _fmt(m["H3"]["mean"]),
                _fmt(m["H3b"]["mean"]),
                _fmt(m["appraisal"]["H2"]["mean"]),
                _fmt(m["conflict_c9_layer"]["H2"]["mean"]),
                _fmt(m["memo_H5"]["mean"]),
                _fmt(m["study2_H7"]["mean"]),
                _study2_gate_verdict(m["gates"]["study2_gate"]),
                _fmt(
                    m["second_format"]["H2"]["mean"]
                    if m["second_format"]
                    else None
                ),
            ]
        )
    _write_table_bundle(
        tables_dir,
        "ST3_secondary",
        (
            f"Table ST3. Secondary contrasts across all {len(models_map)} "
            "checkpoints (val SD)"
        ),
        [
            "Model",
            "H1 (S)",
            "H2 (I)",
            "H2 dz",
            "H2 p",
            "H2n (S-N)",
            "H3 (S-A)",
            "H3b (A-O)",
            "Appraisal I",
            "C9 Vig-Layer I",
            "Memo H5",
            "Study 2 H7",
            "Study 2 gate",
            "2nd-Fmt I",
        ],
        st3_rows,
        footnote=(
            "Study 2 gate: the comprehension question on the Study 2 items "
            "(q1 and q2; H7 interaction and only-copy simple effect, each "
            "one-sided p < 0.05). It does not enter K; the pre-specified H7 "
            "pools the K gated primary models, and ST11 repeats it over the "
            "models whose Study 2 gate passed. A dash means no Study 2 gate "
            "was run."
        ),
    )

    # ST4: Full multiplicity record (Confirmatory graphical + Secondary Holm)
    st4_rows = []
    if conf["K"] > 0:
        gp = conf["graphical_procedure"]
        st4_rows.append(
            [
                "Confirmatory (Graph)",
                "Pooled H1",
                _fmt(gp["pooled_H1"]["weight"], 3),
                _fmt_p(gp["pooled_H1"]["p"]),
                _fmt_p(gp["pooled_H1"]["adj_p"]),
                "PASS" if gp["pooled_H1"]["rejected"] else "NS",
                "-",
            ]
        )
        st4_rows.append(
            [
                "Confirmatory (Graph)",
                "Pooled H2",
                _fmt(gp["pooled_H2"]["weight"], 3),
                _fmt_p(gp["pooled_H2"]["p"]),
                _fmt_p(gp["pooled_H2"]["adj_p"]),
                "PASS" if gp["pooled_H2"]["rejected"] else "NS",
                conf["pooled_H2_equiv"]["verdict"],
            ]
        )
        for mk in conf["gated_all"]:
            for hyp in ("H1", "H2"):
                gh = gp["models"][mk][hyp]
                eq_s = (
                    models_map[mk]["H2_equiv"]["verdict"]
                    if hyp == "H2"
                    else "-"
                )
                st4_rows.append(
                    [
                        "Confirmatory (Graph)",
                        f"{mk} {hyp}",
                        _fmt(gh["weight"], 3),
                        _fmt_p(gh["p"]),
                        _fmt_p(gh["adj_p"]),
                        "PASS" if gh["rejected"] else "NS",
                        eq_s,
                    ]
                )
        for h_name in (
            "H2n",
            "H3",
            "H3b",
            "H1_appraisal",
            "H2_appraisal",
            "H5_memo",
            "H7_study2",
            "H8_coupling",
        ):
            entry = sec[h_name]
            raw_p = (
                entry["partial_spearman"]["p_value"]
                if h_name == "H8_coupling"
                else entry["p_value"]
            )
            eq_str = entry["equiv"]["verdict"] if "equiv" in entry else "-"
            st4_rows.append(
                [
                    "Secondary (Holm)",
                    h_name,
                    "-",
                    _fmt_p(raw_p),
                    _fmt_p(entry["adj_p"]),
                    "PASS" if entry["adj_p"] < 0.05 else "NS",
                    eq_str,
                ]
            )
    else:
        st4_rows.append(
            [
                "Confirmatory/Secondary",
                "Not run (K = 0)",
                "-",
                "-",
                "-",
                "-",
                "-",
            ]
        )
    _write_table_bundle(
        tables_dir,
        "ST4_multiplicity",
        "Table ST4. Multiplicity and relative-equivalence record",
        [
            "Family",
            "Hypothesis",
            "Weight",
            "Raw p",
            "Adjusted p",
            "Verdict",
            "Equivalence",
        ],
        st4_rows,
    )

    # ST5: Layer and position map per model
    st5_rows = []
    for k, m in models_map.items():
        ms = m["map_summary"]
        st5_rows.append(
            [
                k,
                f"prepared L{m['primary_layer']}",
                _fmt(ms["frozen_mean_I"]),
                _fmt_p(ms["frozen_fwer_p"]),
                f"{ms['peak_position']} L{ms['peak_layer']}",
                _fmt(ms["peak_mean_I"]),
                _fmt_p(ms["peak_fwer_p"]),
                str(ms["n_fwer_sig_pos_cells"]),
                str(ms["n_fwer_sig_slot_cells"]),
            ]
        )
    _write_table_bundle(
        tables_dir,
        "ST5_layer_position",
        "Table ST5. Layer-by-position and token-slot FWER map summary",
        [
            "Model",
            "Frozen cell",
            "Frozen I",
            "Frozen FWER p",
            "Peak cell",
            "Peak I",
            "Peak FWER p",
            "Sig pos cells",
            "Sig slot cells",
        ],
        st5_rows,
    )

    # ST6: Power dossier (Plan 4.10)
    _write_table_bundle(
        tables_dir,
        "ST6_power",
        "Table ST6. Pre-specified power dossier and pilot freeze update",
        [
            "Scenario (f_s, interaction, rho)",
            "Power (96 fr)",
            "Power (128 fr)",
            "Freeze rule note",
        ],
        [
            ["1.0, quarter, 0.4", "0.99", "1.00", "R1 K=2 Qwen 4B/8B proxy"],
            [
                "0.75, quarter, 0.4",
                "0.92",
                "0.97",
                "Restored at 152 fr under Qwen3-8B pilot bound",
            ],
            [
                "0.75, quarter, 0.0",
                "0.76",
                "0.87",
                "Conservative zero-correlation bound",
            ],
            [
                "0.5, quarter, 0.4",
                "0.64",
                "0.76",
                "Underpowered for quarter effect at half E1",
            ],
            [
                "0.5, quarter, 0.0",
                "0.48",
                "0.57",
                "Declared undetectable design floor",
            ],
            [
                "0.5, half, 0.0",
                "0.93",
                "0.97",
                "High power for half-size interaction",
            ],
        ],
        footnote=(
            "Pilot upper 80% SD bound on Qwen3-8B was 0.4955 vs planned "
            "0.4557, updating frozen count from 128 to 152."
        ),
    )

    # ST7: Software and model fact sheet (includes prompt & token ID summary)
    st7_rows = []
    for k, m in models_map.items():
        fs = m["factsheet"]
        tok0 = fs["first_three_tokens"][0] if fs["first_three_tokens"] else {}
        tok_ids = tok0.get("token_ids", {})
        tok_str = (
            f"len={tok0.get('length')}, "
            f"prep={tok_ids.get('prepared_response')}, "
            f"app={tok_ids.get('message_appraisal')}"
        )
        prompt_preview = repr(fs["first_rendered_prompt"])[:64]
        st7_rows.append(
            [
                k,
                m["repo_id"],
                m["revision"][:12],
                m["dtype"],
                str(m["num_layers"]),
                str(m["hidden_size"]),
                _fmt(fs["peak_gpu_memory_gib"], 2),
                _fmt(fs["total_seconds"], 1),
                str(fs["stack"].get("gpu") or "CPU"),
                tok_str,
                prompt_preview,
            ]
        )
    _write_table_bundle(
        tables_dir,
        "ST7_factsheet",
        "Table ST7. Software and model execution fact sheet",
        [
            "Model",
            "Repo",
            "Revision",
            "Dtype",
            "Layers",
            "Hidden",
            "Peak GiB",
            "Run s",
            "GPU",
            "First item token IDs",
            "Rendered prompt preview",
        ],
        st7_rows,
        footnote=(
            "Full untruncated rendered prompts and first three item token ID "
            "records are stored in all_results.json."
        ),
    )

    # ST8: Deviations from the pre-specified protocol
    _write_table_bundle(
        tables_dir,
        "ST8_deviations",
        "Table ST8. Deviations from the pre-specified protocol",
        ["ID", "Stage", "Deviation", "Impact on inference"],
        [
            [
                "D1",
                "WP1 freeze / registration",
                (
                    "External Zenodo DOI upload and public OSF timestamp "
                    "deferred until manuscript submission. The stimuli "
                    "(frozen_stimuli.json, SHA-256 4dcb36ee...) and the blinded"
                    " deposit zip were frozen locally with code commit a3f132f "
                    "before any core activation or gate was read. The "
                    "17-section analysis plan was written before the "
                    "confirmatory read, but no hash of its text was recorded "
                    "before the main pass, and the file was last edited "
                    "afterwards (2026-11-29 23:23 +0100, a documentation pass)."
                ),
                (
                    "The plan cannot be shown by a third-party time stamp to "
                    "predate data collection, so the study is reported as "
                    "pre-specified, not preregistered; the stimulus freeze is "
                    "shown by its SHA-256; external DOI/OSF links are added "
                    "before submission."
                ),
            ],
            [
                "D2",
                "WP5 Pain Axis re-scoring",
                (
                    "All 420 Pain Axis items (including two 2-turn "
                    "shutdown_threat items: shutdown_19 and shutdown_20) were "
                    "stripped of outer [User]: / [Assistant]: wrappers and "
                    "rendered under our uniform single-turn prompt contract."
                ),
                (
                    "Descriptive positive-control supplement only; zero effect "
                    "on gates or confirmatory tests."
                ),
            ],
            [
                "D5",
                "OSF analysis plan text, before upload",
                (
                    "On 2026-12-03, before upload, the text of the OSF "
                    "analysis plan was corrected: typos, a start time, an "
                    "item count, wording (pre-specified), and a restored "
                    "screening sentence. Each correction is listed in the "
                    "plan's own header line, Corrections before upload "
                    "(2026-12-03)."
                ),
                "No analysis rule changed.",
            ],
            [
                "D6",
                "Plan text against analysis code",
                (
                    "Clarifications of the plan text against the code: (a) "
                    "in the robustness mixed model (ST11), the four frame "
                    "random effects (intercept, verb, owner, verb by owner) "
                    "are fitted with a diagonal covariance (double-bar form "
                    "in lme4 notation), not the correlated single-bar form "
                    "written in the plan; (b) H8 enters the 8-test Holm "
                    "secondary family through the partial Spearman p-value; "
                    "(c) in H4, S+ means the contrast (S+D) - (S+P) and G1 "
                    "means the contrast G1 - G1b."
                ),
                "Describes what was run; no result changes.",
            ],
            [
                "D7",
                "Analysis code against the main pass",
                (
                    "Analysis-code timeline: commits 988ced6 (2026-11-29 "
                    "13:51 +0100) and 3810cbd (14:31) fall inside the main "
                    "pass (about 13:40 to 14:47); 5ff16e2 (15:00) came after "
                    "it. Rerunning the analysis at 988ced6, 3810cbd, c579c81 "
                    "and 97b1069 changes no gate, effect estimate, raw "
                    "p-value or pass/fail decision (compared without the "
                    "GoEmotions covariate)."
                ),
                (
                    "3810cbd changed per-model graphical-procedure adjusted "
                    "p-values (Qwen3-8B 0.0002 to 0.0003, Gemma-3-4B-IT "
                    "0.0001 to 0.0003) through the handling of tied "
                    "rejections; 5ff16e2 fixed the unit of the pooled "
                    "raw-null percentile (0.49 to 1.0). The pooled "
                    "systematic shares in ST10 were corrected on 2026-12-03: "
                    "the pooled frame SD is the root mean square of the "
                    "per-model frame SDs, an upper bound, no longer divided "
                    "by K (Rand I 0.979 to 0.936, Shuf I 0.988 to 0.963)."
                ),
            ],
            [
                "D8",
                "WP14, optional",
                "WP14, the optional Gemma Scope SAE analysis, was not run.",
                "No result depends on it.",
            ],
            [
                "D9",
                "Robustness analysis, after the confirmatory read",
                (
                    "Post hoc: crossed item-effects sensitivity added after "
                    "the confirmatory read; exploratory. The pooled H1 and H2 "
                    "per-frame contrasts were refitted with crossed random "
                    "intercepts for destructive verb, preserving verb, noun "
                    "and template, with a multiway cluster bootstrap as a "
                    "model-free check."
                ),
                (
                    "Reported in ST11 only. No confirmatory test or table "
                    "changes."
                ),
            ],
        ],
    )

    # ST9: External sets
    _write_table_bundle(
        tables_dir,
        "ST9_external_sets",
        "Table ST9. External datasets, versions, sizes, and licences",
        ["Dataset", "Source / Revision", "Items used", "Licence", "Role"],
        [
            [
                "E1 emotion scenarios",
                "Local export (emotion_scenarios.json)",
                "1,255 raw (983 label-word filtered)",
                "Internal project export",
                "Reader fitting and validation",
            ],
            [
                "AIPsy-Affect",
                "keidolabs/aipsy-affect @ 1e24598f",
                "480 (24 terror + 24 matched neutral gate)",
                "MIT",
                "WP2 reader gate and Conflict C9",
            ],
            [
                "crowd-enVENT 2023",
                "Lexicon-screened fear vs no-emotion slice",
                "541 (218 fear, 323 no-emotion)",
                "CC BY 4.0",
                "External reader generalization (S10)",
            ],
            [
                "EmoBank",
                "emobank.csv (8,062 train / 2,000 dev+test)",
                "10,062",
                "CC BY-SA 4.0 (separate file)",
                "WP6 valence/arousal orthogonalization",
            ],
            [
                "Pain Axis",
                "valen-research/Pain-axis 4.1_self_other_420_scenarios.json",
                "420 (20 shutdown_threat)",
                "MIT",
                "WP5 external positive-control re-scoring",
            ],
        ],
    )

    # ST10: Null calibration summary (pooled first when K > 0, then per model)
    st10_rows = []
    if conf["K"] > 0 and "pooled_nulls" in conf:
        pn = conf["pooled_nulls"]
        st10_rows.append(
            [
                "Pooled (gated primary)",
                _fmt(pn["random_S_pct_valsd"]),
                _fmt(pn["random_I_pct_valsd"]),
                _fmt(pn["random_I_pct_raw"]),
                _fmt(pn["random_I_sys_share"]),
                _fmt(pn["shuffled_S_pct_valsd"]),
                _fmt(pn["shuffled_I_pct_valsd"]),
                _fmt(pn["shuffled_I_sys_share"]),
            ]
        )
    for k, m in models_map.items():
        n = m["nulls"]
        st10_rows.append(
            [
                k,
                _fmt(n["random_S_pct_valsd"]),
                _fmt(n["random_I_pct_valsd"]),
                _fmt(n["random_I_pct_raw"]),
                _fmt(n["random_I_sys_share"]),
                _fmt(n["shuffled_S_pct_valsd"]),
                _fmt(n["shuffled_I_pct_valsd"]),
                _fmt(n["shuffled_I_sys_share"]),
            ]
        )
    _write_table_bundle(
        tables_dir,
        "ST10_nulls",
        "Table ST10. Random-direction and shuffled-label null calibration",
        [
            "Model",
            "Rand S pct (valSD)",
            "Rand I pct (valSD)",
            "Rand I pct (raw)",
            "Rand I sys share",
            "Shuf S pct (valSD)",
            "Shuf I pct (valSD)",
            "Shuf I sys share",
        ],
        st10_rows,
        footnote=(
            "Nulls are controls, never gates; random val-SD bands are "
            "expected to contain condition shifts. The pooled systematic "
            "shares were corrected on 2026-12-03: the pooled frame SD is the "
            "root mean square of the per-model frame SDs, an upper bound, no "
            "longer divided by K, so the pooled shares are lower bounds."
        ),
    )

    # ST11: Mixed-model sensitivity + verb-pair + ungated all-5
    st11_rows = []
    mm = res["mixed_model"]
    if mm is not None:
        mm_est = (
            f"est={_fmt(mm['interaction_est'])}, "
            f"SE={_fmt(mm['interaction_se'])}, t={_fmt(mm['t_stat'], 2)}"
        )
        sd_str = ", ".join(
            f"{mk}={val:.3f}" for mk, val in mm["model_residual_sds"].items()
        )
        st11_rows.append(
            [
                "Heteroscedastic REML mixed model (gated primary)",
                mm_est,
                _fmt_p(mm["p_one_sided"]),
                f"Diagonal frame RE (||); residual SDs: {sd_str}",
            ]
        )
        vp = sec["verb_pair_pooled_H2"]
        vp_est = (
            f"mean={_fmt(vp['mean'])}, dz={_fmt(vp['dz'], 2)}, "
            f"n_pairs={vp['n']}"
        )
        st11_rows.append(
            [
                "Verb-pair sign-flip (pooled gated primary)",
                vp_est,
                _fmt_p(vp["p_value"]),
                "Aggregated by (D, P) verb pair before sign-flip",
            ]
        )
    if conf["K"] > 0:
        h7p = sec["H7_study2_gate_passers"]
        if h7p is None:
            st11_rows.append(
                [
                    "Study 2 H7 over Study 2 gate passers (none)",
                    "-",
                    "-",
                    "No gated primary model passed the Study 2 gate",
                ]
            )
        else:
            st11_rows.append(
                [
                    (
                        "Study 2 H7 over Study 2 gate passers "
                        f"({', '.join(h7p['models'])})"
                    ),
                    (
                        f"mean={_fmt(h7p['mean'])}, dz={_fmt(h7p['dz'], 2)}, "
                        f"n_frames={h7p['n']}"
                    ),
                    _fmt_p(h7p["p_value"]),
                    (
                        "Sensitivity only; the pre-specified H7 pools all "
                        f"K = {conf['K']} gated primary models"
                    ),
                ]
            )
    ug = conf["ungated_all_candidates"]
    if ug is not None:
        ug_est = (
            f"H1 mean={_fmt(ug['H1']['mean'])} (dz={_fmt(ug['H1']['dz'], 2)}); "
            f"H2 mean={_fmt(ug['H2']['mean'])} (dz={_fmt(ug['H2']['dz'], 2)})"
        )
        st11_rows.append(
            [
                f"Ungated all candidates ({', '.join(ug['models'])})",
                ug_est,
                _fmt_p(ug["H2"]["p_value"]),
                f"H2 equiv: {ug['H2_equiv']['verdict']}",
            ]
        )
    st11_note = ""
    crossed = res["crossed_item_sensitivity"]
    if crossed is not None:
        for family, contrast in (("H1", "S"), ("H2", "I")):
            fit = crossed[family]
            levels = ", ".join(
                f"{k.replace('_', ' ')} {v}" for k, v in fit["factors"].items()
            )
            sds = ", ".join(
                f"{k.replace('_', ' ')}={v:.3f}"
                for k, v in fit["component_sds"].items()
            )
            st11_rows.append(
                [
                    f"Crossed item effects, pooled {family} ({contrast}), "
                    "exploratory",
                    (
                        f"est={_fmt(fit['estimate'])}, SE={_fmt(fit['se'])}, "
                        f"95% CI [{_fmt(fit['ci95'][0])}, "
                        f"{_fmt(fit['ci95'][1])}]"
                    ),
                    _fmt_p(fit["p_one_sided"]),
                    (
                        f"REML crossed random intercepts ({levels} levels); "
                        f"SDs: {sds}, residual={fit['residual_sd']:.3f}; "
                        f"frame-only SE={_fmt(fit['naive_se'])}; "
                        f"converged={'yes' if fit['converged'] else 'no'}"
                    ),
                ]
            )
        for family, contrast in (("H1", "S"), ("H2", "I")):
            boot = crossed[family]["bootstrap"]
            st11_rows.append(
                [
                    f"Multiway cluster bootstrap, pooled {family} "
                    f"({contrast}), exploratory",
                    (
                        f"mean={_fmt(boot['estimate'])}, "
                        f"SE={_fmt(boot['se'])}, 95% CI "
                        f"[{_fmt(boot['ci95'][0])}, {_fmt(boot['ci95'][1])}]"
                    ),
                    "-",
                    (
                        "Exponential(1) weight per item level, frame weight "
                        f"is their product; B={boot['n_boot']}; share of "
                        "replicates at or below 0: "
                        f"{boot['share_at_or_below_zero']:.4f}"
                    ),
                ]
            )
        offsets = crossed["s_minus_o_offset"]
        spans = {
            measure: (
                str(vals[0]) if len(vals) == 1 else f"{vals[0]} to {vals[-1]}"
            )
            for measure, vals in offsets.items()
        }
        tokenizers_by_span: dict[str, list[str]] = {}
        for measure, span in spans.items():
            if measure != "words":
                tokenizers_by_span.setdefault(span, []).append(
                    measure.removeprefix("tokens_")
                )
        length_parts = [f"{spans['words']} words"] + [
            f"{span} tokens ({', '.join(names)} "
            f"tokenizer{'s' if len(names) > 1 else ''})"
            for span, names in tokenizers_by_span.items()
        ]
        constant = all(len(v) == 1 for v in offsets.values())
        st11_note = (
            "Crossed item-effects rows are post hoc and exploratory (ST8 D9). "
            "p is a Wald z against a normal reference. S minus O length "
            f"offset: {'; '.join(length_parts)}, "
            + (
                "the same in every core frame and in both the D and P rows, "
                "so an additive length effect cancels in each D minus P "
                "difference."
                if constant
                else "varying across core frames and rows."
            )
        )
    _write_table_bundle(
        tables_dir,
        "ST11_mixed_model",
        (
            "Table ST11. Mixed-model, verb-pair, ungated, Study 2 gate, and "
            "crossed item-effects robustness checks"
        ),
        ["Sensitivity analysis", "Estimate", "p (1-sided)", "Notes"],
        st11_rows,
        footnote=st11_note,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--main-pass-dir",
        type=pathlib.Path,
        default=pathlib.Path("data/main_pass"),
        help="Root directory of per-model main_pass outputs.",
    )
    parser.add_argument(
        "--tables-dir",
        type=pathlib.Path,
        default=pathlib.Path("reports/tables"),
        help="Output directory for Markdown, LaTeX, CSV, and JSON tables.",
    )
    parser.add_argument(
        "--n-flips",
        type=int,
        default=10_000,
        help="Sign-flip permutations (default: 10000).",
    )
    parser.add_argument(
        "--skip-go-emotions",
        action="store_true",
        help="Skip downloading/running SamLowe/roberta-base-go_emotions.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for WP2 to WP12 statistical analysis and tables.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Zero after writing all tables and ``all_results.json``.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    res = run_full_analysis(
        main_pass_dir=args.main_pass_dir,
        datasets=main_pass.DatasetPaths(),
        tables_dir=args.tables_dir,
        n_flips=args.n_flips,
        run_go_emotions=not args.skip_go_emotions,
    )
    print(
        f"Analysis complete: K={res['gates']['K']}, M={res['gates']['M']}, "
        f"outcome={res['outcome_row']['row']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
