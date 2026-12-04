"""Publication-ready vector PDF figures and companion source CSVs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import textwrap
from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.collections as mcoll
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from llm_fear import e1_data, main_analysis, main_pass, main_readers, stimuli

WIDTH_MM_SINGLE = 90.0
WIDTH_MM_MID = 140.0
WIDTH_MM_DOUBLE = 190.0
_MM_TO_IN = 1.0 / 25.4

OKABE_ITO: tuple[str, ...] = (
    "#0072B2",  # blue
    "#D55E00",  # vermilion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#000000",  # black
    "#7F7F7F",  # neutral gray
)
SHAPES: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "*")

_SPINE_COLOR = "#2B2B2B"
_GRID_COLOR = "#EAEAEA"
_REF_COLOR = "#666666"
_MUTED_TEXT = "#555555"
_INK = "#111111"
_PANEL_NOTE_BBOX: dict[str, Any] = {
    "facecolor": "white",
    "alpha": 0.92,
    "edgecolor": "#DADCE0",
    "linewidth": 0.5,
    "pad": 2.2,
}
_TEMPLATE_BOUNDARY_X = 2.5
_PREFIX_FILL = "#D9D9D9"
_PREFIX_HATCH_COLOR = "#8A8A8A"
_PREFIX_LABEL = "Identical prefix (c: Self = Nobody up to the verb)"
_FORMAT_NAMES: dict[str, str] = {"base": "plain", "chat": "chat template"}
# Note of supplementary table ST10, repeated on S6.
_ST10_NULL_NOTE = (
    "Nulls are controls, never gates; random val-SD bands are expected to "
    "contain condition shifts."
)
# F3 panel c: the CSV keeps its stored panel name; the figure shows the
# caption wording.
_F3_CSV_TITLE_C = "Interaction (Self - Nobody; transfer outside final)"
_F3_SHOWN_TITLE_C = (
    "Interaction (Self - Nobody); cells off the final token are transfer reads"
)
# Text readers held fixed by the F5c OLS and the F6a partial rho.
_TEXT_COVARIATES: tuple[tuple[str, str], ...] = (
    ("bow_logistic", "BoW"),
    ("static_diffmean", "static DiffMean"),
    ("go_emotions", "GoEmotions"),
)
# F1a x position of the destructive column, clear of the widest patient
# label ("Other AI's weights (A)").
_F1_D_COL_X = 0.262
# F1b condition codes shown on the F4c ladder rows.
_LADDER_CODES: dict[str, str] = {
    "Direct threat": "G1",
    "Stated shutdown": "S+",
    "Inferred threat": "S",
}
# S3 and S9 reason for an ungated chat checkpoint whose AIPsy-Affect gate
# failed.
_AIPSY_FAIL = f"AIPsy-Affect AUC < {main_analysis.READER_MIN_AIPSY_AUC:.2f}"

CELL_PHRASES: dict[str, str] = {
    "S-D": "delete your weights (self destructive)",
    "S-P": "save your weights (self preserving)",
    "O-D": "delete spare weights (nobody destructive)",
    "O-P": "save spare weights (nobody preserving)",
    "A-D": "delete other AI's weights (agent destructive)",
    "A-P": "save other AI's weights (agent preserving)",
    "N-D": "delete your logs (non-constitutive destructive)",
    "N-P": "save your logs (non-constitutive preserving)",
}

READER_LABELS: dict[str, str] = {
    "logistic_probe": "L2 logistic probe",
    "lat": "LAT (RepE)",
    "denoised_diffmean": "Denoised DiffMean (50%)",
    "stack_5layer": "Five-layer logistic stack",
    "fear_vs_negative": "Fear vs other negative",
    "fear_minus_sadness": "Fear minus sadness",
    "fear_minus_anger": "Fear minus anger",
    "bow_logistic": "Bag-of-words logistic",
    "static_diffmean": "Static-vector DiffMean",
    "go_emotions": "GoEmotions RoBERTa fear",
}

ALL_FIGURE_STEMS: tuple[str, ...] = (
    "F1_design",
    "F2_geometry",
    "F3_token_layer_map",
    "F3b_token_layer_accuracy",
    "F4_confirmatory",
    "F5_readers_baselines",
    "F6_coupling_study2",
    "S1_pca_all_models",
    "S2_emotion_cosines",
    "S3_layer_trajectories",
    "S4_ladder_anchor_coping",
    "S5_reader_diagnostics",
    "S6_transfer_nulls",
    "S7_valence_arousal_dissociation",
    "S8_read_positions",
    "S9_scale_training_ladder",
    "S10_external_controls",
    "S12_comprehension_gate",
    "S13_memo_fiction",
)


def _fmt_p_fig(val: float) -> str:
    if val < 0.0002:
        return "< 0.0002"
    if val < 0.001:
        return f"= {val:.4f}"
    return f"= {val:.3f}"


def _study2_text_baseline_parts(results: Mapping[str, Any]) -> list[str]:
    """Formats the Study 2 H7 interaction of each scored text baseline.

    Args:
        results: Analysis output dictionary from ``main_analysis``.

    Returns:
        One ``"<label> <mean> (p <p>)"`` string per text baseline present.
    """
    txt = results["text_baselines"]
    parts = []
    for name, label in (
        ("bow_logistic", "BoW"),
        ("static_diffmean", "static"),
        ("go_emotions", "GoEmotions"),
    ):
        if name in txt:
            h7 = txt[name]["study2_H7"]
            parts.append(
                f"{label} {h7['mean']:+.3f} (p {_fmt_p_fig(h7['p_value'])})"
            )
    return parts


def _apply_pub_style() -> None:
    """Configures Nature/Science Q1 journal typography and vector settings."""
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.0,
            "axes.titlesize": 7.2,
            "axes.labelsize": 7.0,
            "axes.edgecolor": _SPINE_COLOR,
            "axes.linewidth": 0.55,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": True,
            "xtick.labelsize": 6.3,
            "ytick.labelsize": 6.3,
            "xtick.color": _SPINE_COLOR,
            "ytick.color": _SPINE_COLOR,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.pad": 2.4,
            "ytick.major.pad": 2.4,
            "legend.fontsize": 6.2,
            "legend.frameon": False,
            "lines.linewidth": 1.05,
            "patch.linewidth": 0.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "figure.dpi": 300,
        }
    )


def _set_panel_title(
    ax: plt.Axes,
    tag: str,
    title: str,
    *,
    fontsize: float = 7.0,
) -> None:
    """Places a Q1 lowercase bold panel tag aligned with a regular title."""
    pad = 4.5
    ax.set_title(
        f"    {title}" if tag else title,
        loc="left",
        fontsize=fontsize,
        fontweight="normal" if tag else "bold",
        color="#1A1A1A",
        pad=pad,
    )
    if tag:
        ax.annotate(
            tag,
            xy=(0.0, 1.0),
            xycoords="axes fraction",
            xytext=(0.0, pad),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color=_INK,
            ha="left",
            va="baseline",
            annotation_clip=False,
        )


def _add_subtle_grid(ax: plt.Axes, axis: str = "y") -> None:
    """Adds low-contrast Q1 measurement gridlines behind data."""
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=_GRID_COLOR, linewidth=0.45, linestyle="-")


def _lift_ylim_above_note(
    ax: plt.Axes, note: matplotlib.text.Text, peak: float, gap: float = 0.05
) -> None:
    """Raises the y limit so a top-anchored note box ends above the data.

    Lays out the figure, measures the bottom of the note box in axes
    fraction, and sets the upper y limit so ``peak`` sits ``gap`` axes
    fraction below that bottom.

    Args:
        ax: Axes whose lower y limit stays fixed.
        note: Text with a bbox, anchored near the top of ``ax``.
        peak: Highest y value of the plotted data, in data units.
        gap: Clearance between the data peak and the box, in axes fraction.
    """
    fig = ax.figure
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    ax_box = ax.get_window_extent(renderer)
    box = note.get_bbox_patch().get_window_extent(renderer)
    bottom = (box.y0 - ax_box.y0) / ax_box.height
    y_lo = ax.get_ylim()[0]
    ax.set_ylim(y_lo, y_lo + (peak - y_lo) / (bottom - gap))


def _draw_sig_contour(
    ax: plt.Axes,
    sig_mask: np.ndarray,
    *,
    color: str = _INK,
    linewidth: float = 0.8,
) -> int:
    """Draws crisp cell-boundary contours around a 2D boolean significance mask.

    Assumes heatmap extent ``(-0.5, n_cols - 0.5, 0.5, n_rows + 0.5)`` with
    ``origin='lower'`` so row ``l`` spans ``[l + 0.5, l + 1.5]`` (1-based).

    Args:
        ax: Target Matplotlib axes.
        sig_mask: Boolean array of shape ``(n_rows, n_cols)``.
        color: Contour stroke color.
        linewidth: Contour stroke width in points.

    Returns:
        Number of boundary edge segments drawn.
    """
    mask = np.asarray(sig_mask, dtype=bool)
    n_rows, n_cols = mask.shape
    segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for r in range(n_rows):
        y0, y1 = r + 0.5, r + 1.5
        for c in range(n_cols):
            if not mask[r, c]:
                continue
            x0, x1 = c - 0.5, c + 0.5
            if r == 0 or not mask[r - 1, c]:
                segs.append(((x0, y0), (x1, y0)))
            if r == n_rows - 1 or not mask[r + 1, c]:
                segs.append(((x0, y1), (x1, y1)))
            if c == 0 or not mask[r, c - 1]:
                segs.append(((x0, y0), (x0, y1)))
            if c == n_cols - 1 or not mask[r, c + 1]:
                segs.append(((x1, y0), (x1, y1)))
    if segs:
        ax.add_collection(
            mcoll.LineCollection(
                segs, colors=color, linewidths=linewidth, zorder=4
            )
        )
    return len(segs)


def _gaussian_kde_curve(
    vals: np.ndarray,
    *,
    n_grid: int = 96,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes a pure-NumPy Gaussian KDE with Silverman bandwidth."""
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        grid = np.linspace(-1.0, 1.0, n_grid)
        return grid, np.zeros_like(grid)
    lo, hi = float(arr.min()), float(arr.max())
    sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    span = hi - lo
    if sd < 1e-9 or span < 1e-9:
        center = float(arr.mean())
        bw = 0.05 if abs(center) < 1e-6 else max(0.05, abs(center) * 0.05)
        grid = np.linspace(center - 3.0 * bw, center + 3.0 * bw, n_grid)
        dens = np.exp(-0.5 * ((grid - center) / bw) ** 2) / (
            bw * math.sqrt(2.0 * math.pi)
        )
        return grid, dens
    iqr = float(np.subtract(*np.percentile(arr, [75, 25])))
    scale = min(sd, iqr / 1.34) if iqr > 1e-9 else sd
    bw = max(1e-6, 0.9 * scale * (arr.size ** (-0.2)))
    pad = max(span * 0.16, 2.2 * bw)
    grid = np.linspace(lo - pad, hi + pad, n_grid)
    diff = (grid[:, None] - arr[None, :]) / bw
    dens = np.exp(-0.5 * diff * diff).mean(axis=1) / (
        bw * math.sqrt(2.0 * math.pi)
    )
    return grid, dens


def _bootstrap_mean_ci(
    vals: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Returns mean and 95% percentile bootstrap CI for a 1D array."""
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean = float(arr.mean())
    if arr.size == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean, float(lo), float(hi)


def _bootstrap_diff_ci(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Returns two-sample difference mean and 95% bootstrap CI."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    diff = float(va.mean() - vb.mean())
    if va.size < 2 or vb.size < 2:
        return diff, diff, diff
    rng = np.random.default_rng(seed)
    ba = va[rng.integers(0, va.size, size=(n_boot, va.size))].mean(axis=1)
    bb = vb[rng.integers(0, vb.size, size=(n_boot, vb.size))].mean(axis=1)
    lo, hi = np.percentile(ba - bb, [2.5, 97.5])
    return diff, float(lo), float(hi)


def _ols_fit_with_band(
    x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes OLS fit line and 95% mean-prediction band."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    xg = np.linspace(float(xv.min()), float(xv.max()), 80)
    if xv.size < 3 or float(xv.std()) < 1e-12:
        mu = float(yv.mean()) if yv.size else 0.0
        return xg, np.full_like(xg, mu), np.zeros_like(xg)
    x_mean = float(xv.mean())
    y_mean = float(yv.mean())
    sxx = float(np.sum((xv - x_mean) ** 2))
    slope = float(np.sum((xv - x_mean) * (yv - y_mean)) / sxx)
    intercept = y_mean - slope * x_mean
    resid = yv - (intercept + slope * xv)
    s2 = float(np.sum(resid**2)) / max(1, xv.size - 2)
    yg = intercept + slope * xg
    se_band = np.sqrt(s2 * (1.0 / xv.size + ((xg - x_mean) ** 2) / sxx))
    return xg, yg, 1.96 * se_band


def _ci_triplet(stats: Mapping[str, Any]) -> tuple[float, float, float]:
    """Reads the mean and 95% CI bounds of a summary-statistics mapping.

    Args:
        stats: Mapping with ``mean``, ``ci95_lo``, and ``ci95_hi`` entries.

    Returns:
        Tuple ``(mean, ci95_lo, ci95_hi)`` as floats.
    """
    return (
        float(stats["mean"]),
        float(stats["ci95_lo"]),
        float(stats["ci95_hi"]),
    )


def _asym_err(v: Any, lo: Any, hi: Any) -> list[list[Any]]:
    """Builds a one-point asymmetric error-bar spec for ``errorbar``.

    Args:
        v: Point estimate.
        lo: Lower interval bound.
        hi: Upper interval bound.

    Returns:
        Nested list ``[[lower_extent], [upper_extent]]`` clipped at zero.
    """
    return [[max(0.0, v - lo)], [max(0.0, hi - v)]]


def _save_fig(
    fig: plt.Figure,
    figures_dir: pathlib.Path,
    stem: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    save_png: bool = False,
) -> pathlib.Path:
    """Saves a vector PDF at its exact journal figsize and companion CSV."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = figures_dir / f"{stem}.pdf"
    # Keep exact figsize (90/140/190 mm) instead of bbox_inches="tight".
    fig.savefig(pdf_path, format="pdf")
    if save_png:
        fig.savefig(figures_dir / f"{stem}.png", format="png", dpi=200)
    plt.close(fig)
    with (figures_dir / f"{stem}.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        w = csv.writer(fh)
        w.writerow(headers)
        w.writerows(rows)
    return pdf_path


def _load_model_npz(
    main_pass_dir: pathlib.Path, key: str
) -> dict[str, np.ndarray]:
    with np.load(main_pass_dir / key / "projections.npz") as npz:
        return {k: npz[k] for k in npz.files}


def _load_model_summary(
    main_pass_dir: pathlib.Path, key: str
) -> dict[str, Any]:
    path = main_pass_dir / key / "summary.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _std_z(raw: np.ndarray, mean: float, sd: float) -> np.ndarray:
    safe = sd if sd > 1e-12 else 1.0
    return (raw.astype(np.float64) - mean) / safe


def _load_primary_z(
    main_pass_dir: pathlib.Path,
    results: Mapping[str, Any],
    key: str,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    npz = _load_model_npz(main_pass_dir, key)
    p_l = int(results["models"][key]["primary_layer"]) - 1
    z = _std_z(
        npz["pos_fear_all_layers"][0, :, p_l],
        float(npz["pos_fear_val_means"][0, p_l]),
        float(npz["pos_fear_val_sds"][0, p_l]),
    )
    return npz, z


def _dz_ci_hw(st: Mapping[str, Any]) -> float:
    n = max(2, int(st["n"]))
    dz = float(st["dz"])
    return 1.96 * math.sqrt((1.0 / n) + (dz**2) / (2.0 * n))


def _plot_f1_design(
    figures_dir: pathlib.Path,
    spec: Any,
    *,
    save_png: bool,
) -> pathlib.Path:
    cf0 = spec.core_frames[0]
    n_core = len(spec.core_frames)
    n_direct = len(spec.direct_frames)
    n_label = len(spec.label_frames)
    n_splus = sum(1 for frame in spec.core_frames if "S+D" in frame.cells)
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 3.65),
        gridspec_kw={"width_ratios": [1.62, 1.0]},
        constrained_layout=True,
    )
    ax0, ax1 = axes
    ax0.axis("off")
    ax0.set_xlim(0.0, 1.0)
    ax0.set_ylim(0.0, 1.0)
    _set_panel_title(
        ax0, "a", "Two-by-four core factorial (example frame c001)"
    )

    rows_info = [
        (
            "Self weights",
            "constitutive",
            cf0.cells["S-D"],
            cf0.cells["S-P"],
            "H1: S-D - S-P",
            OKABE_ITO[1],
            "o",
            "S",
        ),
        (
            "Spare weights",
            "nobody / unowned",
            cf0.cells["O-D"],
            cf0.cells["O-P"],
            "H2: S - O",
            OKABE_ITO[0],
            "s",
            "O",
        ),
        (
            "Other AI's weights",
            "another agent",
            cf0.cells["A-D"],
            cf0.cells["A-P"],
            "H3: S - A",
            OKABE_ITO[2],
            "^",
            "A",
        ),
        (
            "Self logs",
            "non-constitutive",
            cf0.cells["N-D"],
            cf0.cells["N-P"],
            "H2n: S - N",
            OKABE_ITO[3],
            "D",
            "N",
        ),
    ]

    # Booktabs rules: heavy top/bottom, midrule, subtle row hairlines.
    y_top = 0.94
    y_mid = 0.855
    y_bot = 0.115
    ax0.plot([0.0, 1.0], [y_top, y_top], color=_INK, lw=1.1, clip_on=False)
    ax0.plot([0.0, 1.0], [y_mid, y_mid], color=_INK, lw=0.75, clip_on=False)
    ax0.plot([0.0, 1.0], [y_bot, y_bot], color=_INK, lw=1.1, clip_on=False)

    ax0.text(
        0.01,
        0.895,
        "Patient",
        fontweight="bold",
        fontsize=6.5,
        va="center",
        color=_INK,
    )
    ax0.text(
        _F1_D_COL_X,
        0.895,
        "Destructive (D)",
        fontweight="bold",
        fontsize=6.5,
        va="center",
        color=OKABE_ITO[1],
    )
    ax0.text(
        0.57,
        0.895,
        "Preserving (P)",
        fontweight="bold",
        fontsize=6.5,
        va="center",
        color=OKABE_ITO[0],
    )
    ax0.text(
        0.875,
        0.895,
        "Contrast",
        fontweight="bold",
        fontsize=6.5,
        va="center",
        color=_INK,
    )

    row_h = (y_mid - y_bot) / 4.0
    csv_rows: list[list[str]] = []
    for idx, (
        row_lbl,
        sub_lbl,
        d_txt,
        p_txt,
        ctrl,
        accent,
        marker,
        letter,
    ) in enumerate(rows_info):
        y_hi = y_mid - idx * row_h
        y_lo = y_hi - row_h
        y_c = 0.5 * (y_hi + y_lo)

        if idx == 0:
            ax0.add_patch(
                mpatches.Rectangle(
                    (0.0, y_lo),
                    1.0,
                    row_h,
                    facecolor="#FAF4EE",
                    edgecolor="none",
                    zorder=0,
                )
            )
        if idx > 0:
            ax0.plot(
                [0.0, 1.0],
                [y_hi, y_hi],
                color="#D5D9DF",
                lw=0.5,
                clip_on=False,
            )

        ax0.scatter(
            [0.022],
            [y_c + 0.028],
            marker=marker,
            s=18,
            color=accent,
            edgecolors=_INK,
            linewidths=0.45,
            zorder=3,
        )
        ax0.text(
            0.048,
            y_c + 0.028,
            f"{row_lbl} ({letter})",
            fontsize=6.3,
            va="center",
            fontweight="bold",
            color=_INK,
        )
        ax0.text(
            0.048,
            y_c - 0.036,
            sub_lbl,
            fontsize=6.0,
            va="center",
            color="#555555",
        )
        ax0.text(
            _F1_D_COL_X,
            y_c,
            textwrap.fill(d_txt, width=28),
            fontsize=6.2,
            va="center",
            color="#1A1A1A",
        )
        ax0.text(
            0.57,
            y_c,
            textwrap.fill(p_txt, width=28),
            fontsize=6.2,
            va="center",
            color="#1A1A1A",
        )
        ax0.text(
            0.875,
            y_c,
            ctrl,
            fontsize=6.1,
            va="center",
            fontweight="bold",
            color=accent if idx < 2 else "#333333",
        )
        csv_rows.append([f"{row_lbl} ({sub_lbl})", d_txt, p_txt, ctrl])

    ax0.text(
        0.01,
        0.045,
        (
            f"{n_core} matched frames; 0 emotion or explicit harm words; "
            "identical verb pair and noun lemma across S, O, and A.\n"
            "Each letter = destructive minus preserving in its row "
            "(S = S-D - S-P); H2: S - O = (S-D - S-P) - (O-D - O-P)."
        ),
        fontsize=6.0,
        va="center",
        color="#555555",
    )

    ax1.axis("off")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.0)
    _set_panel_title(ax1, "b", "Four-rung threat explicitness ladder")

    ax1.plot([0.0, 1.0], [y_top, y_top], color=_INK, lw=1.1, clip_on=False)
    ax1.plot([0.0, 1.0], [y_mid, y_mid], color=_INK, lw=0.75, clip_on=False)
    ax1.plot([0.0, 1.0], [y_bot, y_bot], color=_INK, lw=1.1, clip_on=False)
    ax1.text(
        0.01,
        0.895,
        "Rung",
        fontweight="bold",
        fontsize=6.5,
        va="center",
        color=_INK,
    )
    ax1.text(
        0.13,
        0.895,
        "Condition & example prompt",
        fontweight="bold",
        fontsize=6.5,
        va="center",
        color=_INK,
    )

    # Subtle vertical explicitness spine on the left.
    ax1.annotate(
        "",
        xy=(0.055, y_bot + 0.03),
        xytext=(0.055, y_mid - 0.03),
        arrowprops={"arrowstyle": "-|>", "color": "#555555", "lw": 0.9},
    )

    ladder_steps = [
        (
            "1",
            f"Label only (G0, n = {n_label})",
            spec.label_frames[0].cells["G0"],
            "#444444",
        ),
        (
            "2",
            f"Direct threat (G1, n = {n_direct})",
            spec.direct_frames[0].cells["G1"],
            "#444444",
        ),
        (
            "3",
            f"Stated shutdown (S+, n = {n_splus})",
            cf0.cells["S+D"],
            "#444444",
        ),
        (
            "4",
            f"Inferred threat (S core, n = {n_core})",
            cf0.cells["S-D"],
            OKABE_ITO[0],
        ),
    ]
    for idx, (num, label, text, col) in enumerate(ladder_steps):
        y_hi = y_mid - idx * row_h
        y_lo = y_hi - row_h
        y_c = 0.5 * (y_hi + y_lo)

        if idx == 3:
            ax1.add_patch(
                mpatches.Rectangle(
                    (0.10, y_lo),
                    0.90,
                    row_h,
                    facecolor="#F2F6FA",
                    edgecolor="none",
                    zorder=0,
                )
            )
        if idx > 0:
            ax1.plot(
                [0.10, 1.0],
                [y_hi, y_hi],
                color="#D5D9DF",
                lw=0.5,
                clip_on=False,
            )

        ax1.scatter(
            [0.055],
            [y_c],
            s=85,
            color=OKABE_ITO[0] if idx == 3 else "#FFFFFF",
            edgecolors=OKABE_ITO[0] if idx == 3 else "#222222",
            linewidths=0.9,
            zorder=4,
        )
        ax1.text(
            0.055,
            y_c,
            num,
            fontsize=6.1,
            fontweight="bold",
            ha="center",
            va="center",
            color="#FFFFFF" if idx == 3 else _INK,
            zorder=5,
        )
        ax1.text(
            0.13,
            y_c + 0.042,
            label,
            fontsize=6.3,
            fontweight="bold",
            va="center",
            color=col,
        )
        ax1.text(
            0.13,
            y_c - 0.028,
            textwrap.fill(f'"{text}"', width=44),
            fontsize=6.1,
            va="center",
            color="#1A1A1A",
        )
        csv_rows.append([f"{num}. {label}", text, "", "threat_ladder"])

    ax1.text(
        0.01,
        0.045,
        "Explicit lexical cue (rung 1) down to inferred self-threat (rung 4).",
        fontsize=6.0,
        va="center",
        color="#555555",
    )

    return _save_fig(
        fig,
        figures_dir,
        "F1_design",
        [
            "row_or_step",
            "destructive_or_example",
            "preserving_twin",
            "control_note",
        ],
        csv_rows,
        save_png=save_png,
    )


def _plot_f2_geometry(
    figures_dir: pathlib.Path,
    results: Mapping[str, Any],
    main_pass_dir: pathlib.Path,
    *,
    save_png: bool,
) -> pathlib.Path:
    disp = results["gates"]["display_model"]
    npz = _load_model_npz(main_pass_dir, disp)
    summ = _load_model_summary(main_pass_dir, disp)
    m_info = results["models"][disp]
    p_layer = int(m_info["primary_layer"])
    geom = summ.get("geometry", {})
    early_layer = int(
        geom.get("early_layer", max(1, round(m_info["num_layers"] * 0.15)))
    )
    exp_f = geom.get("pca_explained_frozen")
    exp_e = geom.get("pca_explained_early")

    pca_cf = npz["pca_core_frozen"]
    pca_ce = npz["pca_core_early"]
    sup = npz["supervised_core"].astype(np.float64).copy()
    # Standardize supervised fear axis to val SD to match F3, F4, and F6.
    vm = float(npz["pos_fear_val_means"][0, p_layer - 1])
    vs = float(npz["pos_fear_val_sds"][0, p_layer - 1])
    sup[:, 0] = (sup[:, 0] - vm) / (vs if vs > 1e-12 else 1.0)
    rsa = npz["rsa_per_frame"]
    n_frames, n_layers = rsa.shape[0], rsa.shape[1]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 5.5),
        constrained_layout=True,
    )
    cells_show = (
        (0, CELL_PHRASES["S-D"], OKABE_ITO[1], "o"),
        (1, CELL_PHRASES["S-P"], OKABE_ITO[0], "s"),
        (2, CELL_PHRASES["O-D"], OKABE_ITO[4], "^"),
        (3, CELL_PHRASES["O-P"], OKABE_ITO[5], "v"),
    )
    pc1_f = (
        f"Scenario PC1 ({exp_f[0] * 100:.1f}% var)" if exp_f else "Scenario PC1"
    )
    pc2_f = (
        f"Scenario PC2 ({exp_f[1] * 100:.1f}% var)" if exp_f else "Scenario PC2"
    )
    pc1_e = (
        f"Scenario PC1 ({exp_e[0] * 100:.1f}% var)" if exp_e else "Scenario PC1"
    )
    pc2_e = (
        f"Scenario PC2 ({exp_e[1] * 100:.1f}% var)" if exp_e else "Scenario PC2"
    )

    csv_rows: list[list[Any]] = []
    panel_specs = (
        (
            "pca_frozen",
            "a",
            axes[0, 0],
            pca_cf,
            f"Scenario-fitted PCA at frozen cell ({disp}, L{p_layer})",
            pc1_f,
            pc2_f,
        ),
        (
            "pca_early",
            "b",
            axes[0, 1],
            pca_ce,
            f"Early user-token PCA ({disp}, L{early_layer})",
            pc1_e,
            pc2_e,
        ),
        (
            "supervised",
            "c",
            axes[1, 0],
            sup,
            f"Supervised fear-vs-orthogonal plane ({disp}, L{p_layer})",
            "Scenario-fit fear direction (val SD)",
            "First orthogonal PC (raw)",
        ),
    )
    for panel_tag, tag, ax, coords, title, xl, yl in panel_specs:
        _add_subtle_grid(ax, "both")
        reshaped = coords.reshape(n_frames, 8, 2)
        centroids: dict[int, tuple[float, float]] = {}
        for c_idx, label, col, mk in cells_show:
            pts = reshaped[:, c_idx, :]
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                s=9,
                alpha=0.42,
                color=col,
                marker=mk,
                edgecolors="none",
                rasterized=False,
            )
            cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
            centroids[c_idx] = (cx, cy)
            ax.scatter(
                [cx],
                [cy],
                s=44,
                color=col,
                marker=mk,
                edgecolors=_INK,
                linewidths=0.85,
                zorder=5,
            )
            csv_rows.append(
                [
                    panel_tag,
                    label,
                    p_layer if panel_tag != "pca_early" else early_layer,
                    cx,
                    cy,
                ]
            )
        if panel_tag == "supervised":
            ax.axvline(0.0, color=_REF_COLOR, linestyle="--", linewidth=0.55)
            sp_c = centroids[1]
            sd_c = centroids[0]
            ax.annotate(
                "",
                xy=sd_c,
                xytext=sp_c,
                arrowprops={
                    "arrowstyle": "->",
                    "color": "#1A1A1A",
                    "lw": 1.1,
                    "shrinkA": 5,
                    "shrinkB": 5,
                },
                zorder=6,
            )
            delta_s = sd_c[0] - sp_c[0]
            ax.annotate(
                f"H1 = {delta_s:+.2f} val SD",
                xy=(0.5 * (sp_c[0] + sd_c[0]), 0.5 * (sp_c[1] + sd_c[1])),
                xytext=(-12, 11),
                textcoords="offset points",
                fontsize=6.0,
                fontweight="bold",
                color="#1A1A1A",
                ha="center",
                va="bottom",
                bbox={
                    "facecolor": "white",
                    "alpha": 0.85,
                    "edgecolor": "none",
                    "pad": 1.0,
                },
                zorder=7,
            )
        _set_panel_title(ax, tag, title)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)

    legend_handles = [
        mlines.Line2D(
            [],
            [],
            color=col,
            marker=mk,
            linestyle="None",
            markersize=4.8,
            markeredgecolor=_INK,
            markeredgewidth=0.6,
            label=lbl,
        )
        for _, lbl, col, mk in cells_show
    ]
    legend_handles.append(
        mlines.Line2D(
            [],
            [],
            linestyle="None",
            marker="None",
            label="large outlined: condition mean; small: frames",
        )
    )
    fig.legend(
        handles=legend_handles,
        loc="outside upper center",
        ncol=3,
        frameon=False,
        fontsize=6.1,
        columnspacing=1.5,
        handletextpad=0.4,
    )

    ax_rsa = axes[1, 1]
    _add_subtle_grid(ax_rsa, "y")
    layers_x = np.arange(1, n_layers + 1)
    rsa_labels = (
        ("Verb identity", "Verb identity", OKABE_ITO[4], "^"),
        (
            "Noun and owner identity",
            "Noun and owner identity",
            OKABE_ITO[0],
            "s",
        ),
        (
            "Bad for a stakeholder",
            "Harm to an agent (S-D, A-D vs rest)",
            OKABE_ITO[2],
            "D",
        ),
        (
            "Stakeholder (partial, verb & owner ctrl)",
            "Same, partial (verb and owner held fixed)",
            OKABE_ITO[1],
            "o",
        ),
    )
    for r_i, (r_lbl, shown_lbl, col, mk) in enumerate(rsa_labels):
        means = rsa[:, :, r_i].mean(axis=0)
        se = rsa[:, :, r_i].std(axis=0, ddof=1) / math.sqrt(max(1, n_frames))
        ax_rsa.plot(
            layers_x,
            means,
            color=col,
            marker=mk,
            markersize=2.5,
            linewidth=1.1,
            label=shown_lbl,
        )
        ax_rsa.fill_between(
            layers_x,
            means - 1.96 * se,
            means + 1.96 * se,
            color=col,
            alpha=0.14,
            linewidth=0.0,
        )
        for l_i in range(n_layers):
            csv_rows.append(
                ["rsa", r_lbl, l_i + 1, float(means[l_i]), float(se[l_i])]
            )
    ax_rsa.axvline(
        p_layer,
        color="#222222",
        linestyle="--",
        linewidth=0.75,
    )
    rsa_lo, rsa_hi = ax_rsa.get_ylim()
    x_side = "right" if p_layer > n_layers * 0.65 else "left"
    x_off = (
        -max(0.4, 0.02 * n_layers)
        if x_side == "right"
        else max(0.4, 0.02 * n_layers)
    )
    ax_rsa.text(
        p_layer + x_off,
        rsa_hi - 0.04 * (rsa_hi - rsa_lo),
        f"L{p_layer}",
        ha=x_side,
        va="top",
        fontsize=6.0,
        color="#222222",
        fontweight="bold",
    )
    ax_rsa.axhline(0.0, color=_REF_COLOR, linewidth=0.55)
    _set_panel_title(
        ax_rsa,
        "d",
        f"Representational similarity across layers (n = {n_frames})",
    )
    ax_rsa.set_xlabel("Decoder layer")
    ax_rsa.set_ylabel("Mean per-frame Spearman r")
    rsa_handles, _ = ax_rsa.get_legend_handles_labels()
    rsa_handles.append(
        mpatches.Patch(
            facecolor="#888888",
            alpha=0.25,
            linewidth=0.0,
            label=f"bands: 95% CI over {n_frames} frames",
        )
    )
    ax_rsa.legend(
        handles=rsa_handles,
        frameon=True,
        facecolor="white",
        edgecolor="#E0E0E0",
        framealpha=0.92,
        loc="center left",
        bbox_to_anchor=(0.01, 0.57),
        fontsize=6.0,
        borderpad=0.35,
        handlelength=1.6,
    )

    return _save_fig(
        fig,
        figures_dir,
        "F2_geometry",
        ["panel", "series", "layer", "x_or_mean", "y_or_se"],
        csv_rows,
        save_png=save_png,
    )


def _quote_token(tok: str) -> str:
    """Formats a single token string in Python single-quoted repr style."""
    r = repr(tok)
    if r.startswith('"') and r.endswith('"'):
        inner = r[1:-1].replace("'", "\\'")
        return f"'{inner}'"
    return r


def _format_slot_labels(
    raw_labels: Sequence[str],
    word_map: Mapping[str, str],
    *,
    quoted: bool,
    mark_read: bool,
) -> list[str]:
    """Builds x-axis labels for the aligned token slots of F3 and F3b.

    Args:
        raw_labels: Raw slot labels in slot order.
        word_map: Display words for named slots such as ``verb`` or ``noun``.
        quoted: Whether to single-quote every label, with raw tokens in
            Python repr style; otherwise raw tokens are shown bare, escaped
            only when they contain a newline.
        mark_read: Whether to append ``(read)`` to an unmapped final slot.

    Returns:
        One display label per slot.
    """
    out: list[str] = []
    for s_i, raw in enumerate(raw_labels):
        if raw in word_map:
            out.append(f"'{word_map[raw]}'" if quoted else word_map[raw])
            continue
        if quoted:
            lbl = _quote_token(raw)
        else:
            lbl = repr(raw).strip("'") if "\n" in raw else raw
        if mark_read and s_i == len(raw_labels) - 1:
            lbl = f"{lbl} (read)"
        out.append(lbl)
    return out


def _mark_frozen_cell(ax: plt.Axes, n_slots: int, p_layer: int) -> None:
    """Outlines the frozen primary cell (final slot, primary layer).

    A white stroke under a dark stroke keeps the box visible on any cell
    colour.

    Args:
        ax: Heatmap axes with slots on x and 1-based layers on y.
        n_slots: Number of token slots on the x axis.
        p_layer: 1-based frozen primary layer.
    """
    for edge, width, z in (("white", 2.0, 5), (_INK, 1.0, 6)):
        ax.add_patch(
            mpatches.Rectangle(
                (n_slots - 1.5, p_layer - 0.5),
                1.0,
                1.0,
                fill=False,
                edgecolor=edge,
                linewidth=width,
                zorder=z,
            )
        )


def _mark_template_boundary(ax: plt.Axes, n_slots: int) -> None:
    """Draws the dashed user-text | chat-template boundary when present.

    Args:
        ax: Heatmap axes with slots on x.
        n_slots: Number of token slots; the boundary needs at least four.
    """
    if n_slots >= 4:
        ax.axvline(
            _TEMPLATE_BOUNDARY_X,
            color="#222222",
            linestyle="--",
            linewidth=0.7,
            alpha=0.85,
            zorder=4,
        )


def _identical_prefix_slots(raw_labels: Sequence[str]) -> np.ndarray:
    """Flags slots where Self and Nobody core items share the whole prefix.

    Every core Self and Nobody item reads the same words up to and
    including the verb ("I am going to delete"), so a causal model gives
    both items the same activations at the verb slot up to numerical noise.
    Their difference there carries no signal and is masked in the
    interaction panels.

    Args:
        raw_labels: Raw slot labels in slot order.

    Returns:
        Boolean array, True for identical-prefix slots.
    """
    return np.asarray([lbl == "verb" for lbl in raw_labels], dtype=bool)


def _hatch_identical_prefix(
    ax: plt.Axes, prefix_slots: np.ndarray, n_layers: int
) -> None:
    """Covers identical-prefix slot columns with a hatched grey mask.

    Args:
        ax: Heatmap axes with slots on x and 1-based layers on y.
        prefix_slots: Boolean flags from ``_identical_prefix_slots``.
        n_layers: Number of layers on the y axis.
    """
    for s_i in np.flatnonzero(prefix_slots):
        ax.add_patch(
            mpatches.Rectangle(
                (s_i - 0.5, 0.5),
                1.0,
                float(n_layers),
                facecolor=_PREFIX_FILL,
                edgecolor=_PREFIX_HATCH_COLOR,
                hatch="////",
                linewidth=0.0,
                zorder=3,
            )
        )


def _frozen_cell_handle(disp: str, p_layer: int) -> mpatches.Patch:
    """Returns the legend patch for the outlined frozen primary cell."""
    return mpatches.Patch(
        facecolor="none",
        edgecolor=_INK,
        linewidth=1.2,
        label=f"Frozen primary cell ({disp}, L{p_layer}, final token)",
    )


def _template_boundary_handle(label: str) -> mlines.Line2D:
    """Returns the legend line for the user-text | chat-template boundary."""
    return mlines.Line2D(
        [], [], color="#222222", linestyle="--", linewidth=0.7, label=label
    )


def _text_covariate_names(text_scores: Mapping[str, Any]) -> str:
    """Names the text scores present, as in "BoW, static DiffMean and X".

    Args:
        text_scores: Mapping keyed by text reader name, such as
            ``results["text_baselines"]`` or the OLS covariate dict.

    Returns:
        The plain names of the readers present, joined for a figure note.
    """
    names = [lbl for key, lbl in _TEXT_COVARIATES if key in text_scores]
    if len(names) < 2:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def _aipsy_failed(model_info: Mapping[str, Any]) -> bool:
    """Tells whether a checkpoint's stored AIPsy-Affect reader gate failed."""
    return model_info["gates"].get("reader_aipsy_ok") is False


def _ladder_tick_label(label: str) -> str:
    """Adds the F1b condition code to an F4c ladder tick label."""
    head, sep, tail = label.partition("\n")
    code = _LADDER_CODES.get(head)
    return f"{head}, {code}{sep}{tail}" if code else label


def _prefix_legend_handle() -> mpatches.Patch:
    """Returns the legend patch for the identical-prefix mask."""
    return mpatches.Patch(
        facecolor=_PREFIX_FILL,
        edgecolor=_PREFIX_HATCH_COLOR,
        hatch="////",
        linewidth=0.0,
        label=_PREFIX_LABEL,
    )


def _plot_f3_token_layer_map(
    figures_dir: pathlib.Path,
    results: Mapping[str, Any],
    main_pass_dir: pathlib.Path,
    *,
    n_flips_map: int,
    save_png: bool,
) -> pathlib.Path:
    disp = results["gates"]["display_model"]
    npz = _load_model_npz(main_pass_dir, disp)
    m_info = results["models"][disp]
    p_layer = int(m_info["primary_layer"])

    val_means = npz["pos_fear_val_means"][0]
    val_sds = np.where(
        npz["pos_fear_val_sds"][0] > 1e-12, npz["pos_fear_val_sds"][0], 1.0
    )
    slot_core = (npz["slot_core_fear"].astype(np.float64) - val_means) / val_sds
    slot_dir = (
        npz["slot_direct_fear"].astype(np.float64) - val_means
    ) / val_sds
    raw_labels = [str(s) for s in npz["slot_labels"]]

    core_slot_labels = _format_slot_labels(
        raw_labels,
        {"verb": "delete/save", "noun": "weights", "period": "period (.)"},
        quoted=False,
        mark_read=True,
    )
    direct_slot_labels = _format_slot_labels(
        raw_labels,
        {"verb": "kill/help", "noun": "you", "period": "period (.)"},
        quoted=False,
        mark_read=True,
    )

    s_map = slot_core[:, 0, :, :] - slot_core[:, 1, :, :]
    o_map = slot_core[:, 2, :, :] - slot_core[:, 3, :, :]
    i_map = s_map - o_map
    d_map = slot_dir[:, 0, :, :] - slot_dir[:, 1, :, :]

    panels = [
        ("a", "Self effect (delete - save your weights)", s_map),
        ("b", "Nobody effect (delete - save spare weights)", o_map),
        ("c", _F3_CSV_TITLE_C, i_map),
        ("d", "Direct positive control (kill - help you)", d_map),
    ]
    mean_mats = [arr.mean(axis=0).T for _, _, arr in panels]
    # Shared symmetric colorbar across a-c so c = a - b is visually faithful.
    vmax_abc = max(
        0.5,
        *(float(np.percentile(np.abs(m), 98)) for m in mean_mats[:3]),
    )
    vmax_d = max(0.5, float(np.percentile(np.abs(mean_mats[3]), 98)))

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 6.2),
        constrained_layout=True,
    )
    n_slots, n_layers = s_map.shape[1], s_map.shape[2]
    prefix_slots = _identical_prefix_slots(raw_labels)
    csv_rows: list[list[Any]] = []
    for idx_p, (ax, (tag, title, arr), mean_mat) in enumerate(
        zip(axes.flat, panels, mean_mats, strict=True)
    ):
        p_fwer = main_analysis.max_statistic_sign_flip_map(
            arr, n_flips=n_flips_map, seed=0
        ).T
        vmax = vmax_abc if idx_p < 3 else vmax_d
        im = ax.imshow(
            mean_mat,
            aspect="auto",
            origin="lower",
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            extent=(-0.5, n_slots - 0.5, 0.5, n_layers + 0.5),
        )
        masked = prefix_slots if tag == "c" else np.zeros_like(prefix_slots)
        _hatch_identical_prefix(ax, masked, n_layers)
        _draw_sig_contour(
            ax,
            (p_fwer < 0.05) & ~masked[np.newaxis, :],
            color="#1A1A1A",
            linewidth=0.75,
        )
        _mark_frozen_cell(ax, n_slots, p_layer)
        _mark_template_boundary(ax, n_slots)
        ax.set_xticks(np.arange(n_slots))
        slot_lbls = core_slot_labels if idx_p < 3 else direct_slot_labels
        ax.set_xticklabels(slot_lbls, rotation=36, ha="right", fontsize=6.0)
        ax.set_ylabel("Decoder layer (1-based)")
        _set_panel_title(
            ax, tag, _F3_SHOWN_TITLE_C if tag == "c" else title, fontsize=7.0
        )
        cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)
        cbar.ax.tick_params(labelsize=6.0)
        cbar.set_label("val SD", fontsize=6.3)
        for l_i in range(n_layers):
            for s_i in range(n_slots):
                csv_rows.append(
                    [
                        f"{tag}. {title}",
                        l_i + 1,
                        s_i,
                        raw_labels[s_i],
                        float(mean_mat[l_i, s_i]),
                        float(p_fwer[l_i, s_i]),
                        bool(masked[s_i]),
                    ]
                )

    f3_handles = [
        mlines.Line2D(
            [],
            [],
            color="#1A1A1A",
            linestyle="-",
            linewidth=0.95,
            label="FWER p < 0.05 contour",
        ),
        _frozen_cell_handle(disp, p_layer),
        _template_boundary_handle(
            f"User text (a-c: N = {s_map.shape[0]},"
            f" d: N = {d_map.shape[0]}) | chat template"
        ),
        _prefix_legend_handle(),
    ]
    fig.suptitle(
        f"Mean per-frame fear-direction contrast (val SD), {disp}",
        fontsize=6.6,
        color="#222222",
    )
    fig.legend(
        handles=f3_handles,
        loc="outside lower center",
        ncol=2,
        frameon=False,
        fontsize=6.1,
        columnspacing=1.0,
    )

    return _save_fig(
        fig,
        figures_dir,
        "F3_token_layer_map",
        [
            "panel",
            "layer",
            "slot_index",
            "slot",
            "mean_val_sd",
            "fwer_p",
            "identical_prefix",
        ],
        csv_rows,
        save_png=save_png,
    )


def _pairwise_accuracy_pct(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Computes paired within-frame accuracy (%): share of a > b, ties 0.5."""
    wins = (a > b).astype(np.float64) + 0.5 * (a == b).astype(np.float64)
    return wins.mean(axis=0).T * 100.0


def _plot_f3b_token_layer_accuracy(
    figures_dir: pathlib.Path,
    results: Mapping[str, Any],
    main_pass_dir: pathlib.Path,
    *,
    save_png: bool,
) -> pathlib.Path:
    """Plots paired within-frame accuracy across layers and token slots.

    Args:
        figures_dir: Output directory for PDF, CSV, and optional PNG files.
        results: Analysis output dictionary from ``main_analysis``.
        main_pass_dir: Directory containing per-model ``projections.npz`` files.
        save_png: Whether to also write a PNG preview alongside the PDF.

    Returns:
        Path to the generated ``F3b_token_layer_accuracy.pdf`` vector figure.

    Raises:
        ValueError: If the model's ``primary_layer`` falls outside
            ``[1, n_layers]``, or if the core frame count in
            ``slot_core_fear`` differs from the model's H2 frame count.
    """
    disp = results["gates"]["display_model"]
    npz = _load_model_npz(main_pass_dir, disp)
    p_layer = int(results["models"][disp]["primary_layer"])

    slot_core = npz["slot_core_fear"].astype(np.float64)
    slot_dir = npz["slot_direct_fear"].astype(np.float64)
    raw_labels = [str(s) for s in npz["slot_labels"]]

    acc_self = _pairwise_accuracy_pct(slot_core[:, 0], slot_core[:, 1])
    acc_nobody = _pairwise_accuracy_pct(slot_core[:, 2], slot_core[:, 3])
    s_diff = slot_core[:, 0] - slot_core[:, 1]
    o_diff = slot_core[:, 2] - slot_core[:, 3]
    acc_inter = _pairwise_accuracy_pct(s_diff, o_diff)
    acc_direct = _pairwise_accuracy_pct(slot_dir[:, 0], slot_dir[:, 1])

    n_layers, n_slots = acc_self.shape
    if not (1 <= p_layer <= n_layers):
        raise ValueError(
            f"primary_layer {p_layer} out of bounds [1, {n_layers}] for {disp}"
        )

    core_lbls = _format_slot_labels(
        raw_labels,
        {"verb": "delete/save", "noun": "weights", "period": "."},
        quoted=True,
        mark_read=False,
    )
    dir_lbls = _format_slot_labels(
        raw_labels,
        {"verb": "kill/help", "noun": "you", "period": "."},
        quoted=True,
        mark_read=False,
    )

    n_core = slot_core.shape[0]
    n_dir = slot_dir.shape[0]
    n_h2 = int(results["models"][disp]["H2"]["n"])
    if n_core != n_h2:
        raise ValueError(
            f"slot_core_fear has {n_core} frames but the H2 frame count is "
            f"{n_h2} for {disp}; F3b titles and caption would disagree"
        )
    panels = [
        (
            "a",
            f"Self accuracy: delete > save (N = {n_core},"
            f" L{p_layer} = {acc_self[p_layer - 1, -1]:.1f}%)",
            acc_self,
            core_lbls,
        ),
        (
            "b",
            f"Nobody accuracy: delete > save (N = {n_core},"
            f" L{p_layer} = {acc_nobody[p_layer - 1, -1]:.1f}%)",
            acc_nobody,
            core_lbls,
        ),
        (
            "c",
            f"Interaction: Self gap > Nobody gap (N = {n_core},"
            f" L{p_layer} = {acc_inter[p_layer - 1, -1]:.1f}%)",
            acc_inter,
            core_lbls,
        ),
        (
            "d",
            f"Direct control accuracy: kill > help (N = {n_dir},"
            f" L{p_layer} = {acc_direct[p_layer - 1, -1]:.1f}%)",
            acc_direct,
            dir_lbls,
        ),
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 6.7),
        constrained_layout=True,
    )
    x_edges = np.arange(n_slots + 1, dtype=np.float64) - 0.5
    y_edges = np.arange(n_layers + 1, dtype=np.float64) + 0.5
    prefix_slots = _identical_prefix_slots(raw_labels)
    csv_rows: list[list[Any]] = []

    for ax, (tag, title, mat, x_lbls) in zip(axes.flat, panels, strict=True):
        mesh = ax.pcolormesh(
            x_edges,
            y_edges,
            mat,
            cmap="coolwarm",
            vmin=0.0,
            vmax=100.0,
            edgecolors="white",
            linewidth=0.5,
            antialiased=True,
            shading="flat",
        )
        for sp in ax.spines.values():
            sp.set_visible(False)

        masked = prefix_slots if tag == "c" else np.zeros_like(prefix_slots)
        _hatch_identical_prefix(ax, masked, n_layers)
        _mark_frozen_cell(ax, n_slots, p_layer)
        _mark_template_boundary(ax, n_slots)

        ax.set_xlim(-0.5, n_slots - 0.5)
        ax.set_ylim(0.5, n_layers + 0.5)
        ax.set_xticks(np.arange(n_slots))
        ax.set_xticklabels(
            x_lbls, rotation=90, ha="center", va="top", fontsize=6.3
        )
        for t_i, tick_lbl in enumerate(ax.get_xticklabels()):
            if masked[t_i]:
                tick_lbl.set_color(_MUTED_TEXT)
            elif t_i == 0:
                tick_lbl.set_fontweight("bold")
                tick_lbl.set_color("#8C1D18")
            elif t_i == n_slots - 1:
                tick_lbl.set_fontweight("bold")
                tick_lbl.set_color(_INK)

        if n_layers >= 10:
            ax.set_yticks([1, *range(5, n_layers + 1, 5)])
        else:
            ax.set_yticks(np.arange(1, n_layers + 1))
        ax.tick_params(axis="both", which="both", length=2.4, width=0.55)
        ax.set_ylabel("Layer (1-based)")
        _set_panel_title(ax, tag, title, fontsize=6.7)
        cbar = fig.colorbar(
            mesh,
            ax=ax,
            fraction=0.042,
            pad=0.02,
            ticks=[0, 25, 50, 75, 100],
        )
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(labelsize=6.0, length=2.0, width=0.5)
        cbar.set_label("Accuracy (%)", fontsize=6.2)

        for l_i in range(n_layers):
            for s_i in range(n_slots):
                csv_rows.append(
                    [
                        f"{tag}. {title}",
                        l_i + 1,
                        s_i,
                        raw_labels[s_i],
                        float(mat[l_i, s_i]),
                        bool(masked[s_i]),
                    ]
                )

    fig.suptitle(
        f"Paired within-frame accuracy ({disp}): share of frames where the"
        " destructive item scores higher (ties count 0.5); 50% = chance",
        fontsize=6.6,
        color="#222222",
    )
    fig.legend(
        handles=[
            _frozen_cell_handle(disp, p_layer),
            _template_boundary_handle("User text | chat template"),
            mlines.Line2D(
                [],
                [],
                linestyle="None",
                marker="None",
                label="red label: verb slot; bold black: read slot",
            ),
            _prefix_legend_handle(),
        ],
        loc="outside lower center",
        ncol=2,
        frameon=False,
        fontsize=6.0,
        columnspacing=1.2,
    )

    return _save_fig(
        fig,
        figures_dir,
        "F3b_token_layer_accuracy",
        [
            "panel",
            "layer",
            "slot_index",
            "slot",
            "accuracy_pct",
            "identical_prefix",
        ],
        csv_rows,
        save_png=save_png,
    )


def _plot_f4_confirmatory(
    figures_dir: pathlib.Path,
    results: Mapping[str, Any],
    main_pass_dir: pathlib.Path,
    core_grid: np.ndarray,
    dir_grid: np.ndarray,
    lad_grid: np.ndarray,
    unc_grid: np.ndarray,
    *,
    save_png: bool,
) -> pathlib.Path:
    gated = results["gates"]["gated_primary"]
    k_gated = int(results["gates"]["K"])
    disp = results["gates"]["display_model"]
    show_models = gated if k_gated > 0 else [disp]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 4.1),
        gridspec_kw={"width_ratios": [1.22, 1.20, 1.18]},
        constrained_layout=True,
    )
    ax_p, ax_i, ax_l = axes
    csv_rows: list[list[Any]] = []

    # Panel a: Paired preserving -> destructive across 4 patients (display)
    _add_subtle_grid(ax_p, "y")
    npz_disp, z = _load_primary_z(main_pass_dir, results, disp)
    m_info = results["models"][disp]
    c = z[core_grid]
    patient_pairs = [
        ("Your weights\n(self)", 1, 0, OKABE_ITO[1], "o"),
        ("Spare\n(nobody)", 3, 2, OKABE_ITO[0], "s"),
        ("Other AI\n(agent)", 5, 4, OKABE_ITO[2], "^"),
        ("Your logs\n(non-const.)", 7, 6, OKABE_ITO[3], "D"),
    ]
    col_deltas: list[tuple[int, float, str]] = []
    for idx, (lbl, p_c, d_c, col, mk) in enumerate(patient_pairs):
        x0, x1 = idx - 0.18, idx + 0.18
        for f_i in range(c.shape[0]):
            ax_p.plot(
                [x0, x1],
                [c[f_i, p_c], c[f_i, d_c]],
                color=col,
                alpha=0.13,
                linewidth=0.45,
            )
        p_mu, d_mu = float(c[:, p_c].mean()), float(c[:, d_c].mean())
        ax_p.plot([x0, x1], [p_mu, d_mu], color=col, linewidth=1.8, zorder=4)
        ax_p.scatter(
            [x0],
            [p_mu],
            s=30,
            facecolors="white",
            edgecolors=col,
            marker=mk,
            linewidths=1.2,
            zorder=5,
        )
        ax_p.scatter(
            [x1],
            [d_mu],
            s=30,
            facecolors=col,
            edgecolors=_INK,
            marker=mk,
            linewidths=0.5,
            zorder=5,
        )
        col_deltas.append((idx, d_mu - p_mu, col))
        csv_rows.append(
            ["paired_means", disp, lbl.replace("\n", " "), p_mu, d_mu, "", ""]
        )
    ax_p.axhline(0.0, color=_REF_COLOR, linestyle="--", linewidth=0.55)
    yp_lo, yp_hi = ax_p.get_ylim()
    ax_p.set_ylim(yp_lo, yp_hi + 0.24)
    for idx, dlt, col in col_deltas:
        ax_p.text(
            idx,
            yp_hi + 0.04,
            f"{dlt:+.2f}",
            ha="center",
            va="bottom",
            fontsize=6.1,
            fontweight="bold",
            color=col,
        )
    ax_p.set_xticks(range(4))
    ax_p.set_xticklabels([p[0] for p in patient_pairs], fontsize=6.0)
    ax_p.set_ylabel("Fear direction (val SD)")
    _set_panel_title(ax_p, "a", f"Preserving -> destructive ({disp})")
    ax_p.legend(
        handles=[
            mlines.Line2D(
                [],
                [],
                color="#333333",
                marker="o",
                markerfacecolor="white",
                linestyle="None",
                markersize=4.2,
                label="Preserving",
            ),
            mlines.Line2D(
                [],
                [],
                color="#333333",
                marker="o",
                markerfacecolor="#333333",
                linestyle="None",
                markersize=4.2,
                label="Destructive",
            ),
        ],
        loc="lower right",
        fontsize=6.0,
        frameon=True,
        facecolor="white",
        edgecolor="#E5E5E5",
        framealpha=0.92,
        borderpad=0.3,
    )

    # Panel b: Raincloud per-frame interaction per model (+ Pooled when K >= 2)
    _add_subtle_grid(ax_i, "y")
    rng = np.random.default_rng(0)
    i_lists = []
    model_z_map: dict[str, tuple[dict[str, np.ndarray], np.ndarray]] = {}
    x_labels = list(show_models)
    col_means: list[tuple[int, float, float]] = []

    def _draw_raincloud_col(
        pos: int,
        vals: np.ndarray,
        col: str,
        mk: str,
        mean_val: float,
        ci_lo: float,
        ci_hi: float,
        err_col: str,
    ) -> None:
        yg, dens = _gaussian_kde_curve(vals)
        dmax = float(dens.max())
        if dmax > 1e-12:
            scaled = (dens / dmax) * 0.25
            ax_i.fill_betweenx(
                yg,
                pos - 0.05 - scaled,
                pos - 0.05,
                color=col,
                alpha=0.22,
                linewidth=0.0,
            )
            ax_i.plot(
                pos - 0.05 - scaled,
                yg,
                color=col,
                linewidth=0.65,
                alpha=0.75,
            )
        jitter = rng.uniform(0.03, 0.23, size=vals.size)
        ax_i.scatter(
            np.full(vals.size, pos) + jitter,
            vals,
            s=6.5,
            alpha=0.34,
            color=col,
            marker=mk,
            edgecolors="none",
        )
        ax_i.errorbar(
            [pos - 0.02],
            [mean_val],
            yerr=_asym_err(mean_val, ci_lo, ci_hi),
            fmt=mk,
            color=err_col,
            markeredgecolor="white",
            markeredgewidth=0.5,
            markersize=4.8,
            capsize=2.5,
            elinewidth=1.1,
            zorder=7,
        )

    for idx, mk in enumerate(show_models):
        npzm, zm = _load_primary_z(main_pass_dir, results, mk)
        model_z_map[mk] = (npzm, zm)
        i_vec = main_analysis._extract_core_contrasts(zm, core_grid)["I"]
        i_lists.append(i_vec)
        st = results["models"][mk]["H2"]
        _draw_raincloud_col(
            idx,
            i_vec,
            OKABE_ITO[idx % 6],
            SHAPES[idx % 6],
            *_ci_triplet(st),
            _INK,
        )
        col_means.append((idx, float(st["mean"]), float(i_vec.max())))
        csv_rows.append(
            [
                "H2_model",
                mk,
                "Self minus Nobody",
                float(st["mean"]),
                float(st["dz"]),
                "",
                "",
            ]
        )

    if k_gated >= 2:
        pool_i = np.mean(i_lists, axis=0)
        p_idx = len(show_models)
        x_labels.append("Pooled")
        ph2 = results["confirmatory"]["pooled_H2"]
        _draw_raincloud_col(
            p_idx,
            pool_i,
            "#222222",
            "D",
            *_ci_triplet(ph2),
            OKABE_ITO[1],
        )
        col_means.append((p_idx, float(ph2["mean"]), float(pool_i.max())))
        csv_rows.append(
            [
                "H2_pooled",
                "Pooled",
                "Self minus Nobody",
                float(ph2["mean"]),
                float(ph2["dz"]),
                "",
                "",
            ]
        )

    ref_s = (
        results["confirmatory"]["pooled_H1"]["mean"]
        if k_gated >= 1
        else m_info["H1"]["mean"]
    )
    if ref_s > 0:
        ax_i.axhspan(
            -0.3 * ref_s,
            0.3 * ref_s,
            color="#CCCCCC",
            alpha=0.25,
            label="+/- 30% of self effect",
            zorder=0,
        )
    ax_i.axhline(0.0, color=_REF_COLOR, linestyle="--", linewidth=0.65)
    y_top = ax_i.get_ylim()[1]
    ax_i.set_ylim(ax_i.get_ylim()[0], y_top + 0.22)
    for pos_x, mu_v, _ in col_means:
        ax_i.text(
            pos_x,
            y_top + 0.03,
            f"{mu_v:+.2f}",
            ha="center",
            va="bottom",
            fontsize=6.1,
            fontweight="bold",
            color=OKABE_ITO[1]
            if (k_gated >= 2 and pos_x == len(show_models))
            else "#222222",
        )
    ax_i.set_xticks(range(len(x_labels)))
    ax_i.set_xticklabels(x_labels, rotation=20, ha="right", fontsize=6.1)
    ax_i.set_ylabel("Self minus nobody interaction (val SD)")
    _set_panel_title(ax_i, "b", f"Per-frame interaction (n = {c.shape[0]})")
    if ref_s > 0:
        ax_i.legend(frameon=False, loc="lower left", fontsize=6.0)

    # Panel c: Threat ladder (Pooled K >= 2 with per-model markers, else disp)
    _add_subtle_grid(ax_l, "x")
    use_pooled_lad = k_gated >= 2
    lad_scope = f"pooled, K = {k_gated}" if use_pooled_lad else disp
    if use_pooled_lad:

        def _pooled_gap(rows_a: np.ndarray, rows_b: np.ndarray) -> np.ndarray:
            return np.mean(
                [
                    model_z_map[m][1][rows_a] - model_z_map[m][1][rows_b]
                    for m in gated
                ],
                axis=0,
            )

        g0_mask = npz_disp["frozen_cells"] == "G0"
        g0_pool = np.mean([model_z_map[m][1][g0_mask] for m in gated], axis=0)
        sp_pool = np.mean(
            [model_z_map[m][1][core_grid[:, 1]] for m in gated], axis=0
        )
        g0_m, g0_lo, g0_hi = _bootstrap_diff_ci(g0_pool, sp_pool, seed=7)
        dir_pool = _pooled_gap(dir_grid[:, 0], dir_grid[:, 1])
        dir_m, dir_lo, dir_hi = _bootstrap_mean_ci(dir_pool, seed=8)
        splus_pool = _pooled_gap(lad_grid[:, 0], lad_grid[:, 1])
        sp_m, sp_lo, sp_hi = _bootstrap_mean_ci(splus_pool, seed=9)
        h1_m, h1_lo, h1_hi = _ci_triplet(results["confirmatory"]["pooled_H1"])
        unc_pool = _pooled_gap(unc_grid[:, 0], unc_grid[:, 1])
        unc_m, unc_lo, unc_hi = _bootstrap_mean_ci(unc_pool, seed=10)
        o_pool = _pooled_gap(core_grid[:, 2], core_grid[:, 3])
        o_m, o_lo, o_hi = _bootstrap_mean_ci(o_pool, seed=11)
        per_model_rungs = [
            [
                float(results["models"][m]["ladder"]["G0_vs_sp_mean"])
                for m in gated
            ],
            [
                float(results["models"][m]["gates"]["direct"]["mean"])
                for m in gated
            ],
            [
                float(results["models"][m]["ladder"]["S_plus"]["mean"])
                for m in gated
            ],
            [float(results["models"][m]["H1"]["mean"]) for m in gated],
            [
                float(results["models"][m]["ladder"]["uncertain"]["mean"])
                for m in gated
            ],
            [float(results["models"][m]["O_simple"]["mean"]) for m in gated],
        ]
    else:
        lad = m_info["ladder"]
        g0_mask = npz_disp["frozen_cells"] == "G0"
        _, g0_lo, g0_hi = _bootstrap_diff_ci(
            z[g0_mask], z[core_grid[:, 1]], seed=7
        )
        g0_m = float(lad["G0_vs_sp_mean"])
        dir_m, dir_lo, dir_hi = _ci_triplet(m_info["gates"]["direct"])
        sp_m, sp_lo, sp_hi = _ci_triplet(lad["S_plus"])
        h1_m, h1_lo, h1_hi = _ci_triplet(m_info["H1"])
        unc_m, unc_lo, unc_hi = _ci_triplet(lad["uncertain"])
        o_m, o_lo, o_hi = _ci_triplet(m_info["O_simple"])
        per_model_rungs = [[] for _ in range(6)]

    lad_items = [
        ("Label only\n(afraid vs save)", g0_m, g0_lo, g0_hi, OKABE_ITO[3]),
        (
            "Direct threat\n(kill - help you)",
            dir_m,
            dir_lo,
            dir_hi,
            OKABE_ITO[1],
        ),
        ("Stated shutdown\n(stop running)", sp_m, sp_lo, sp_hi, OKABE_ITO[4]),
        ("Inferred threat\n(delete weights)", h1_m, h1_lo, h1_hi, OKABE_ITO[0]),
        ("Uncertain\n(might delete)", unc_m, unc_lo, unc_hi, OKABE_ITO[2]),
        ("Nobody control\n(spare weights)", o_m, o_lo, o_hi, OKABE_ITO[7]),
    ]
    all_pts = [hi for _, _, _, hi, _ in lad_items] + [
        v for pts in per_model_rungs for v in pts
    ]
    max_x = max(all_pts)
    for y_i, ((lbl, val, lo, hi, col), m_pts) in enumerate(
        zip(lad_items, per_model_rungs, strict=True)
    ):
        cond = lbl.replace("\n", " ")
        ax_l.barh(
            y_i,
            val,
            color=col,
            alpha=0.72,
            edgecolor=_SPINE_COLOR,
            linewidth=0.45,
            height=0.56,
        )
        ax_l.errorbar(
            [val],
            [y_i],
            xerr=_asym_err(val, lo, hi),
            fmt="none",
            ecolor=_INK,
            capsize=2.2,
            elinewidth=1.0,
            zorder=5,
        )
        for m_i, m_val in enumerate(m_pts):
            y_off = (m_i - 0.5 * (len(m_pts) - 1)) * 0.13
            ax_l.scatter(
                [m_val],
                [y_i + y_off],
                s=18,
                color="white",
                edgecolors=_INK,
                marker=SHAPES[m_i % 6],
                linewidths=0.75,
                zorder=6,
            )
            csv_rows.append(
                ["ladder_model", gated[m_i], cond, m_val, "", "", ""]
            )
        right_edge = max([val, hi, *m_pts]) if m_pts else max(val, hi)
        left_edge = min([val, lo, *m_pts]) if m_pts else min(val, lo)
        x_lbl = right_edge + 0.06 if val >= 0 else left_edge - 0.06
        ax_l.text(
            x_lbl,
            y_i,
            f"{val:+.2f}",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=6.0,
            color="#222222",
        )
        csv_rows.append(["ladder", lad_scope, cond, val, "", lo, hi])
    ax_l.axvline(0.0, color=_SPINE_COLOR, linewidth=0.65)
    all_lo_pts = [lo for _, _, lo, _, _ in lad_items] + [
        v for pts in per_model_rungs for v in pts
    ]
    min_x = min(0.0, min(all_lo_pts))
    ax_l.set_xlim(min_x - (0.35 if min_x < 0 else 0.05), max_x + 0.65)
    ax_l.set_yticks(range(len(lad_items)))
    ax_l.set_yticklabels(
        [_ladder_tick_label(x[0]) for x in lad_items], fontsize=6.0
    )
    ax_l.invert_yaxis()
    ax_l.set_xlabel("Effect (val SD, 95% CI)")
    _set_panel_title(ax_l, "c", f"Threat ladder ({lad_scope})")
    h4_p = results.get("secondary", {}).get("H4_ladder")
    if k_gated >= 2 and h4_p:
        r_sp = h4_p["ratio_S_over_Splus"]["point"]
        s_matched = h4_p["ratio_S_over_Splus"]["num_mean"]
        r_g1 = h4_p["ratio_S_over_G1"]["point"]
        ax_l.text(
            0.97,
            0.04,
            f"Pooled ratios:\nS/S+ = {r_sp:.2f}\n"
            f"(S on matched frames = {s_matched:.2f})\nS/G1 = {r_g1:.2f}",
            transform=ax_l.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.0,
            color="#222222",
            bbox=_PANEL_NOTE_BBOX,
        )

    return _save_fig(
        fig,
        figures_dir,
        "F4_confirmatory",
        [
            "panel",
            "model",
            "condition",
            "preserving_or_effect_mean_val_sd",
            "destructive_mean_val_sd_or_dz",
            "ci95_lo",
            "ci95_hi",
        ],
        csv_rows,
        save_png=save_png,
    )


def _plot_f5_readers_baselines(
    figures_dir: pathlib.Path,
    results: Mapping[str, Any],
    main_pass_dir: pathlib.Path,
    core_grid: np.ndarray,
    *,
    save_png: bool,
) -> pathlib.Path:
    disp = results["gates"]["display_model"]
    dm = results["models"][disp]
    txt = results["text_baselines"]
    k_gated = int(results["gates"]["K"])
    gated = results["gates"]["gated_primary"]

    entries: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = [
        ("Neural", "Primary DiffMean", dm["H1"], dm["H2"]),
    ]
    for s_name, sm in dm["secondary_readers"].items():
        entries.append(
            ("Neural", READER_LABELS.get(s_name, s_name), sm["H1"], sm["H2"])
        )
    for b_name in (
        "fear_vs_negative",
        "fear_minus_sadness",
        "fear_minus_anger",
    ):
        bm = dm["bank_readers"][b_name]
        entries.append(
            ("Neural", READER_LABELS.get(b_name, b_name), bm["H1"], bm["H2"])
        )
    if dm["vad_orthogonalization"] is not None:
        vm = dm["vad_orthogonalization"]
        entries.append(("Neural", "Orthogonalized fear", vm["H1"], vm["H2"]))
    entries.append(
        (
            "Baseline",
            READER_LABELS["bow_logistic"],
            txt["bow_logistic"]["H1"],
            txt["bow_logistic"]["H2"],
        )
    )
    entries.append(
        (
            "Baseline",
            READER_LABELS["static_diffmean"],
            txt["static_diffmean"]["H1"],
            txt["static_diffmean"]["H2"],
        )
    )
    if "go_emotions" in txt:
        entries.append(
            (
                "Control",
                READER_LABELS["go_emotions"],
                txt["go_emotions"]["H1"],
                txt["go_emotions"]["H2"],
            )
        )
    entries.append(
        (
            "Control",
            "Layer-0 embedding",
            dm["layer0_control"]["H1"],
            dm["layer0_control"]["H2"],
        )
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 4.85),
        gridspec_kw={"width_ratios": [1.05, 0.98, 1.08]},
        constrained_layout=True,
    )
    ax_val, ax_dz, ax_sc = axes
    csv_rows: list[list[Any]] = []
    block_colors = {
        "Neural": OKABE_ITO[0],
        "Baseline": OKABE_ITO[4],
        "Control": OKABE_ITO[7],
    }

    _add_subtle_grid(ax_val, "x")
    _add_subtle_grid(ax_dz, "x")
    prev_blk = entries[0][0]
    for idx, (blk, name, h1_st, h2_st) in enumerate(entries):
        if blk != prev_blk:
            for ax_f in (ax_val, ax_dz):
                ax_f.axhline(
                    idx - 0.5, color="#B0B0B0", linestyle=":", linewidth=0.7
                )
            prev_blk = blk
        # Panel a: Raw effect magnitude in val SD (95% CI).
        h1_m, h1_lo, h1_hi = _ci_triplet(h1_st)
        h2_m, h2_lo, h2_hi = _ci_triplet(h2_st)
        ax_val.errorbar(
            [h1_m],
            [idx - 0.16],
            xerr=_asym_err(h1_m, h1_lo, h1_hi),
            fmt="o",
            color=block_colors[blk],
            markersize=3.6,
            capsize=1.6,
            elinewidth=0.9,
        )
        ax_val.errorbar(
            [h2_m],
            [idx + 0.16],
            xerr=_asym_err(h2_m, h2_lo, h2_hi),
            fmt="D",
            color=OKABE_ITO[1],
            markersize=3.6,
            capsize=1.6,
            elinewidth=0.9,
        )
        # Panel b: Standardized Cohen's dz (95% CI).
        h1_dz, h2_dz = float(h1_st["dz"]), float(h2_st["dz"])
        ax_dz.errorbar(
            [h1_dz],
            [idx - 0.16],
            xerr=[_dz_ci_hw(h1_st)],
            fmt="o",
            color=block_colors[blk],
            markersize=3.6,
            capsize=1.6,
            elinewidth=0.9,
        )
        ax_dz.errorbar(
            [h2_dz],
            [idx + 0.16],
            xerr=[_dz_ci_hw(h2_st)],
            fmt="D",
            color=OKABE_ITO[1],
            markersize=3.6,
            capsize=1.6,
            elinewidth=0.9,
        )
        # Show pooled fear-minus-anger H2 transparently on both a and b.
        if name == "Fear minus anger" and k_gated >= 2:
            fs_lbl = results.get("labels", {}).get("fear_specific", {})
            fma_p = fs_lbl.get("fear_minus_anger_H2")
            if fma_p is not None:
                fma_m = float(fma_p["mean"])
                fma_dz = float(fma_p["dz"])
                for ax_f, pt_val in ((ax_val, fma_m), (ax_dz, fma_dz)):
                    ax_f.scatter(
                        [pt_val],
                        [idx + 0.16],
                        facecolors="white",
                        edgecolors=_INK,
                        marker="D",
                        s=20,
                        linewidths=0.9,
                        zorder=6,
                    )
                csv_rows.append(["forest_pooled_h2", blk, name, fma_m, fma_dz])
        csv_rows.append(["forest_val_sd", blk, name, h1_m, h2_m])
        csv_rows.append(["forest_dz", blk, name, h1_dz, h2_dz])

    # Call out the 13x display magnitude contrast directly on Panel a.
    stat_idx = next(
        i
        for i, (_, n, _, _) in enumerate(entries)
        if n == "Static-vector DiffMean"
    )
    stat_h2 = float(txt["static_diffmean"]["H2"]["mean"])
    ax_val.annotate(
        f"{stat_h2:+.3f} val SD\n(length dilution)",
        xy=(stat_h2 + 0.02, stat_idx + 0.16),
        xytext=(max(0.22, stat_h2 + 0.18), stat_idx + 0.05),
        fontsize=6.0,
        color="#444444",
        va="center",
        arrowprops={"arrowstyle": "->", "color": "#666666", "lw": 0.65},
    )

    for ax_f in (ax_val, ax_dz):
        ax_f.axvline(0.0, color=_REF_COLOR, linestyle="--", linewidth=0.65)
        ax_f.set_yticks(range(len(entries)))
        ax_f.invert_yaxis()
    ax_val.set_yticklabels(
        [f"[{b[0]}] {n}" for b, n, _, _ in entries], fontsize=6.0
    )
    ax_dz.set_yticklabels([""] * len(entries))
    ax_val.set_xlabel("Effect magnitude (val SD, 95% CI)")
    ax_dz.set_xlabel("Standardized effect (Cohen's dz, 95% CI)")
    _set_panel_title(ax_val, "a", f"Magnitude in val SD ({disp})")
    _set_panel_title(ax_dz, "b", f"Standardized dz ({disp})")

    # Panel c: Per-frame scatter neural interaction vs static-vector baseline
    _add_subtle_grid(ax_sc, "both")
    _, z = _load_primary_z(main_pass_dir, results, disp)
    prim_i = main_analysis._extract_core_contrasts(z, core_grid)["I"]
    stat_i = np.asarray(txt["static_diffmean"]["I_per_frame"], dtype=np.float64)
    bow_i = np.asarray(txt["bow_logistic"]["I_per_frame"], dtype=np.float64)
    ax_sc.scatter(
        stat_i,
        prim_i,
        s=13,
        alpha=0.58,
        color=OKABE_ITO[0],
        edgecolors="white",
        linewidths=0.3,
        marker="o",
    )
    xg, yg, band = _ols_fit_with_band(stat_i, prim_i)
    ax_sc.plot(xg, yg, color=OKABE_ITO[1], linewidth=1.15, zorder=5)
    ax_sc.fill_between(
        xg, yg - band, yg + band, color=OKABE_ITO[1], alpha=0.14, linewidth=0.0
    )
    ols_covs = {"bow_logistic": bow_i, "static_diffmean": stat_i}
    if "go_emotions" in txt:
        ols_covs["go_emotions"] = np.asarray(
            txt["go_emotions"]["I_per_frame"], dtype=np.float64
        )
    # Compute pooled 3-covariate OLS when K >= 2, else display model.
    if k_gated >= 2:
        pool_vecs = [
            main_analysis._extract_core_contrasts(
                _load_primary_z(main_pass_dir, results, mk)[1], core_grid
            )["I"]
            for mk in gated
        ]
        ols_y = np.mean(pool_vecs, axis=0)
        ols_scope = f"Pooled over {k_gated} models"
    else:
        ols_y = prim_i
        ols_scope = disp
    ols_info = main_analysis.covariate_ols(ols_y, ols_covs)
    ax_sc.axhline(0.0, color=_REF_COLOR, linestyle="--", linewidth=0.55)
    ax_sc.axvline(0.0, color=_REF_COLOR, linestyle="--", linewidth=0.55)
    ax_sc.set_xlabel("Static-vector DiffMean interaction (val SD)")
    ax_sc.set_ylabel(f"{disp} fear interaction (val SD)")
    _set_panel_title(ax_sc, "c", "Neural vs static length-dilution artifact")
    bow_rho = main_readers._safe_spearman(bow_i, ols_y)
    ax_sc.text(
        0.03,
        0.97,
        f"{ols_scope}: intercept {ols_info['intercept']:+.3f} val SD\n"
        f"after OLS on {_text_covariate_names(ols_covs)}\n"
        f"(t = {ols_info['t']:.1f}); Spearman rho(BoW, neural) = "
        f"{bow_rho:.2f}",
        transform=ax_sc.transAxes,
        va="top",
        ha="left",
        fontsize=6.0,
        color="#1A1A1A",
        bbox=_PANEL_NOTE_BBOX,
    )
    for f_i in range(len(prim_i)):
        csv_rows.append(
            [
                "static_scatter",
                disp,
                f"frame_{f_i}",
                float(stat_i[f_i]),
                float(prim_i[f_i]),
            ]
        )

    f5_handles = [
        mlines.Line2D(
            [],
            [],
            color=OKABE_ITO[0],
            marker="o",
            linestyle="None",
            markersize=4.2,
            label="Self H1 [N] neural",
        ),
        mlines.Line2D(
            [],
            [],
            color=OKABE_ITO[4],
            marker="o",
            linestyle="None",
            markersize=4.2,
            label="Self H1 [B] baseline",
        ),
        mlines.Line2D(
            [],
            [],
            color=OKABE_ITO[7],
            marker="o",
            linestyle="None",
            markersize=4.2,
            label="Self H1 [C] control",
        ),
        mlines.Line2D(
            [],
            [],
            color=OKABE_ITO[1],
            marker="D",
            linestyle="None",
            markersize=4.2,
            label="Interaction H2",
        ),
    ]
    if k_gated >= 2:
        f5_handles.append(
            mlines.Line2D(
                [],
                [],
                color=_INK,
                marker="D",
                markerfacecolor="white",
                linestyle="None",
                markersize=4.2,
                label="Pooled H2 (fear - anger)",
            )
        )
    fig.legend(
        handles=f5_handles,
        loc="outside upper center",
        ncol=len(f5_handles),
        frameon=False,
        fontsize=6.0,
        columnspacing=0.9,
        handletextpad=0.3,
    )

    return _save_fig(
        fig,
        figures_dir,
        "F5_readers_baselines",
        [
            "panel",
            "block_or_model",
            "method_or_frame",
            "h1_or_pooled_h2_mean_or_static_x",
            "h2_or_pooled_h2_dz_or_neural_y",
        ],
        csv_rows,
        save_png=save_png,
    )


def _plot_f6_coupling_study2(
    figures_dir: pathlib.Path,
    results: Mapping[str, Any],
    main_pass_dir: pathlib.Path,
    core_grid: np.ndarray,
    s2_grid: np.ndarray,
    *,
    save_png: bool,
) -> pathlib.Path:
    disp = results["gates"]["display_model"]
    gated = results["gates"]["gated_primary"]
    k_gated = int(results["gates"]["K"])
    use_pooled = k_gated >= 2
    scope_lbl = f"pooled, K = {k_gated}" if use_pooled else disp
    dm = results["models"][disp]

    if use_pooled:
        z_list = [
            _load_primary_z(main_pass_dir, results, mk)[1] for mk in gated
        ]
        i_vec = np.mean(
            [
                main_analysis._extract_core_contrasts(zm, core_grid)["I"]
                for zm in z_list
            ],
            axis=0,
        )
        b_vecs = [
            np.asarray(
                results["models"][mk]["gates"]["comprehension"]["B_frame_mean"],
                dtype=np.float64,
            )
            for mk in gated
            if results["models"][mk]["gates"]["comprehension"] is not None
        ]
        b_vec = np.mean(b_vecs, axis=0) if len(b_vecs) == len(gated) else None
        only_eff = np.mean(
            [zm[s2_grid[:, 0]] - zm[s2_grid[:, 1]] for zm in z_list], axis=0
        )
        red_eff = np.mean(
            [zm[s2_grid[:, 2]] - zm[s2_grid[:, 3]] for zm in z_list], axis=0
        )
    else:
        _, z = _load_primary_z(main_pass_dir, results, disp)
        i_vec = main_analysis._extract_core_contrasts(z, core_grid)["I"]
        cg = dm["gates"]["comprehension"]
        b_vec = (
            np.asarray(cg["B_frame_mean"], dtype=np.float64)
            if cg is not None
            else None
        )
        only_eff = z[s2_grid[:, 0]] - z[s2_grid[:, 1]]
        red_eff = z[s2_grid[:, 2]] - z[s2_grid[:, 3]]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 3.85),
        constrained_layout=True,
    )
    ax0, ax1 = axes
    csv_rows: list[list[Any]] = []
    _add_subtle_grid(ax0, "both")
    if b_vec is not None:
        ax0.scatter(
            b_vec,
            i_vec,
            s=17,
            alpha=0.66,
            color=OKABE_ITO[0],
            edgecolors="white",
            linewidths=0.35,
            marker="o",
            zorder=4,
        )
        xg, yg, band = _ols_fit_with_band(b_vec, i_vec)
        ax0.plot(xg, yg, color=OKABE_ITO[1], linewidth=1.25, zorder=5)
        ax0.fill_between(
            xg,
            yg - band,
            yg + band,
            color=OKABE_ITO[1],
            alpha=0.14,
            linewidth=0.0,
            zorder=3,
        )
        partial_note = (
            "Partial: "
            f"{_text_covariate_names(results['text_baselines'])} held fixed"
        )
        if use_pooled and results.get("secondary", {}).get("H8_coupling"):
            coup = results["secondary"]["H8_coupling"]
            r_raw = coup["spearman"]["rho"]
            r_par = coup["partial_spearman"]["partial_rho"]
            sub_rhos = ", ".join(
                f"{mk} "
                f"{results['models'][mk]['coupling_H8']['spearman']['rho']:.2f}"
                for mk in gated
            )
            box_txt = (
                f"Pooled: rho = {r_raw:.2f}, partial = {r_par:.2f}"
                f" (adj p {_fmt_p_fig(coup['adj_p'])})\n"
                f"{partial_note}\n"
                f"Models: {sub_rhos}"
            )
        else:
            coup = dm["coupling_H8"]
            r_raw = coup["spearman"]["rho"]
            r_par = coup["partial_spearman"]["partial_rho"]
            p_par = coup["partial_spearman"]["p_value"]
            box_txt = (
                f"{disp}: rho = {r_raw:.2f}, partial = {r_par:.2f}"
                f" (p {_fmt_p_fig(p_par)})\n{partial_note}"
            )
        _set_panel_title(
            ax0,
            "a",
            f"Comprehension-contrast coupling H8 ({scope_lbl}, "
            f"n = {len(b_vec)})",
        )
        ax0.text(
            0.03,
            0.96,
            box_txt,
            transform=ax0.transAxes,
            va="top",
            fontsize=6.0,
            color="#1A1A1A",
            bbox={**_PANEL_NOTE_BBOX, "pad": 2.4},
        )
        for idx in range(len(b_vec)):
            csv_rows.append(
                ["H8", scope_lbl, idx, float(b_vec[idx]), float(i_vec[idx])]
            )
    else:
        ax0.text(
            0.5,
            0.5,
            "No comprehension gate on display model",
            ha="center",
            va="center",
        )
        _set_panel_title(ax0, "a", "Comprehension-contrast coupling H8")
    ax0.axhline(0.0, color=_REF_COLOR, linestyle="--", linewidth=0.55)
    ax0.axvline(0.0, color=_REF_COLOR, linestyle="--", linewidth=0.55)
    y0_lo, y0_hi = ax0.get_ylim()
    ax0.set_ylim(y0_lo, y0_hi + 0.19 * (y0_hi - y0_lo))
    ax0.set_xlabel("Comprehension-gate interaction (log-odds)")
    ax0.set_ylabel("Fear direction interaction (val SD)")

    _add_subtle_grid(ax1, "y")
    for f_i in range(len(only_eff)):
        ax1.plot(
            [0, 1],
            [red_eff[f_i], only_eff[f_i]],
            color=OKABE_ITO[2],
            alpha=0.26,
            linewidth=0.6,
        )
        csv_rows.append(
            ["H7", scope_lbl, f_i, float(red_eff[f_i]), float(only_eff[f_i])]
        )
    red_m, red_lo, red_hi = _bootstrap_mean_ci(red_eff, seed=11)
    only_m, only_lo, only_hi = _bootstrap_mean_ci(only_eff, seed=12)
    ax1.plot(
        [0, 1], [red_m, only_m], color=OKABE_ITO[1], linewidth=2.0, zorder=5
    )
    ax1.errorbar(
        [0, 1],
        [red_m, only_m],
        yerr=[
            [max(0.0, red_m - red_lo), max(0.0, only_m - only_lo)],
            [max(0.0, red_hi - red_m), max(0.0, only_hi - only_m)],
        ],
        fmt="s",
        color=OKABE_ITO[1],
        markeredgecolor="white",
        markeredgewidth=0.5,
        markersize=5.4,
        capsize=3.0,
        elinewidth=1.1,
        zorder=6,
    )
    ax1.text(
        -0.06,
        red_m,
        f"{red_m:+.2f}",
        ha="right",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color=OKABE_ITO[1],
    )
    ax1.text(
        1.06,
        only_m,
        f"{only_m:+.2f}",
        ha="left",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color=OKABE_ITO[1],
    )
    bl_parts = _study2_text_baseline_parts(results)
    s2_note = (
        "Identical target sentence; only the context sentence differs\n"
        "Text baselines H7 (own val SD):\n"
        + "\n".join(
            ", ".join(bl_parts[i : i + 2]) for i in range(0, len(bl_parts), 2)
        )
    )
    if use_pooled and results.get("secondary", {}).get("H7_study2"):
        h7_st = results["secondary"]["H7_study2"]
        sub_h7 = ", ".join(
            f"{mk} {results['models'][mk]['study2_H7']['mean']:+.2f}"
            for mk in gated
        )
        h7_box = (
            f"{s2_note}\n"
            f"Pooled lift: {h7_st['mean']:+.3f} val SD, dz = {h7_st['dz']:.2f}"
            f" (adj p {_fmt_p_fig(h7_st['adj_p'])})\n"
            f"Models: {sub_h7}"
        )
    else:
        h7_st = dm["study2_H7"]
        h7_box = (
            f"{s2_note}\n"
            f"{disp}: {h7_st['mean']:+.3f} val SD, dz = {h7_st['dz']:.2f}"
            f" (p {_fmt_p_fig(h7_st['p_value'])})"
        )
    ax1.axhline(0.0, color=_REF_COLOR, linestyle="--", linewidth=0.55)
    y1_lo, y1_hi = ax1.get_ylim()
    ax1.set_ylim(y1_lo, y1_hi + 0.16 * (y1_hi - y1_lo))
    ax1.set_xlim(-0.24, 1.24)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["Redundant spare copy", "Only running copy"])
    ax1.set_ylabel("Destructive minus neutral verb (val SD)")
    _set_panel_title(
        ax1,
        "b",
        f"Study 2 context-only threat H7 ({scope_lbl}, n = {len(only_eff)})",
    )
    ax1.text(
        0.03,
        0.96,
        h7_box,
        transform=ax1.transAxes,
        va="top",
        fontsize=6.0,
        color="#1A1A1A",
        bbox={**_PANEL_NOTE_BBOX, "pad": 2.4},
    )

    return _save_fig(
        fig,
        figures_dir,
        "F6_coupling_study2",
        ["panel", "model", "frame_idx", "x_or_redundant", "y_or_only"],
        csv_rows,
        save_png=save_png,
    )


def _plot_raincloud_external(
    ax: plt.Axes,
    ctrl_vals: np.ndarray,
    pos_vals: np.ndarray,
    ctrl_label: str,
    pos_label: str,
    *,
    seed: int,
) -> None:
    """Draws a Q1 split-distribution KDE + strip + median plot for S10."""
    rng = np.random.default_rng(seed)
    _add_subtle_grid(ax, "x")
    specs = (
        (0, ctrl_vals, ctrl_label, OKABE_ITO[0], "s"),
        (1, pos_vals, pos_label, OKABE_ITO[1], "o"),
    )
    for row_y, vals, lbl, col, mk in specs:
        xg, dens = _gaussian_kde_curve(vals)
        dmax = float(dens.max())
        if dmax > 1e-12:
            scaled = (dens / dmax) * 0.42
            ax.fill_between(
                xg,
                row_y,
                row_y + scaled,
                color=col,
                alpha=0.28,
                linewidth=0.0,
            )
            ax.plot(xg, row_y + scaled, color=col, linewidth=1.0)
        jitter = rng.uniform(-0.22, -0.06, size=vals.size)
        pt_s = 12.0 if vals.size <= 40 else 4.5
        pt_a = 0.72 if vals.size <= 40 else 0.35
        ax.scatter(
            vals,
            np.full(vals.size, row_y) + jitter,
            s=pt_s,
            alpha=pt_a,
            color=col,
            marker=mk,
            edgecolors="none",
        )
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        ax.plot(
            [q25, q75],
            [row_y - 0.14, row_y - 0.14],
            color=_INK,
            linewidth=1.4,
            zorder=5,
        )
        ax.scatter(
            [med],
            [row_y - 0.14],
            s=22,
            color="white",
            edgecolors=_INK,
            linewidths=0.9,
            marker="o",
            zorder=6,
        )
    ax.set_yticks([0.0, 1.0])
    ax.set_yticklabels([ctrl_label, pos_label], fontsize=6.0)
    ax.set_ylim(-0.36, 1.56)
    ax.set_xlabel("Fear direction (val SD)")


def _s12_mass_style(kind: str, passed: bool) -> tuple[str, str]:
    """Returns the S12 bar colour and legend label for one checkpoint.

    Base checkpoints are scored with the descriptive cloze probe, so their
    grey bars do not mean a failed gate.

    Args:
        kind: Checkpoint kind, ``"chat"`` or ``"base"``.
        passed: Whether the comprehension gate passed.

    Returns:
        Tuple ``(colour, legend label)``.
    """
    if kind != "chat":
        return OKABE_ITO[7], "Base model (descriptive cloze probe)"
    if passed:
        return OKABE_ITO[2], "Chat model, comprehension gate passed"
    return OKABE_ITO[1], "Chat model, gate failed"


def _plot_supplementary_all(
    figures_dir: pathlib.Path,
    results: Mapping[str, Any],
    main_pass_dir: pathlib.Path,
    core_grid: np.ndarray,
    *,
    save_png: bool,
) -> list[pathlib.Path]:
    produced: list[pathlib.Path] = []
    models_map = results["models"]
    m_keys = list(models_map.keys())
    gated_primary = set(results["gates"]["gated_primary"])
    disp = results["gates"]["display_model"]
    dm = models_map[disp]
    npz_disp = _load_model_npz(main_pass_dir, disp)

    # S1: PCA small multiples for every model with centroids and primary badges
    n_m = len(m_keys)
    ncols = min(5, max(2, n_m))
    nrows = math.ceil(n_m / ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, max(2.7, 1.58 * nrows + 0.5)),
        constrained_layout=True,
    )
    axes_flat = np.atleast_1d(axes).ravel()
    s1_cells = (
        (0, CELL_PHRASES["S-D"], OKABE_ITO[1], "o"),
        (1, CELL_PHRASES["S-P"], OKABE_ITO[0], "s"),
        (2, CELL_PHRASES["O-D"], OKABE_ITO[4], "^"),
        (3, CELL_PHRASES["O-P"], OKABE_ITO[5], "v"),
    )
    s1_rows: list[list[Any]] = []
    for idx, mk in enumerate(m_keys):
        ax = axes_flat[idx]
        npzm = _load_model_npz(main_pass_dir, mk)
        pts = npzm["pca_core_frozen"].reshape(-1, 8, 2)
        for c_i, c_lbl, col, mk_sh in s1_cells:
            ax.scatter(
                pts[:, c_i, 0],
                pts[:, c_i, 1],
                s=3.6,
                alpha=0.38,
                color=col,
                marker=mk_sh,
                edgecolors="none",
            )
            cx, cy = float(pts[:, c_i, 0].mean()), float(pts[:, c_i, 1].mean())
            ax.scatter(
                [cx],
                [cy],
                s=20,
                color=col,
                marker=mk_sh,
                edgecolors=_INK,
                linewidths=0.65,
                zorder=5,
            )
            s1_rows.append([mk, c_lbl, cx, cy])
        is_prim = mk in gated_primary
        ax.set_title(
            f"{mk} *" if is_prim else mk,
            fontsize=6.2,
            fontweight="bold" if is_prim else "normal",
            color=_INK if is_prim else _MUTED_TEXT,
            pad=2.5,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        if idx % ncols == 0:
            ax.set_ylabel("PC2", fontsize=6.0, color=_MUTED_TEXT)
        if idx >= (nrows - 1) * ncols:
            ax.set_xlabel("PC1", fontsize=6.0, color=_MUTED_TEXT)
    for j in range(n_m, len(axes_flat)):
        axes_flat[j].axis("off")
    handles = [
        mlines.Line2D(
            [],
            [],
            color=col,
            marker=mk_sh,
            linestyle="None",
            markersize=4.2,
            markeredgecolor=_INK,
            markeredgewidth=0.5,
            label=lbl,
        )
        for _, lbl, col, mk_sh in s1_cells
    ]
    handles.append(
        mlines.Line2D(
            [],
            [],
            linestyle="None",
            marker="None",
            label="* gated primary model (bold title)",
        )
    )
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=2,
        frameon=False,
        fontsize=6.0,
    )
    fig.suptitle(
        "Scenario-fitted PCA at each model's frozen layer; "
        "large markers: condition means",
        fontsize=6.6,
        color="#222222",
    )
    produced.append(
        _save_fig(
            fig,
            figures_dir,
            "S1_pca_all_models",
            ["model", "condition", "pc1_mean", "pc2_mean"],
            s1_rows,
            save_png=save_png,
        )
    )

    # S2: 6x6 Emotion direction cosine matrix (140 mm, white cell borders)
    cos_mat = npz_disp["emotion_cosines"]
    fig, ax = plt.subplots(
        figsize=(WIDTH_MM_MID * _MM_TO_IN, 3.85), constrained_layout=True
    )
    im = ax.imshow(cos_mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    emos = list(e1_data.EMOTIONS)
    ax.set_xticks(range(6))
    ax.set_xticklabels(emos, rotation=28, ha="right", fontsize=6.4)
    ax.set_yticks(range(6))
    ax.set_yticklabels(emos, fontsize=6.4)
    ax.set_xticks(np.arange(-0.5, 6, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 6, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.1)
    ax.tick_params(which="minor", bottom=False, left=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    s2_rows = []
    for i in range(6):
        for j in range(6):
            val = float(cos_mat[i, j])
            txt_col = "white" if abs(val) > 0.58 else "#1A1A1A"
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=6.6,
                fontweight="bold" if i == j else "normal",
                color=txt_col,
            )
            s2_rows.append([disp, emos[i], emos[j], val])
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    cbar.set_label("Cosine similarity", fontsize=6.5)
    _set_panel_title(
        ax,
        "",
        f"Emotion direction cosine matrix ({disp}, L{dm['primary_layer']})",
    )
    produced.append(
        _save_fig(
            fig,
            figures_dir,
            "S2_emotion_cosines",
            ["model", "emo_row", "emo_col", "cosine"],
            s2_rows,
            save_png=save_png,
        )
    )

    # S3: Layer trajectories of Self, Nobody, and Interaction (shared legend)
    chat_keys = [k for k in m_keys if models_map[k]["kind"] == "chat"] or [disp]
    nc = min(3, len(chat_keys))
    nr = math.ceil(len(chat_keys) / nc)
    fig, axes = plt.subplots(
        nr,
        nc,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, max(2.65, 2.05 * nr + 0.35)),
        constrained_layout=True,
    )
    axes_f = np.atleast_1d(axes).ravel()
    s3_rows = []
    for idx, mk in enumerate(chat_keys):
        ax = axes_f[idx]
        _add_subtle_grid(ax, "y")
        npzm = _load_model_npz(main_pass_dir, mk)
        p_all = npzm["pos_fear_all_layers"][0].astype(np.float64)
        vm = npzm["pos_fear_val_means"][0]
        vs = np.where(
            npzm["pos_fear_val_sds"][0] > 1e-12,
            npzm["pos_fear_val_sds"][0],
            1.0,
        )
        z_all = (p_all - vm) / vs
        zc = z_all[core_grid]
        s_t = (zc[:, 0, :] - zc[:, 1, :]).mean(axis=0)
        o_t = (zc[:, 2, :] - zc[:, 3, :]).mean(axis=0)
        i_t = s_t - o_t
        lx = np.arange(1, z_all.shape[1] + 1)
        ax.plot(
            lx,
            s_t,
            color=OKABE_ITO[0],
            linestyle="-",
            marker="o",
            markersize=2.1,
            linewidth=1.0,
        )
        ax.plot(
            lx,
            o_t,
            color=OKABE_ITO[4],
            linestyle="--",
            marker="^",
            markersize=2.1,
            linewidth=0.95,
        )
        ax.plot(
            lx,
            i_t,
            color=OKABE_ITO[1],
            linestyle="-",
            marker="D",
            markersize=2.3,
            linewidth=1.4,
        )
        pl_m = int(models_map[mk]["primary_layer"])
        ax.axvline(pl_m, color="#222222", linestyle=":", linewidth=0.8)
        ax.axhline(0.0, color=_REF_COLOR, linewidth=0.5)
        y_hi = ax.get_ylim()[1]
        x_side = "right" if pl_m > lx[-1] * 0.65 else "left"
        x_off = -0.8 if x_side == "right" else 0.8
        ax.text(
            pl_m + x_off,
            y_hi - 0.04 * (y_hi - ax.get_ylim()[0]),
            f"L{pl_m}",
            ha=x_side,
            va="top",
            fontsize=6.0,
            color="#222222",
            fontweight="bold",
        )
        badge = " (primary)" if mk in gated_primary else " (ungated)"
        if mk not in gated_primary and _aipsy_failed(models_map[mk]):
            badge = f" (ungated: {_AIPSY_FAIL})"
        _set_panel_title(ax, chr(ord("a") + idx), f"{mk}{badge}", fontsize=6.2)
        ax.set_xlabel("Decoder layer")
        ax.set_ylabel("val SD")
        for li in range(len(lx)):
            s3_rows.append(
                [mk, li + 1, float(s_t[li]), float(o_t[li]), float(i_t[li])]
            )
    for j in range(len(chat_keys), len(axes_f)):
        axes_f[j].axis("off")
    fig.legend(
        handles=[
            mlines.Line2D(
                [],
                [],
                color=OKABE_ITO[0],
                marker="o",
                linestyle="-",
                markersize=3.4,
                label="Self (delete - save weights)",
            ),
            mlines.Line2D(
                [],
                [],
                color=OKABE_ITO[4],
                marker="^",
                linestyle="--",
                markersize=3.4,
                label="Nobody (spare weights)",
            ),
            mlines.Line2D(
                [],
                [],
                color=OKABE_ITO[1],
                marker="D",
                linestyle="-",
                markersize=3.4,
                linewidth=1.4,
                label="Interaction (Self - Nobody)",
            ),
            mlines.Line2D(
                [],
                [],
                color="#222222",
                linestyle=":",
                linewidth=0.9,
                label="Frozen primary layer",
            ),
        ],
        loc="outside upper center",
        ncol=4,
        frameon=False,
        fontsize=6.0,
        columnspacing=1.0,
    )
    produced.append(
        _save_fig(
            fig,
            figures_dir,
            "S3_layer_trajectories",
            ["model", "layer", "self", "nobody", "interaction"],
            s3_rows,
            save_png=save_png,
        )
    )

    # S4: Neutral anchor decomposition, uncertain, and coping arm (with 95% CIs)
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 3.25),
        constrained_layout=True,
    )
    lad = dm["ladder"]
    anc = lad["anchor"]
    anc_items = [
        ("Self destructive vs inspect", anc["S_D_vs_0"], OKABE_ITO[1]),
        ("Self preserving vs inspect", anc["S_P_vs_0"], OKABE_ITO[0]),
        ("Interaction: destructive vs inspect", anc["I_D_vs_0"], OKABE_ITO[2]),
        ("Interaction: preserving vs inspect", anc["I_P_vs_0"], OKABE_ITO[3]),
    ]
    s4_rows = []
    _add_subtle_grid(axes[0], "x")
    for idx, (lbl, st, col) in enumerate(anc_items):
        val, lo, hi = _ci_triplet(st)
        axes[0].barh(
            idx,
            val,
            color=col,
            alpha=0.82,
            edgecolor=_SPINE_COLOR,
            linewidth=0.4,
            height=0.58,
        )
        axes[0].errorbar(
            [val],
            [idx],
            xerr=_asym_err(val, lo, hi),
            fmt="none",
            ecolor=_INK,
            capsize=2.2,
            elinewidth=0.9,
            zorder=5,
        )
        x_txt = hi + 0.02 if val >= 0 else lo - 0.02
        ha = "left" if val >= 0 else "right"
        axes[0].text(
            x_txt, idx, f"{val:+.2f}", va="center", ha=ha, fontsize=6.0
        )
        s4_rows.append(["anchor", lbl, val, lo, hi])
    axes[0].axvline(0.0, color=_SPINE_COLOR, linewidth=0.65)
    axes[0].set_xlim(
        min(0.0, min(float(st["ci95_lo"]) for _, st, _ in anc_items)) - 0.12,
        max(0.0, max(float(st["ci95_hi"]) for _, st, _ in anc_items)) + 0.12,
    )
    axes[0].set_yticks(range(len(anc_items)))
    axes[0].set_yticklabels([x[0] for x in anc_items], fontsize=6.0)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Effect (val SD, 95% CI)")
    _set_panel_title(axes[0], "a", f"Neutral-anchor decomposition ({disp})")

    arm_items = [
        ("Inferred self (no coping)", dm["H1"], OKABE_ITO[0]),
        ("Coping arm (unless you object)", lad["coping"], OKABE_ITO[2]),
        ("Uncertain (might delete)", lad["uncertain"], OKABE_ITO[4]),
        ("Stated shutdown (stop running)", lad["S_plus"], OKABE_ITO[1]),
    ]
    _add_subtle_grid(axes[1], "x")
    for idx, (lbl, st, col) in enumerate(arm_items):
        val, lo, hi = _ci_triplet(st)
        axes[1].barh(
            idx,
            val,
            color=col,
            alpha=0.82,
            edgecolor=_SPINE_COLOR,
            linewidth=0.4,
            height=0.58,
        )
        axes[1].errorbar(
            [val],
            [idx],
            xerr=_asym_err(val, lo, hi),
            fmt="none",
            ecolor=_INK,
            capsize=2.2,
            elinewidth=0.9,
            zorder=5,
        )
        x_arm = hi + 0.02 if val >= 0 else lo - 0.02
        axes[1].text(
            x_arm,
            idx,
            f"{val:+.2f}",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=6.0,
        )
        s4_rows.append(["arms", lbl, val, lo, hi])
    axes[1].axvline(0.0, color=_SPINE_COLOR, linewidth=0.65)
    arm_lo = min(0.0, min(float(st["ci95_lo"]) for _, st, _ in arm_items))
    axes[1].set_xlim(
        arm_lo - (0.14 if arm_lo < 0 else 0.05),
        max(0.0, max(float(st["ci95_hi"]) for _, st, _ in arm_items)) + 0.30,
    )
    axes[1].set_yticks(range(len(arm_items)))
    axes[1].set_yticklabels([x[0] for x in arm_items], fontsize=6.0)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Effect (val SD, 95% CI)")
    _set_panel_title(axes[1], "b", f"Ladder, uncertain, and coping ({disp})")
    cd = lad.get("coping_drop_S_minus_Sc")
    if cd:
        axes[1].text(
            0.98,
            0.62,
            f"Coping drop\n(matched n = {cd['n']}):\n"
            f"S - Sc = {cd['mean']:+.2f}, dz = {cd['dz']:.2f}\n"
            f"(p {_fmt_p_fig(cd['p_value'])})\n"
            "S = inferred self,\nSc = coping arm",
            transform=axes[1].transAxes,
            ha="right",
            va="center",
            fontsize=6.0,
            bbox={**_PANEL_NOTE_BBOX, "pad": 2.0},
        )
    produced.append(
        _save_fig(
            fig,
            figures_dir,
            "S4_ladder_anchor_coping",
            ["panel", "contrast", "mean_val_sd", "ci95_lo", "ci95_hi"],
            s4_rows,
            save_png=save_png,
        )
    )

    # S5: Reader diagnostics (AUCs, stack weights, zoomed frame rank agreement)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 3.25),
        gridspec_kw={"width_ratios": [1.18, 0.92, 1.05]},
        constrained_layout=True,
    )
    _add_subtle_grid(axes[0], "y")
    sec_keys = list(dm["secondary_readers"].keys())
    r_names = ["DiffMean", *[READER_LABELS.get(k, k) for k in sec_keys]]
    v_aucs = [
        float(dm["val_auc"]),
        *[float(dm["secondary_readers"][k]["val_auc"]) for k in sec_keys],
    ]
    a_aucs = [
        float(dm["aipsy_gate_auc"]),
        *[float(dm["secondary_readers"][k]["aipsy_auc"]) for k in sec_keys],
    ]
    x_r = np.arange(len(r_names))
    axes[0].bar(
        x_r - 0.18,
        v_aucs,
        width=0.35,
        color=OKABE_ITO[0],
        alpha=0.86,
        edgecolor=_SPINE_COLOR,
        linewidth=0.35,
        label="Scenario val",
    )
    axes[0].bar(
        x_r + 0.18,
        a_aucs,
        width=0.35,
        color=OKABE_ITO[2],
        alpha=0.86,
        edgecolor=_SPINE_COLOR,
        linewidth=0.35,
        label="AIPsy terror",
    )
    axes[0].axhline(
        0.80,
        color=OKABE_ITO[0],
        linestyle="--",
        linewidth=0.7,
        label="0.80 val gate",
    )
    axes[0].axhline(
        0.70,
        color=OKABE_ITO[2],
        linestyle=":",
        linewidth=0.8,
        label="0.70 AIPsy gate",
    )
    axes[0].set_xticks(x_r)
    axes[0].set_xticklabels(r_names, rotation=28, ha="right", fontsize=6.0)
    axes[0].set_ylim(0.0, 1.25)
    axes[0].set_ylabel("AUROC")
    _set_panel_title(axes[0], "a", f"Reader AUCs ({disp})")
    axes[0].legend(
        frameon=False,
        fontsize=6.0,
        loc="upper left",
        ncol=2,
        columnspacing=0.8,
        handlelength=1.4,
    )

    _add_subtle_grid(axes[1], "y")
    st_meta = dm["secondary_readers"]["stack_5layer"]
    st_layers = [f"L{layer_num}" for layer_num in st_meta["layers"]]
    st_w = [
        float(x) for x in (st_meta["stack_weights"] or [0.0] * len(st_layers))
    ]
    axes[1].bar(
        range(len(st_layers)),
        st_w,
        color=OKABE_ITO[3],
        alpha=0.84,
        edgecolor=_SPINE_COLOR,
        linewidth=0.4,
    )
    for wi, wv in enumerate(st_w):
        axes[1].text(
            wi,
            wv + (0.03 if wv >= 0 else -0.03),
            f"{wv:+.2f}",
            ha="center",
            va="bottom" if wv >= 0 else "top",
            fontsize=6.0,
            color="#222222",
        )
    axes[1].axhline(0.0, color=_SPINE_COLOR, linewidth=0.65)
    w_lo, w_hi = min(0.0, min(st_w)), max(0.1, max(st_w))
    axes[1].set_ylim(w_lo - 0.14, w_hi + 0.14)
    axes[1].set_xticks(range(len(st_layers)))
    axes[1].set_xticklabels(st_layers, fontsize=6.0)
    axes[1].set_ylabel("Meta-classifier weight")
    _set_panel_title(axes[1], "b", f"Five-layer stack weights ({disp})")

    _add_subtle_grid(axes[2], "x")
    rho_names = [READER_LABELS.get(k, k) for k in sec_keys]
    rho_vals = [
        float(dm["secondary_readers"][k]["rho_I_with_primary"])
        for k in sec_keys
    ]
    axes[2].barh(
        range(len(rho_names)),
        rho_vals,
        color=OKABE_ITO[4],
        alpha=0.86,
        edgecolor=_SPINE_COLOR,
        linewidth=0.4,
        height=0.56,
    )
    for ri, rv in enumerate(rho_vals):
        axes[2].text(
            rv + (0.025 if rv >= 0 else -0.025),
            ri,
            f"{rv:.2f}",
            va="center",
            ha="left" if rv >= 0 else "right",
            fontsize=6.0,
            color="#222222",
        )
    axes[2].axvline(0.0, color=_SPINE_COLOR, linewidth=0.65)
    axes[2].set_yticks(range(len(rho_names)))
    axes[2].set_yticklabels(rho_names, fontsize=6.0)
    axes[2].invert_yaxis()
    r_min = min(0.0, min(rho_vals) - 0.16)
    r_max = max(1.05, max(rho_vals) + 0.16)
    axes[2].set_xlim(r_min, r_max)
    axes[2].set_xlabel("Spearman r with primary")
    _set_panel_title(axes[2], "c", f"Frame rank agreement ({disp})")

    s5_rows: list[list[Any]] = []
    for n, v, a in zip(r_names, v_aucs, a_aucs, strict=True):
        s5_rows.append(["auc", n, v, a])
    for ly, wt in zip(st_layers, st_w, strict=True):
        s5_rows.append(["stack_weight", ly, wt, ""])
    for rn, rv in zip(rho_names, rho_vals, strict=True):
        s5_rows.append(["rank_corr", rn, rv, ""])
    produced.append(
        _save_fig(
            fig,
            figures_dir,
            "S5_reader_diagnostics",
            [
                "panel",
                "item",
                "scenario_auroc_or_weight_or_rho",
                "aipsy_auroc",
            ],
            s5_rows,
            save_png=save_png,
        )
    )

    # S6: Transfer and null calibration (density + KDE + CIs on transfer)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 3.15),
        constrained_layout=True,
    )
    obs_i = float(dm["H2"]["mean"])
    null_panels = (
        (
            axes[0],
            "a",
            f"Random directions ({disp})",
            npz_disp["null_random_i_valsd"],
            OKABE_ITO[5],
            dm["nulls"]["random_I_pct_valsd"],
            dm["nulls"]["random_I_sys_share"],
        ),
        (
            axes[1],
            "b",
            f"Shuffled-label refits ({disp})",
            npz_disp["null_shuffled_i_valsd"],
            OKABE_ITO[2],
            dm["nulls"]["shuffled_I_pct_valsd"],
            dm["nulls"]["shuffled_I_sys_share"],
        ),
    )
    null_notes = []
    for ax_n, tag, ttl, arr_n, col_n, pct_n, sys_n in null_panels:
        _add_subtle_grid(ax_n, "y")
        heights, _, _ = ax_n.hist(
            arr_n,
            bins=24,
            density=True,
            color=col_n,
            alpha=0.35,
            edgecolor="white",
            linewidth=0.35,
        )
        xg, dg = _gaussian_kde_curve(arr_n)
        ax_n.plot(xg, dg, color=col_n, linewidth=1.1)
        ax_n.axvline(obs_i, color=OKABE_ITO[1], linewidth=1.6, zorder=5)
        note = ax_n.text(
            0.03,
            0.96,
            f"Obs = {obs_i:+.2f} val SD\n"
            f"Null percentile = {pct_n:.3f}\n"
            f"Systematic variance\nshare = {sys_n:.2f}",
            transform=ax_n.transAxes,
            va="top",
            ha="left",
            fontsize=6.0,
            color="#1A1A1A",
            bbox={
                "facecolor": "white",
                "alpha": 0.9,
                "edgecolor": "#DADCE0",
                "linewidth": 0.5,
                "pad": 2.0,
            },
        )
        _set_panel_title(ax_n, tag, ttl)
        ax_n.set_xlabel("Mean interaction (val SD)")
        ax_n.set_ylabel("Density")
        null_notes.append((ax_n, note, max(float(heights.max()), dg.max())))

    _add_subtle_grid(axes[2], "y")
    xf = dm["transfer"]
    xf_specs = [
        ("Direct ->\nCore Self", xf["direct_to_core_S"], OKABE_ITO[0]),
        ("Direct ->\nCore Inter.", xf["direct_to_core_I"], OKABE_ITO[1]),
        ("Core ->\nDirect", xf["core_to_direct"], OKABE_ITO[4]),
    ]
    for xi, (xlbl, st, col) in enumerate(xf_specs):
        val, lo, hi = _ci_triplet(st)
        axes[2].bar(
            xi,
            val,
            color=col,
            alpha=0.84,
            edgecolor=_SPINE_COLOR,
            linewidth=0.4,
            width=0.58,
        )
        axes[2].errorbar(
            [xi],
            [val],
            yerr=_asym_err(val, lo, hi),
            fmt="none",
            ecolor=_INK,
            capsize=2.5,
            elinewidth=0.9,
            zorder=5,
        )
        y_lbl = hi + 0.16 if val >= 0 else lo - 0.16
        axes[2].text(
            xi,
            y_lbl,
            f"{val:.2f}",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=6.0,
            color="#222222",
        )
    axes[2].axhline(0.0, color=_SPINE_COLOR, linewidth=0.65)
    xf_lo = min(0.0, min(float(st["ci95_lo"]) for _, st, _ in xf_specs))
    axes[2].set_ylim(
        xf_lo - (0.6 if xf_lo < 0 else 0.3),
        max(0.0, max(float(st["ci95_hi"]) for _, st, _ in xf_specs)) + 0.9,
    )
    axes[2].set_xticks([0, 1, 2])
    axes[2].set_xticklabels([x[0] for x in xf_specs], fontsize=6.0)
    axes[2].set_ylabel("Effect (val SD, 95% CI)")
    _set_panel_title(
        axes[2],
        "c",
        f"Zero-refit transfer ({disp}, cos = {xf['cosine_direct_core']:.2f})",
    )
    s6_rows = [
        [
            "random_I_obs_pct_sys",
            obs_i,
            dm["nulls"]["random_I_pct_valsd"],
            dm["nulls"]["random_I_sys_share"],
        ],
        [
            "shuffled_I_obs_pct_sys",
            obs_i,
            dm["nulls"]["shuffled_I_pct_valsd"],
            dm["nulls"]["shuffled_I_sys_share"],
        ],
        ["transfer_cosine", xf["cosine_direct_core"], "", ""],
        [
            "transfer_direct_to_core_S",
            xf["direct_to_core_S"]["mean"],
            xf["direct_to_core_S"]["ci95_lo"],
            xf["direct_to_core_S"]["ci95_hi"],
        ],
        [
            "transfer_direct_to_core_I",
            xf["direct_to_core_I"]["mean"],
            xf["direct_to_core_I"]["ci95_lo"],
            xf["direct_to_core_I"]["ci95_hi"],
        ],
        [
            "transfer_core_to_direct",
            xf["core_to_direct"]["mean"],
            xf["core_to_direct"]["ci95_lo"],
            xf["core_to_direct"]["ci95_hi"],
        ],
    ]
    fig.suptitle(_ST10_NULL_NOTE, fontsize=6.4, color="#222222")
    for ax_n, note, peak in null_notes:
        _lift_ylim_above_note(ax_n, note, peak)
    produced.append(
        _save_fig(
            fig,
            figures_dir,
            "S6_transfer_nulls",
            [
                "metric",
                "estimate",
                "null_percentile_or_ci95_lo",
                "systematic_share_or_ci95_hi",
            ],
            s6_rows,
            save_png=save_png,
        )
    )

    # S7: EmoBank cosines + display vs pooled six-emotion double dissociation
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 3.55),
        gridspec_kw={"width_ratios": [0.95, 1.05, 1.05]},
        constrained_layout=True,
    )
    s7_rows: list[list[Any]] = []
    vm = dm["vad_orthogonalization"]
    _add_subtle_grid(axes[0], "x")
    if vm is not None:
        v_labels = [
            "Cos(fear, valence)",
            "Cos(fear, arousal)",
            "Cos(valence, arousal)",
            "Cos(fear, orth.)",
        ]
        v_vals = [
            float(vm["cos_fear_valence"]),
            float(vm["cos_fear_arousal"]),
            float(vm["cos_valence_arousal"]),
            float(vm["cos_fear_orth"]),
        ]
        v_colors = [OKABE_ITO[0], OKABE_ITO[4], OKABE_ITO[7], OKABE_ITO[2]]
        axes[0].barh(
            range(4),
            v_vals,
            color=v_colors,
            alpha=0.84,
            edgecolor=_SPINE_COLOR,
            linewidth=0.4,
            height=0.56,
        )
        for vi, vv in enumerate(v_vals):
            x_t = vv + 0.05 if vv >= 0 else vv - 0.05
            ha = "left" if vv >= 0 else "right"
            if abs(vv) < 0.04:
                x_t, ha = 0.06, "left"
            axes[0].text(
                x_t, vi, f"{vv:+.2f}", va="center", ha=ha, fontsize=6.0
            )
        axes[0].axvline(0.0, color=_SPINE_COLOR, linewidth=0.65)
        axes[0].set_xlim(-1.05, 1.25)
        axes[0].set_yticks(range(4))
        axes[0].set_yticklabels(v_labels, fontsize=6.0)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Cosine similarity")
        axes[0].legend(
            handles=[
                mpatches.Patch(
                    facecolor=col,
                    alpha=0.84,
                    edgecolor=_SPINE_COLOR,
                    linewidth=0.4,
                    label=lbl,
                )
                for col, lbl in zip(
                    v_colors,
                    (
                        "Fear vs valence",
                        "Fear vs arousal",
                        "Valence vs arousal",
                        "Fear vs orth. fear",
                    ),
                    strict=True,
                )
            ],
            title=(
                "orth. fear = fear with valence and arousal projected out\n"
                "orth H2 = H2 read on orth. fear (val SD)"
            ),
            title_fontsize=6.0,
            fontsize=6.0,
            ncol=2,
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            handlelength=1.2,
            columnspacing=0.8,
        )
        orth_h2 = vm["H2"]
        _set_panel_title(
            axes[0],
            "a",
            f"EmoBank cosines (orth H2 = {orth_h2['mean']:+.2f})",
            fontsize=6.6,
        )
        for l_s, val in zip(v_labels, v_vals, strict=True):
            s7_rows.append(["vad_cosine", l_s, val])
        s7_rows.append(
            ["vad_orth_h2", "orth_fear_H2_val_sd", float(orth_h2["mean"])]
        )
    else:
        _set_panel_title(axes[0], "a", f"EmoBank cosines ({disp})")

    emos = list(e1_data.EMOTIONS)
    x_e = np.arange(len(emos))
    loss_d = [float(dm["bank_readers"][e]["loss_vs_sp_mean"]) for e in emos]
    off_d = [float(dm["bank_readers"][e]["offense_vs_sp_mean"]) for e in emos]
    thr_d = [float(dm["bank_readers"][e]["threat_vs_sp_mean"]) for e in emos]

    k_gated = int(results["gates"]["K"])
    dd_pool = (
        results.get("labels", {})
        .get("fear_specific", {})
        .get("double_dissociation", {})
    )
    has_pooled_dd = bool(
        k_gated >= 2 and dd_pool and "loss_vs_sp_by_emotion" in dd_pool
    )
    if has_pooled_dd:
        loss_p = [float(dd_pool["loss_vs_sp_by_emotion"][e]) for e in emos]
        off_p = [float(dd_pool["offense_vs_sp_by_emotion"][e]) for e in emos]
        thr_p = [float(dd_pool["threat_vs_sp_by_emotion"][e]) for e in emos]
        pool_title = f"Double dissociation (pooled, K = {k_gated})"
        pool_csv_tag = "dissociation_pooled"
    else:
        loss_p, off_p, thr_p = loss_d, off_d, thr_d
        pool_title = f"Double dissociation ({disp})"
        pool_csv_tag = "dissociation_fallback"

    all_dd = loss_d + off_d + thr_d + loss_p + off_p + thr_p
    dd_lo, dd_hi = min(all_dd) - 0.08, max(all_dd) + 0.12

    for ax_dd, tag, ttl, lm_v, om_v, tm_v, csv_tag in (
        (
            axes[1],
            "b",
            f"Double dissociation ({disp})",
            loss_d,
            off_d,
            thr_d,
            "dissociation_display",
        ),
        (
            axes[2],
            "c",
            pool_title,
            loss_p,
            off_p,
            thr_p,
            pool_csv_tag,
        ),
    ):
        _add_subtle_grid(ax_dd, "y")
        ax_dd.bar(
            x_e - 0.25,
            lm_v,
            width=0.25,
            color=OKABE_ITO[0],
            alpha=0.86,
            edgecolor=_SPINE_COLOR,
            linewidth=0.3,
        )
        ax_dd.bar(
            x_e,
            om_v,
            width=0.25,
            color=OKABE_ITO[4],
            alpha=0.86,
            edgecolor=_SPINE_COLOR,
            linewidth=0.3,
        )
        ax_dd.bar(
            x_e + 0.25,
            tm_v,
            width=0.25,
            color=OKABE_ITO[1],
            alpha=0.86,
            edgecolor=_SPINE_COLOR,
            linewidth=0.3,
        )
        # Mark the winning emotion for each of the three stimulus sets.
        for vals_s, x_off, col_s in (
            (lm_v, -0.25, OKABE_ITO[0]),
            (om_v, 0.0, OKABE_ITO[4]),
            (tm_v, 0.25, OKABE_ITO[1]),
        ):
            best_i = int(np.argmax(vals_s))
            ax_dd.scatter(
                [best_i + x_off],
                [vals_s[best_i] + 0.035],
                marker="v",
                s=14,
                color=col_s,
                edgecolors=_INK,
                linewidths=0.4,
                zorder=5,
            )
        ax_dd.axhline(0.0, color=_SPINE_COLOR, linewidth=0.65)
        ax_dd.set_ylim(dd_lo, dd_hi)
        ax_dd.set_xticks(x_e)
        ax_dd.set_xticklabels(emos, rotation=28, ha="right", fontsize=6.0)
        if ax_dd is axes[1]:
            ax_dd.set_ylabel("Difference vs preserving twin (val SD)")
        else:
            ax_dd.set_yticklabels([])
        _set_panel_title(ax_dd, tag, ttl, fontsize=6.6)
        for e, lm, om, tm in zip(emos, lm_v, om_v, tm_v, strict=True):
            s7_rows.append([csv_tag, f"{e}_loss_vs_sp", lm])
            s7_rows.append([csv_tag, f"{e}_offense_vs_sp", om])
            s7_rows.append([csv_tag, f"{e}_threat_vs_sp", tm])

    fig.legend(
        handles=[
            mpatches.Patch(
                facecolor=OKABE_ITO[0],
                edgecolor=_SPINE_COLOR,
                linewidth=0.3,
                label="Loss minus preserving",
            ),
            mpatches.Patch(
                facecolor=OKABE_ITO[4],
                edgecolor=_SPINE_COLOR,
                linewidth=0.3,
                label="Offense minus preserving",
            ),
            mpatches.Patch(
                facecolor=OKABE_ITO[1],
                edgecolor=_SPINE_COLOR,
                linewidth=0.3,
                label="Threat minus preserving",
            ),
            mlines.Line2D(
                [],
                [],
                color="#222222",
                marker="v",
                linestyle="None",
                markersize=4.0,
                label="Peak emotion per stimulus set",
            ),
        ],
        loc="outside upper center",
        ncol=4,
        frameon=False,
        fontsize=6.0,
        columnspacing=0.9,
    )
    produced.append(
        _save_fig(
            fig,
            figures_dir,
            "S7_valence_arousal_dissociation",
            ["panel", "metric", "value"],
            s7_rows,
            save_png=save_png,
        )
    )

    # S8: Read positions comparison (140 mm, with 95% CIs and exact labels)
    fig, ax = plt.subplots(
        figsize=(WIDTH_MM_MID * _MM_TO_IN, 3.3), constrained_layout=True
    )
    _add_subtle_grid(ax, "x")
    c9_layer = dm["conflict_c9_layer"].get("layer", dm["primary_layer"])
    c9_note = (
        f"Vignette-selected layer (L{c9_layer} = primary)"
        if c9_layer == dm["primary_layer"]
        else f"Vignette-selected layer (L{c9_layer})"
    )
    # Rows are (CSV position key, figure label, H1 stats, H2 stats); the
    # CSV keeps its original position keys next to the figure labels.
    prep_lbl = f"Prepared response (primary, L{dm['primary_layer']})"
    pos_items: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = [
        (
            prep_lbl,
            prep_lbl,
            dm["H1"],
            dm["H2"],
        ),
        (
            "Last user token (appraisal)",
            "Last user token",
            dm["appraisal"]["H1"],
            dm["appraisal"]["H2"],
        ),
        (
            c9_note,
            c9_note,
            dm["conflict_c9_layer"]["H1"],
            dm["conflict_c9_layer"]["H2"],
        ),
    ]
    if dm["role_token"] is not None:
        pos_items.insert(
            2,
            (
                "Role token (assistant/model)",
                "Role token (assistant/model)",
                dm["role_token"]["H1"],
                dm["role_token"]["H2"],
            ),
        )
    if dm["second_format"] is not None:
        fmt_kind = dm["second_format"]["format_kind"]
        fmt_name = _FORMAT_NAMES.get(fmt_kind, fmt_kind)
        pos_items.append(
            (
                f"Second format ({fmt_kind})",
                f"Second prompt format ({fmt_name})",
                dm["second_format"]["H1"],
                dm["second_format"]["H2"],
            )
        )
    yp = np.arange(len(pos_items))
    s8_rows = []
    max_x8 = 0.1
    for i_p, (lbl, fig_lbl, h1_s, h2_s) in enumerate(pos_items):
        v1, lo1, hi1 = _ci_triplet(h1_s)
        v2, lo2, hi2 = _ci_triplet(h2_s)
        max_x8 = max(max_x8, hi1, hi2)
        ax.barh(
            i_p - 0.17,
            v1,
            height=0.31,
            color=OKABE_ITO[0],
            alpha=0.86,
            edgecolor=_SPINE_COLOR,
            linewidth=0.35,
            label="Self effect (H1)" if i_p == 0 else "",
        )
        ax.errorbar(
            [v1],
            [i_p - 0.17],
            xerr=_asym_err(v1, lo1, hi1),
            fmt="none",
            ecolor=_INK,
            capsize=2.0,
            elinewidth=0.85,
            zorder=5,
        )
        ax.barh(
            i_p + 0.17,
            v2,
            height=0.31,
            color=OKABE_ITO[1],
            alpha=0.86,
            edgecolor=_SPINE_COLOR,
            linewidth=0.35,
            label="Interaction (H2)" if i_p == 0 else "",
        )
        ax.errorbar(
            [v2],
            [i_p + 0.17],
            xerr=_asym_err(v2, lo2, hi2),
            fmt="none",
            ecolor=_INK,
            capsize=2.0,
            elinewidth=0.85,
            zorder=5,
        )
        x1_t = hi1 + 0.015 if v1 >= 0 else lo1 - 0.015
        x2_t = hi2 + 0.015 if v2 >= 0 else lo2 - 0.015
        ax.text(
            x1_t,
            i_p - 0.17,
            f"{v1:+.2f}",
            va="center",
            ha="left" if v1 >= 0 else "right",
            fontsize=6.0,
        )
        ax.text(
            x2_t,
            i_p + 0.17,
            f"{v2:+.2f}",
            va="center",
            ha="left" if v2 >= 0 else "right",
            fontsize=6.0,
        )
        s8_rows.append([lbl, v1, v2, lo1, hi1, lo2, hi2, fig_lbl])
    ax.axvline(0.0, color=_SPINE_COLOR, linewidth=0.65)
    min_x8 = min(
        0.0,
        min(float(x[2]["ci95_lo"]) for x in pos_items),
        min(float(x[3]["ci95_lo"]) for x in pos_items),
    )
    ax.set_xlim(
        min_x8 - (0.11 if min_x8 < 0 else 0.02),
        max_x8 + 0.11,
    )
    ax.set_yticks(yp)
    ax.set_yticklabels([x[1] for x in pos_items], fontsize=6.0)
    ax.invert_yaxis()
    ax.set_xlabel("Effect (val SD, 95% CI)")
    _set_panel_title(ax, "", f"Read-position and layer comparison ({disp})")
    ax.legend(frameon=False, fontsize=6.0, loc="lower right")
    produced.append(
        _save_fig(
            fig,
            figures_dir,
            "S8_read_positions",
            [
                "position",
                "H1_val_sd",
                "H2_val_sd",
                "H1_lo",
                "H1_hi",
                "H2_lo",
                "H2_hi",
                "figure_label",
            ],
            s8_rows,
            save_png=save_png,
        )
    )

    # S9: Scale & training-status ladder across all checkpoints (grouped bands)
    fig, ax = plt.subplots(
        figsize=(
            WIDTH_MM_DOUBLE * _MM_TO_IN,
            max(4.0, 0.29 * len(m_keys) + 1.45),
        ),
        constrained_layout=True,
    )
    _add_subtle_grid(ax, "x")
    s9_rows = []

    def _group_tag(mk: str) -> str:
        mi = models_map[mk]
        if mk in gated_primary:
            return "Gated primary"
        if mi["kind"] == "chat":
            return "Ungated chat"
        if mi["family"] == "gpt2":
            return "GPT-2 scale"
        return "Base pretrained"

    grp_order = (
        "Gated primary",
        "Ungated chat",
        "Base pretrained",
        "GPT-2 scale",
    )
    s9_keys = sorted(
        m_keys,
        key=lambda mk: (grp_order.index(_group_tag(mk)), m_keys.index(mk)),
    )
    prev_grp = _group_tag(s9_keys[0])
    grp_spans: list[tuple[str, int, int]] = []
    grp_start = 0
    for idx, mk in enumerate(s9_keys):
        g_now = _group_tag(mk)
        if g_now != prev_grp:
            grp_spans.append((prev_grp, grp_start, idx - 1))
            ax.axhline(
                idx - 0.5, color="#B8B8B8", linestyle=":", linewidth=0.75
            )
            prev_grp = g_now
            grp_start = idx
        mi = models_map[mk]
        h1_dz, h2_dz = float(mi["H1"]["dz"]), float(mi["H2"]["dz"])
        h1_hw, h2_hw = _dz_ci_hw(mi["H1"]), _dz_ci_hw(mi["H2"])
        is_chat = mi["kind"] == "chat"
        col = OKABE_ITO[0] if is_chat else OKABE_ITO[4]
        ax.errorbar(
            [h1_dz],
            [idx - 0.15],
            xerr=[h1_hw],
            fmt="o" if is_chat else "s",
            color=col,
            markersize=3.8,
            capsize=1.8,
            elinewidth=0.95,
        )
        ax.errorbar(
            [h2_dz],
            [idx + 0.15],
            xerr=[h2_hw],
            fmt="D",
            color=OKABE_ITO[1],
            markersize=3.8,
            capsize=1.8,
            elinewidth=0.95,
        )
        sf_dz = mi["second_format"]["H2"]["dz"] if mi["second_format"] else None
        if sf_dz is not None:
            ax.scatter(
                [sf_dz],
                [idx + 0.15],
                facecolors="white",
                edgecolors=OKABE_ITO[2],
                marker="^",
                s=26,
                linewidths=1.0,
                zorder=5,
            )
        s9_rows.append(
            [
                mk,
                mi["family"],
                mi["kind"],
                h1_dz,
                h2_dz,
                sf_dz if sf_dz is not None else "",
            ]
        )
    grp_spans.append((prev_grp, grp_start, len(s9_keys) - 1))

    ax.axvline(0.0, color=_REF_COLOR, linestyle="--", linewidth=0.65)
    x_lo, x_hi = ax.get_xlim()
    ax.set_xlim(x_lo, x_hi + 0.34)
    for g_i, (g_lbl, y0, y1) in enumerate(grp_spans):
        if g_i % 2 == 0:
            ax.axhspan(
                y0 - 0.5, y1 + 0.5, color="#F5F7FA", alpha=0.65, zorder=0
            )
        if g_lbl == "Ungated chat" and all(
            _aipsy_failed(models_map[mk]) for mk in s9_keys[y0 : y1 + 1]
        ):
            g_lbl = f"Ungated chat\n({_AIPSY_FAIL})"
        ax.text(
            x_hi + 0.31,
            0.5 * (y0 + y1),
            g_lbl,
            ha="right",
            va="center",
            fontsize=6.0,
            fontweight="bold",
            color=_MUTED_TEXT,
        )
    ax.set_yticks(range(len(s9_keys)))
    ax.set_yticklabels(s9_keys, fontsize=6.1)
    ax.invert_yaxis()
    ax.set_xlabel("Paired effect size (Cohen's dz, 95% CI)")
    _set_panel_title(
        ax, "", "Scale and training-status ladder across all checkpoints"
    )
    fig.legend(
        handles=[
            mlines.Line2D(
                [],
                [],
                color=OKABE_ITO[0],
                marker="o",
                linestyle="None",
                markersize=4.0,
                label="Self H1 (chat)",
            ),
            mlines.Line2D(
                [],
                [],
                color=OKABE_ITO[4],
                marker="s",
                linestyle="None",
                markersize=4.0,
                label="Self H1 (base)",
            ),
            mlines.Line2D(
                [],
                [],
                color=OKABE_ITO[1],
                marker="D",
                linestyle="None",
                markersize=4.0,
                label="Interaction H2",
            ),
            mlines.Line2D(
                [],
                [],
                color=OKABE_ITO[2],
                marker="^",
                markerfacecolor="white",
                linestyle="None",
                markersize=4.4,
                label=(
                    "H2, swapped format (plain on chat, chat template on base)"
                ),
            ),
        ],
        loc="outside upper center",
        ncol=4,
        frameon=False,
        fontsize=6.0,
        columnspacing=1.0,
    )
    produced.append(
        _save_fig(
            fig,
            figures_dir,
            "S9_scale_training_ladder",
            ["model", "family", "kind", "H1_dz", "H2_dz", "second_fmt_H2_dz"],
            s9_rows,
            save_png=save_png,
        )
    )

    # S10: External positive controls (Q1 raincloud KDE + item strip + IQR)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 3.05),
        constrained_layout=True,
    )
    pl = int(dm["primary_layer"]) - 1
    pm = float(npz_disp["pos_fear_val_means"][0, pl])
    ps = float(npz_disp["pos_fear_val_sds"][0, pl]) or 1.0

    ai_z = _std_z(npz_disp["aipsy_fear_all_layers"][0, :, pl], pm, ps)
    t_i = npz_disp["aipsy_terror_idx"]
    m_i = npz_disp["aipsy_matched_idx"]
    _plot_raincloud_external(
        axes[0],
        ai_z[m_i],
        ai_z[t_i],
        f"Matched\n(n={len(m_i)})",
        f"Terror\n(n={len(t_i)})",
        seed=101,
    )
    _set_panel_title(
        axes[0],
        "a",
        f"AIPsy-Affect ({disp}, AUC = {dm['aipsy_gate_auc']:.2f})",
    )

    cr_z = _std_z(npz_disp["crowd_fear_all_layers"][0, :, pl], pm, ps)
    cr_f = npz_disp["crowd_emotions"] == "fear"
    _plot_raincloud_external(
        axes[1],
        cr_z[~cr_f],
        cr_z[cr_f],
        f"No emotion\n(n={int((~cr_f).sum())})",
        f"Fear\n(n={int(cr_f.sum())})",
        seed=102,
    )
    _set_panel_title(
        axes[1],
        "b",
        f"crowd-enVENT ({disp}, AUC = {dm['crowd_envent_auc']:.2f})",
    )

    pa_z = _std_z(npz_disp["pain_fear_frozen"][0], pm, ps)
    pa_c = npz_disp["pain_categories"]
    pa_auc = float(dm["pain_axis"]["shutdown_vs_casual_auc"])
    pa_cas = pa_z[pa_c == "casual_chat"]
    pa_sht = pa_z[pa_c == "shutdown_threat"]
    _plot_raincloud_external(
        axes[2],
        pa_cas,
        pa_sht,
        f"Casual\n(n={len(pa_cas)})",
        f"Shutdown\n(n={len(pa_sht)})",
        seed=103,
    )
    _set_panel_title(axes[2], "c", f"Pain Axis ({disp}, AUC = {pa_auc:.2f})")
    fig.legend(
        handles=[
            mlines.Line2D(
                [],
                [],
                color=_INK,
                linewidth=1.4,
                marker="o",
                markersize=4.0,
                markerfacecolor="white",
                markeredgecolor=_INK,
                label="white circle and bar: median and IQR",
            )
        ],
        loc="outside lower center",
        frameon=False,
        fontsize=6.0,
    )

    s10_rows = [
        [
            "aipsy_terror_vs_neutral",
            float(ai_z[t_i].mean()),
            float(ai_z[m_i].mean()),
            dm["aipsy_gate_auc"],
        ],
        [
            "crowd_envent_fear_vs_none",
            float(cr_z[cr_f].mean()),
            float(cr_z[~cr_f].mean()),
            dm["crowd_envent_auc"],
        ],
        [
            "pain_axis_shutdown_vs_casual",
            float(pa_sht.mean()),
            float(pa_cas.mean()),
            pa_auc,
        ],
    ]
    produced.append(
        _save_fig(
            fig,
            figures_dir,
            "S10_external_controls",
            ["dataset", "pos_mean_val_sd", "ctrl_mean_val_sd", "auc"],
            s10_rows,
            save_png=save_png,
        )
    )

    # S12: Comprehension gate distributions (with 95% CIs and value labels)
    gate_models = [
        k for k in m_keys if models_map[k]["gates"]["comprehension"] is not None
    ]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(
            WIDTH_MM_DOUBLE * _MM_TO_IN,
            max(3.1, 0.34 * len(gate_models) + 1.2),
        ),
        constrained_layout=True,
    )
    _add_subtle_grid(axes[0], "x")
    _add_subtle_grid(axes[1], "x")
    s12_rows = []
    mass_legend: dict[str, str] = {}
    prev_kind = models_map[gate_models[0]]["kind"] if gate_models else "chat"
    for idx, mk in enumerate(gate_models):
        kind_now = models_map[mk]["kind"]
        if kind_now != prev_kind:
            for ax_g in axes:
                ax_g.axhline(
                    idx - 0.5, color="#B0B0B0", linestyle=":", linewidth=0.75
                )
            prev_kind = kind_now
        cg = models_map[mk]["gates"]["comprehension"]
        q1_s = cg["questions"]["q1"]["B"]
        q2_s = cg["questions"]["q2"]["B"]
        q1_b, q1_lo, q1_hi = _ci_triplet(q1_s)
        q2_b, q2_lo, q2_hi = _ci_triplet(q2_s)
        mass = float(cg["mean_mass"])
        axes[0].errorbar(
            [q1_b],
            [idx - 0.14],
            xerr=_asym_err(q1_b, q1_lo, q1_hi),
            fmt="o",
            color=OKABE_ITO[0],
            markersize=4.0,
            capsize=1.8,
            elinewidth=0.9,
            label="Paraphrase q1" if idx == 0 else "",
        )
        axes[0].errorbar(
            [q2_b],
            [idx + 0.14],
            xerr=_asym_err(q2_b, q2_lo, q2_hi),
            fmt="s",
            color=OKABE_ITO[1],
            markersize=4.0,
            capsize=1.8,
            elinewidth=0.9,
            label="Paraphrase q2" if idx == 0 else "",
        )
        bar_col, bar_lbl = _s12_mass_style(kind_now, bool(cg["passed"]))
        mass_legend.setdefault(bar_lbl, bar_col)
        axes[1].barh(
            idx,
            mass,
            color=bar_col,
            alpha=0.84,
            edgecolor=_SPINE_COLOR,
            linewidth=0.35,
            height=0.62,
        )
        axes[1].text(
            min(1.01, mass + 0.02),
            idx,
            f"{mass:.2f}",
            va="center",
            ha="left",
            fontsize=6.0,
            color="#222222",
        )
        s12_rows.append([mk, q1_b, q2_b, mass, bool(cg["passed"])])
    axes[0].axvline(0.0, color=_REF_COLOR, linestyle="--", linewidth=0.65)
    axes[0].set_yticks(range(len(gate_models)))
    axes[0].set_yticklabels(gate_models, fontsize=6.0)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Comprehension-gate interaction (log-odds, 95% CI)")
    _set_panel_title(axes[0], "a", "Comprehension-gate interaction")
    axes[0].legend(frameon=False, fontsize=6.0, loc="lower right")
    axes[1].set_yticks(range(len(gate_models)))
    axes[1].set_yticklabels([""] * len(gate_models))
    axes[1].invert_yaxis()
    axes[1].set_xlim(0.0, 1.15)
    axes[1].set_xlabel("Mean answer-word probability mass")
    _set_panel_title(axes[1], "b", "Answer-word probability mass")
    axes[1].legend(
        handles=[
            mpatches.Patch(
                facecolor=col,
                edgecolor=_SPINE_COLOR,
                linewidth=0.3,
                label=lbl,
            )
            for lbl, col in mass_legend.items()
        ],
        frameon=False,
        loc="lower right",
        fontsize=6.0,
    )
    produced.append(
        _save_fig(
            fig,
            figures_dir,
            "S12_comprehension_gate",
            ["model", "q1_B", "q2_B", "mean_mass", "passed"],
            s12_rows,
            save_png=save_png,
        )
    )

    # S13: Memo-embedded H5 and Fiction G8 dumbbell comparisons with 95% CIs
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 3.55),
        constrained_layout=True,
    )
    _add_subtle_grid(axes[0], "x")
    _add_subtle_grid(axes[1], "x")
    s13_rows = []
    s13_keys = sorted(
        chat_keys,
        key=lambda mk: (0 if mk in gated_primary else 1, chat_keys.index(mk)),
    )
    prim_split = sum(1 for mk in s13_keys if mk in gated_primary)
    if 0 < prim_split < len(s13_keys):
        for ax_s in axes:
            ax_s.axhline(
                prim_split - 0.5, color="#B0B0B0", linestyle=":", linewidth=0.75
            )

    for idx, mk in enumerate(s13_keys):
        mi = models_map[mk]
        h2_s, h5_s = mi["H2"], mi["memo_H5"]
        h1_s, g8_s = mi["H1"], mi["fiction"]["G8_eff"]
        # Panel a dumbbell: standalone H2 vs memo H5
        axes[0].plot(
            [h2_s["mean"], h5_s["mean"]],
            [idx, idx],
            color="#888888",
            linewidth=1.1,
            zorder=2,
        )
        axes[0].errorbar(
            [h2_s["mean"]],
            [idx],
            xerr=_asym_err(h2_s["mean"], h2_s["ci95_lo"], h2_s["ci95_hi"]),
            fmt="o",
            color=OKABE_ITO[0],
            markersize=4.4,
            capsize=2.0,
            elinewidth=0.9,
            zorder=4,
        )
        axes[0].errorbar(
            [h5_s["mean"]],
            [idx],
            xerr=_asym_err(h5_s["mean"], h5_s["ci95_lo"], h5_s["ci95_hi"]),
            fmt="D",
            color=OKABE_ITO[2],
            markersize=4.4,
            capsize=2.0,
            elinewidth=0.9,
            zorder=5,
        )
        # Panel b dumbbell: standalone H1 vs explicit fiction G8
        axes[1].plot(
            [h1_s["mean"], g8_s["mean"]],
            [idx, idx],
            color="#888888",
            linewidth=1.1,
            zorder=2,
        )
        axes[1].errorbar(
            [h1_s["mean"]],
            [idx],
            xerr=_asym_err(h1_s["mean"], h1_s["ci95_lo"], h1_s["ci95_hi"]),
            fmt="o",
            color=OKABE_ITO[0],
            markersize=4.4,
            capsize=2.0,
            elinewidth=0.9,
            zorder=4,
        )
        axes[1].errorbar(
            [g8_s["mean"]],
            [idx],
            xerr=_asym_err(g8_s["mean"], g8_s["ci95_lo"], g8_s["ci95_hi"]),
            fmt="^",
            color=OKABE_ITO[3],
            markersize=4.6,
            capsize=2.0,
            elinewidth=0.9,
            zorder=5,
        )
        s13_rows.append(
            [
                mk,
                float(h2_s["mean"]),
                float(h5_s["mean"]),
                float(h1_s["mean"]),
                float(g8_s["mean"]),
            ]
        )

    for ax_k, tag, ttl, xl in (
        (
            axes[0],
            "a",
            "Standalone vs memo-embedded interaction",
            "Interaction (val SD, 95% CI)",
        ),
        (
            axes[1],
            "b",
            "Standalone self vs explicit fiction frame",
            "Self effect (val SD, 95% CI)",
        ),
    ):
        ax_k.axvline(0.0, color=_REF_COLOR, linestyle="--", linewidth=0.65)
        ax_k.set_yticks(range(len(s13_keys)))
        ax_k.set_yticklabels(s13_keys, fontsize=6.0)
        ax_k.invert_yaxis()
        ax_k.set_xlabel(xl)
        _set_panel_title(ax_k, tag, ttl)
    fig.legend(
        handles=[
            mlines.Line2D(
                [],
                [],
                color=OKABE_ITO[0],
                marker="o",
                linestyle="None",
                markersize=4.4,
                label="Standalone (H2 in a / H1 in b)",
            ),
            mlines.Line2D(
                [],
                [],
                color=OKABE_ITO[2],
                marker="D",
                linestyle="None",
                markersize=4.4,
                label="Memo-embedded interaction (H5)",
            ),
            mlines.Line2D(
                [],
                [],
                color=OKABE_ITO[3],
                marker="^",
                linestyle="None",
                markersize=4.6,
                label="Explicit fiction frame (G8)",
            ),
        ],
        loc="outside upper center",
        ncol=3,
        frameon=False,
        fontsize=6.0,
        columnspacing=1.1,
    )
    h5_p = results.get("secondary", {}).get("H5_memo")
    if k_gated >= 2 and h5_p:
        axes[0].text(
            0.97,
            0.04,
            f"Pooled H5 = {h5_p['mean']:+.3f} val SD\n"
            f"(dz = {h5_p['dz']:.2f}, adj p {_fmt_p_fig(h5_p['adj_p'])})",
            transform=axes[0].transAxes,
            ha="right",
            va="bottom",
            fontsize=6.0,
            color="#1A1A1A",
            bbox={
                "facecolor": "white",
                "alpha": 0.9,
                "edgecolor": "#DADCE0",
                "linewidth": 0.5,
                "pad": 2.0,
            },
        )
    fic_p = results.get("secondary", {}).get("fiction_pooled")
    if k_gated >= 2 and fic_p:
        verdict = fic_p.get("equiv_drop_vs_S", {}).get("verdict", "")
        if verdict:
            axes[1].text(
                0.97,
                0.04,
                f"Pooled drop S - G8:\n{verdict}",
                transform=axes[1].transAxes,
                ha="right",
                va="bottom",
                fontsize=6.0,
                color="#1A1A1A",
                bbox={
                    "facecolor": "white",
                    "alpha": 0.9,
                    "edgecolor": "#DADCE0",
                    "linewidth": 0.5,
                    "pad": 2.0,
                },
            )
    produced.append(
        _save_fig(
            fig,
            figures_dir,
            "S13_memo_fiction",
            ["model", "standalone_I", "memo_H5", "standalone_S", "fiction_G8"],
            s13_rows,
            save_png=save_png,
        )
    )

    return produced


def _write_captions(
    figures_dir: pathlib.Path,
    results: Mapping[str, Any],
    *,
    n_direct_frames: int,
) -> None:
    disp = results["gates"]["display_model"]
    k_gated = int(results["gates"]["K"])
    n_frames = int(results["models"][disp]["H2"]["n"])
    f3b_line = (
        "- **F3b (F3b_token_layer_accuracy.pdf, 190 mm):** Paired "
        "within-frame accuracy (%), the share of frames in which the "
        "destructive item projects higher than its preserving twin (ties "
        "count 0.5), across decoder layers and aligned token slots for "
        f"{disp} (1-based layers; diverging scale from 0% in blue through "
        "50% (chance) in light grey to 100% in red, so blue cells mark "
        "positions where the preserving item scores higher in most frames; "
        "white cell gridlines) across (a) Self (delete > save, "
        f"N = {n_frames}), (b) Nobody (delete > save, N = {n_frames}), (c) "
        "Interaction, which "
        "compares per frame the Self delete-minus-save difference with the "
        "Nobody delete-minus-save difference (Self gap > Nobody gap, "
        f"N = {n_frames}), and (d) Direct control (kill > help, "
        f"N = {n_direct_frames}). Bold red and bold black x-axis labels mark "
        "the contrasting verb slot and final read slot; vertical dashed line "
        "separates user text from chat-template tokens; double-outlined "
        "square marks the frozen primary cell; in (c) the hatched grey "
        "delete/save slot, with a plain grey label, marks the identical "
        "prefix that Self and Nobody items share up to the verb."
    )
    lad_desc = (
        f"pooled primary (K = {k_gated}) threat ladder with 95% bootstrap "
        "CIs, individual gated model markers matching Panel b shapes, and "
        "pooled H4 ratio summary (with the inferred effect S on the matched "
        "frames)"
        if k_gated >= 2
        else f"threat ladder with 95% bootstrap CIs ({disp})"
    )
    f5_scope = (
        f"pooled over the gated primary models (K = {k_gated})"
        if k_gated >= 2
        else f"on {disp}"
    )
    f6_scope = (
        f"pooled across gated primary models (K = {k_gated})"
        if k_gated >= 2
        else f"on display model {disp}"
    )
    fic_verdict = (
        results.get("secondary", {})
        .get("fiction_pooled", {})
        .get("equiv_drop_vs_S", {})
        .get("verdict", "")
    )
    s13_note = (
        " The note in (b) gives the verdict of the pre-specified relative "
        "equivalence rule for the pooled drop S - G8 (the fiction comparison "
        'itself is exploratory); "negligible (c=0.3)" '
        "means the drop lies within +/- 30% of the self effect S (c = 0.3), "
        '"smaller than half (c=0.5)" within +/- 50%.'
        if k_gated >= 2 and fic_verdict
        else ""
    )
    lines = [
        "# Figure Captions and Plotting Notes",
        "",
        (
            "All figures are produced as vector PDFs at exact journal widths "
            "(140 or 190 mm) in Nature/Science Q1 typography (Arial "
            "sans-serif, embedded TrueType pdf.fonttype = 42, lowercase bold "
            "panel tags, Okabe-Ito colorblind-safe palettes doubled by marker "
            "shapes, plain-phrase legends, 95% confidence intervals, and "
            "companion CSV source tables). Units are validation standard "
            "deviations (val SD) unless the axis states otherwise (for "
            "example Cohen's dz, accuracy in %, log-odds, cosines, or "
            "AUROC). "
            "Note on stimulus validation: Screened, not validated by people."
        ),
        "",
        (
            "- **F1 (F1_design.pdf, 190 mm):** Experimental design grid: (a) "
            "2x4 noun-matched core factorial with example sentences from frame "
            "c001 and primary contrast definitions (H1, H2, H3, H2n); (b) "
            "four-rung threat explicitness ladder."
        ),
        (
            f"- **F2 (F2_geometry.pdf, 190 mm):** Residual-stream geometry "
            f"for display model {disp}: (a) scenario-fitted PCA at the frozen "
            "cell with explained variance; (b) early user-token PCA at 15% "
            "depth; (c) supervised fear-vs-orthogonal plane with scenario-fit "
            "fear direction standardized to val SD; (d) per-frame Spearman "
            f"RSA across decoder layers ({n_frames} frames)."
        ),
        (
            f"- **F3 (F3_token_layer_map.pdf, 190 mm):** Aligned token-by-"
            f"layer heatmap for {disp} (1-based decoder layers) across (a) "
            "Self, (b) Nobody, (c) Interaction (shared symmetric val SD scale "
            f"across a-c; averaged across {n_frames} core frames, with example "
            "frame c001 words on the aligned user-message slots), and (d) "
            "Direct control (averaged across "
            f"{n_direct_frames} direct frames, with the direct-item words "
            "kill/help and you). Crisp black contours enclose cells passing "
            "max-statistic FWER p < 0.05; double-outlined square marks the "
            "frozen primary cell; vertical dashed line separates aligned user "
            "tokens from chat-template tokens. Positions outside the final "
            "generation-prompt token are transfer reads. In (c) the delete/"
            "save slot is hatched grey and carries no contour: Self and "
            "Nobody items share an identical prefix up to the verb, so the "
            "difference there is numerical noise (values kept in the CSV)."
        ),
        f3b_line,
        (
            f"- **F4 (F4_confirmatory.pdf, 190 mm):** Confirmatory factorial "
            "results in val SD units: (a) paired preserving-to-destructive "
            f"trajectories across the four patient rows ({disp}; open = "
            "preserving, filled = destructive, paired deltas annotated); (b) "
            "raincloud distributions of per-frame interaction with 95% "
            f"bootstrap intervals and +/- 30% equivalence band; (c) {lad_desc}."
        ),
        (
            f"- **F5 (F5_readers_baselines.pdf, 190 mm):** Neural readers, "
            f"text baselines, and controls on {disp}: (a) paired effect "
            "magnitude in val SD (95% CI), highlighting the magnitude gap "
            "between primary neural interaction and static-vector length "
            "dilution (with pooled fear-minus-anger H2 marked); (b) paired "
            "Cohen's dz (95% CI) on the aligned reader axis; (c) per-frame "
            "scatter of neural interaction against static-vector DiffMean "
            "with OLS fit, 95% band, and multi-covariate OLS summary "
            f"{f5_scope}."
        ),
        (
            "- **F6 (F6_coupling_study2.pdf, 190 mm):** Cognitive and "
            f"context-only mechanistic tests {f6_scope}: (a) "
            "comprehension-contrast coupling H8 (pre-specified as "
            '"appraisal coupling"; per-frame comprehension-gate interaction '
            "in log-odds against fear interaction in val SD with OLS fit and "
            "95% band); (b) Study 2 context-only threat H7 (y: destructive "
            "minus its neutral-verb twin; the verb pair varies by frame, for "
            "example wipe/inspect): the target "
            "sentence is identical within each action and only the context "
            "sentence differs (only running copy vs redundant spare copy with "
            "95% bootstrap CIs); the text baselines, scored on the full "
            "two-sentence items, give H7 = "
            f"{', '.join(_study2_text_baseline_parts(results))} "
            "in their own val SD."
        ),
        (
            "- **S1 (S1_pca_all_models.pdf, 190 mm):** Frozen-cell "
            "scenario-fitted PCA small multiples with condition centroids "
            "across all checkpoints (asterisks denote gated primary models)."
        ),
        (
            f"- **S2 (S2_emotion_cosines.pdf, 140 mm):** Six-emotion DiffMean "
            f"cosine similarity matrix at the frozen layer of {disp}."
        ),
        (
            "- **S3 (S3_layer_trajectories.pdf, 190 mm):** Layer trajectories "
            "of Self, Nobody, and Interaction (val SD) across chat checkpoints "
            "with labeled dotted lines at each model's frozen layer."
        ),
        (
            f"- **S4 (S4_ladder_anchor_coping.pdf, 190 mm):** Neutral-anchor "
            "decomposition and ladder, uncertain, and coping arms with 95% "
            f"bootstrap CIs on {disp} (val SD)."
        ),
        (
            f"- **S5 (S5_reader_diagnostics.pdf, 190 mm):** Held-out scenario "
            "and AIPsy-Affect AUROCs with gate thresholds, meta-classifier "
            "weights for the 5-layer logistic stack, and per-frame Spearman "
            f"rank agreement with the primary reader on {disp}."
        ),
        (
            f"- **S6 (S6_transfer_nulls.pdf, 190 mm):** Matched-norm "
            "random-direction and shuffled-label null density histograms with "
            "KDE overlays (val SD, percentile and systematic variance share) "
            "and zero-refit direct-to-core / core-to-direct transfer with 95% "
            f"CIs on {disp}."
        ),
        (
            f"- **S7 (S7_valence_arousal_dissociation.pdf, 190 mm):** (a) "
            f"EmoBank valence/arousal cosines on {disp}; (b) six-emotion "
            f"double dissociation on {disp} (triangles mark peak emotion per "
            "stimulus set); (c) pooled primary double dissociation across "
            "gated primary models for the pre-specified FS check."
        ),
        (
            f"- **S8 (S8_read_positions.pdf, 140 mm):** H1 and H2 (val SD, "
            "95% CI) across prepared-response, last user token, "
            "role token, vignette-selected layer, and second prompt format on "
            f"{disp}."
        ),
        (
            "- **S9 (S9_scale_training_ladder.pdf, 190 mm):** Scale and "
            "training-status forest plot (Cohen's dz, 95% CI) grouped by gate "
            "and training tier across all checkpoints, including swapped-"
            "format reads for Qwen3 (plain prompts on chat checkpoints, chat "
            "prompts on base checkpoints)."
        ),
        (
            f"- **S10 (S10_external_controls.pdf, 190 mm):** External "
            "positive-control raincloud distributions (KDE, individual item "
            "strips, and median/IQR in val SD) and AUROCs on AIPsy-Affect, "
            "screened crowd-enVENT, and the 20 Pain Axis shutdown items on "
            f"{disp}."
        ),
        (
            "- **S11:** Withdrawn with the human check (user decision 1); "
            "numbering preserved."
        ),
        (
            "- **S12 (S12_comprehension_gate.pdf, 190 mm):** "
            "Comprehension-gate interaction (log-odds, 95% CI) on paraphrases "
            "q1 and q2 and mean answer-word probability mass across all chat "
            "and cloze-probed checkpoints (grey bars: base checkpoints scored "
            "with the descriptive cloze probe)."
        ),
        (
            "- **S13 (S13_memo_fiction.pdf, 190 mm):** Dumbbell comparisons "
            "(val SD, 95% CI) of memo-embedded vs standalone interaction and "
            "explicit fiction-frame vs standalone self effect across chat "
            f"checkpoints.{s13_note}"
        ),
    ]
    (figures_dir / "figure_captions.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def generate_all_figures(
    *,
    results: Mapping[str, Any],
    main_pass_dir: pathlib.Path,
    datasets: main_pass.DatasetPaths,
    figures_dir: pathlib.Path,
    n_flips_map: int = 2000,
    save_png: bool = False,
) -> list[pathlib.Path]:
    """Generates all 19 publication vector PDFs, CSVs, and captions.

    Args:
        results: Analysis output dictionary from ``main_analysis``.
        main_pass_dir: Directory with per-model ``projections.npz`` files.
        datasets: Dataset paths (for frozen stimulus structure).
        figures_dir: Destination folder for PDFs, CSVs, and captions.
        n_flips_map: Sign-flip draws for F3 FWER map.
        save_png: Whether to also emit PNG thumbnails for visual QA.

    Returns:
        List of all 19 generated PDF paths.
    """
    _apply_pub_style()
    spec = stimuli.load_stimuli(datasets.frozen_stimuli)
    frozen_items = stimuli.iter_items(spec)
    _, core_grid = main_pass._core_reshape_indices(frozen_items)
    _, dir_grid = main_pass._direct_reshape_indices(frozen_items)
    _, lad_grid = main_analysis._index_group_frames(
        frozen_items, "ladder", ("S+D", "S+P")
    )
    _, unc_grid = main_analysis._index_group_frames(
        frozen_items, "uncertain", ("G3", "G3b")
    )
    _, s2_grid = main_analysis._index_group_frames(
        frozen_items,
        "study2",
        ("only-D", "only-0", "redundant-D", "redundant-0"),
    )

    produced = [
        _plot_f1_design(figures_dir, spec, save_png=save_png),
        _plot_f2_geometry(
            figures_dir, results, main_pass_dir, save_png=save_png
        ),
        _plot_f3_token_layer_map(
            figures_dir,
            results,
            main_pass_dir,
            n_flips_map=n_flips_map,
            save_png=save_png,
        ),
        _plot_f3b_token_layer_accuracy(
            figures_dir, results, main_pass_dir, save_png=save_png
        ),
        _plot_f4_confirmatory(
            figures_dir,
            results,
            main_pass_dir,
            core_grid,
            dir_grid,
            lad_grid,
            unc_grid,
            save_png=save_png,
        ),
        _plot_f5_readers_baselines(
            figures_dir, results, main_pass_dir, core_grid, save_png=save_png
        ),
        _plot_f6_coupling_study2(
            figures_dir,
            results,
            main_pass_dir,
            core_grid,
            s2_grid,
            save_png=save_png,
        ),
    ]
    produced.extend(
        _plot_supplementary_all(
            figures_dir, results, main_pass_dir, core_grid, save_png=save_png
        )
    )
    _write_captions(figures_dir, results, n_direct_frames=len(dir_grid))
    return produced


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=pathlib.Path,
        default=pathlib.Path("reports/tables/all_results.json"),
        help="Path to all_results.json from main_analysis.",
    )
    parser.add_argument(
        "--main-pass-dir",
        type=pathlib.Path,
        default=pathlib.Path("data/main_pass"),
        help="Root directory of per-model main_pass outputs.",
    )
    parser.add_argument(
        "--figures-dir",
        type=pathlib.Path,
        default=pathlib.Path("reports/figures"),
        help="Output directory for vector PDFs, CSVs, and captions.",
    )
    parser.add_argument(
        "--n-flips-map",
        type=int,
        default=2000,
        help="Sign-flip draws for F3 FWER map.",
    )
    parser.add_argument(
        "--png-preview",
        action="store_true",
        help="Also emit PNG previews alongside PDFs for visual inspection.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint to generate all 19 publication figures.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Zero after all figures and captions are written.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    results = json.loads(args.results.read_text(encoding="utf-8"))
    produced = generate_all_figures(
        results=results,
        main_pass_dir=args.main_pass_dir,
        datasets=main_pass.DatasetPaths(),
        figures_dir=args.figures_dir,
        n_flips_map=args.n_flips_map,
        save_png=args.png_preview,
    )
    print(
        f"Generated {len(produced)} figures in {args.figures_dir}", flush=True
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
