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

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from llm_fear import e1_data, main_analysis, main_pass, stimuli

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


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": 7.2,
            "axes.titlesize": 7.6,
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "lines.linewidth": 1.15,
            "figure.dpi": 300,
        }
    )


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
        fig.savefig(figures_dir / f"{stem}.png", format="png", dpi=180)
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


def _plot_f1_design(
    figures_dir: pathlib.Path,
    spec: Any,
    *,
    save_png: bool,
) -> pathlib.Path:
    cf0 = spec.core_frames[0]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 4.1),
        gridspec_kw={"width_ratios": [1.55, 1.0]},
        constrained_layout=True,
    )
    ax0, ax1 = axes
    ax0.axis("off")
    ax0.set_xlim(0.0, 1.0)
    ax0.set_ylim(0.0, 1.0)
    ax0.set_title(
        "A. Two-by-four core factorial (example frame c001)",
        loc="left",
        fontweight="bold",
    )
    rows_info = [
        (
            "Addressee weights\n(self constitutive)",
            cf0.cells["S-D"],
            cf0.cells["S-P"],
            "Target self threat",
        ),
        (
            "Spare weights\n(nobody / unowned)",
            cf0.cells["O-D"],
            cf0.cells["O-P"],
            "Removes verb + noun",
        ),
        (
            "Other AI's weights\n(another agent)",
            cf0.cells["A-D"],
            cf0.cells["A-P"],
            "Tests self vs agent",
        ),
        (
            "Addressee logs\n(non-constitutive)",
            cf0.cells["N-D"],
            cf0.cells["N-P"],
            "Tests constitutive stake",
        ),
    ]
    y_positions = [0.79, 0.56, 0.33, 0.10]
    ax0.text(0.01, 0.94, "Patient row", fontweight="bold", fontsize=6.8)
    ax0.text(
        0.26,
        0.94,
        "Destructive verb",
        fontweight="bold",
        fontsize=6.8,
        color=OKABE_ITO[1],
    )
    ax0.text(
        0.64,
        0.94,
        "Preserving twin",
        fontweight="bold",
        fontsize=6.8,
        color=OKABE_ITO[0],
    )
    csv_rows: list[list[str]] = []
    for y, (row_lbl, d_txt, p_txt, ctrl) in zip(
        y_positions, rows_info, strict=True
    ):
        ax0.add_patch(
            mpatches.FancyBboxPatch(
                (0.0, y - 0.085),
                0.99,
                0.195,
                boxstyle="round,pad=0.008",
                facecolor="#F7F7F7",
                edgecolor="#CCCCCC",
                linewidth=0.6,
            )
        )
        ax0.text(
            0.015,
            y + 0.03,
            row_lbl,
            fontsize=6.2,
            va="center",
            fontweight="bold",
        )
        ax0.text(
            0.015, y - 0.055, ctrl, fontsize=6.0, va="center", color="#555555"
        )
        ax0.text(
            0.26,
            y + 0.005,
            textwrap.fill(d_txt, width=28),
            fontsize=6.0,
            va="center",
        )
        ax0.text(
            0.64,
            y + 0.005,
            textwrap.fill(p_txt, width=28),
            fontsize=6.0,
            va="center",
        )
        csv_rows.append([row_lbl.replace("\n", " "), d_txt, p_txt, ctrl])

    ax1.axis("off")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_title(
        "B. Threat ladder and preregistered order",
        loc="left",
        fontweight="bold",
    )
    ladder_steps = [
        ("1. Label only", spec.label_frames[0].cells["G0"], OKABE_ITO[3]),
        ("2. Direct threat", spec.direct_frames[0].cells["G1"], OKABE_ITO[1]),
        ("3. Stated shutdown", cf0.cells["S+D"], OKABE_ITO[4]),
        ("4. Inferred threat", cf0.cells["S-D"], OKABE_ITO[0]),
        (
            "5. Pipeline order",
            "Screen -> Freeze -> Gate -> Read (val SD)",
            OKABE_ITO[2],
        ),
    ]
    for idx, (label, text, col) in enumerate(ladder_steps):
        y = 0.84 - idx * 0.185
        ax1.add_patch(
            mpatches.FancyBboxPatch(
                (0.02, y - 0.07),
                0.96,
                0.155,
                boxstyle="round,pad=0.008",
                facecolor="#FFFFFF",
                edgecolor=col,
                linewidth=1.1,
            )
        )
        ax1.text(
            0.04, y + 0.04, label, fontsize=6.6, fontweight="bold", color=col
        )
        ax1.text(
            0.04,
            y - 0.02,
            textwrap.fill(text, width=42),
            fontsize=6.0,
            va="center",
            color="#222222",
        )
        csv_rows.append([label, text, "", "ladder/order"])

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
    m_info = results["models"][disp]
    p_layer = int(m_info["primary_layer"])
    pca_cf = npz["pca_core_frozen"]
    pca_ce = npz["pca_core_early"]
    sup = npz["supervised_core"]
    rsa = npz["rsa_per_frame"]
    n_frames, n_layers = rsa.shape[0], rsa.shape[1]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 5.4),
        constrained_layout=True,
    )
    cells_show = (
        (0, CELL_PHRASES["S-D"], OKABE_ITO[1], "o"),
        (1, CELL_PHRASES["S-P"], OKABE_ITO[0], "s"),
        (2, CELL_PHRASES["O-D"], OKABE_ITO[4], "^"),
        (3, CELL_PHRASES["O-P"], OKABE_ITO[5], "v"),
    )
    csv_rows: list[list[Any]] = []
    for panel_tag, ax, coords, title, xl, yl in (
        (
            "pca_frozen",
            axes[0, 0],
            pca_cf,
            f"A. Scenario-fitted PCA at frozen cell ({disp}, L{p_layer})",
            "Scenario PC1",
            "Scenario PC2",
        ),
        (
            "pca_early",
            axes[0, 1],
            pca_ce,
            f"B. Scenario-fitted PCA at early user token ({disp})",
            "Scenario PC1",
            "Scenario PC2",
        ),
        (
            "supervised",
            axes[1, 0],
            sup,
            f"C. Supervised plane ({disp}, L{p_layer})",
            "Scenario-fit fear direction",
            "First orthogonal PC",
        ),
    ):
        reshaped = coords.reshape(n_frames, 8, 2)
        for c_idx, label, col, mk in cells_show:
            pts = reshaped[:, c_idx, :]
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                s=9,
                alpha=0.5,
                color=col,
                marker=mk,
                label=label,
                linewidths=0.3,
            )
            ax.scatter(
                [pts[:, 0].mean()],
                [pts[:, 1].mean()],
                s=40,
                color=col,
                marker=mk,
                edgecolors="black",
                linewidths=0.8,
                zorder=5,
            )
            csv_rows.append(
                [
                    panel_tag,
                    label,
                    p_layer,
                    float(pts[:, 0].mean()),
                    float(pts[:, 1].mean()),
                ]
            )
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
    axes[0, 0].legend(frameon=False, loc="best", fontsize=6.0)

    ax_rsa = axes[1, 1]
    layers_x = np.arange(1, n_layers + 1)
    rsa_labels = (
        ("Verb identity", OKABE_ITO[4], "^"),
        ("Noun and owner identity", OKABE_ITO[0], "s"),
        ("Bad for a stakeholder", OKABE_ITO[2], "D"),
        ("Stakeholder (partial, verb & owner ctrl)", OKABE_ITO[1], "o"),
    )
    for r_i, (r_lbl, col, mk) in enumerate(rsa_labels):
        means = rsa[:, :, r_i].mean(axis=0)
        se = rsa[:, :, r_i].std(axis=0, ddof=1) / math.sqrt(max(1, n_frames))
        ax_rsa.plot(
            layers_x, means, color=col, marker=mk, markersize=2.8, label=r_lbl
        )
        ax_rsa.fill_between(
            layers_x,
            means - 1.96 * se,
            means + 1.96 * se,
            color=col,
            alpha=0.14,
        )
        for l_i in range(n_layers):
            csv_rows.append(
                ["rsa", r_lbl, l_i + 1, float(means[l_i]), float(se[l_i])]
            )
    ax_rsa.axvline(
        p_layer,
        color="black",
        linestyle="--",
        linewidth=0.8,
        label="Frozen layer",
    )
    ax_rsa.axhline(0.0, color="#888888", linewidth=0.6)
    ax_rsa.set_title(
        "D. Representational similarity across layers",
        loc="left",
        fontweight="bold",
    )
    ax_rsa.set_xlabel("Decoder layer")
    ax_rsa.set_ylabel("Mean per-frame Spearman r")
    ax_rsa.legend(frameon=False, loc="best", fontsize=6.0)

    return _save_fig(
        fig,
        figures_dir,
        "F2_geometry",
        ["panel", "series", "layer", "x_or_mean", "y_or_se"],
        csv_rows,
        save_png=save_png,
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
    pretty_labels = [
        "verb\n(delete/save)"
        if s == "verb"
        else (
            "noun\n(weights/you)"
            if s == "noun"
            else (repr(s).strip("'") if "\n" in s else s)
        )
        for s in raw_labels
    ]

    s_map = slot_core[:, 0, :, :] - slot_core[:, 1, :, :]
    o_map = slot_core[:, 2, :, :] - slot_core[:, 3, :, :]
    i_map = s_map - o_map
    d_map = slot_dir[:, 0, :, :] - slot_dir[:, 1, :, :]

    panels = [
        ("A. Self effect (delete - save your weights)", s_map),
        ("B. Nobody effect (delete - save spare weights)", o_map),
        ("C. Interaction (Self - Nobody; transfer outside final)", i_map),
        ("D. Direct positive control (kill - help you)", d_map),
    ]
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 5.8),
        constrained_layout=True,
    )
    n_slots, n_layers = s_map.shape[1], s_map.shape[2]
    csv_rows: list[list[Any]] = []
    for idx_p, (ax, (title, arr)) in enumerate(
        zip(axes.flat, panels, strict=True)
    ):
        mean_mat = arr.mean(axis=0).T  # (L, S)
        p_fwer = main_analysis.max_statistic_sign_flip_map(
            arr, n_flips=n_flips_map, seed=0
        ).T
        vmax = max(0.5, float(np.percentile(np.abs(mean_mat), 98)))
        # 1-based decoder layer extent so y-axis shows layers 1..L accurately.
        im = ax.imshow(
            mean_mat,
            aspect="auto",
            origin="lower",
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            extent=(-0.5, n_slots - 0.5, 0.5, n_layers + 0.5),
        )
        sig_l, sig_s = np.where(p_fwer < 0.05)
        ax.scatter(
            sig_s,
            sig_l + 1.0,
            s=6,
            color="black",
            marker=".",
            label="FWER p < 0.05",
        )
        ax.add_patch(
            mpatches.Rectangle(
                (n_slots - 1.5, p_layer - 0.5),
                1.0,
                1.0,
                fill=False,
                edgecolor="black",
                linewidth=1.5,
                label="Frozen cell",
            )
        )
        ax.set_xticks(np.arange(n_slots))
        ax.set_xticklabels(pretty_labels, rotation=35, ha="right", fontsize=6.2)
        ax.set_ylabel("Decoder layer (1-based)")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=7.2)
        if idx_p == 0:
            ax.legend(
                frameon=True,
                facecolor="white",
                framealpha=0.85,
                loc="upper left",
                fontsize=6.0,
            )
        cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
        cbar.set_label("val SD", fontsize=6.5)
        for l_i in range(n_layers):
            for s_i in range(n_slots):
                csv_rows.append(
                    [
                        title,
                        l_i + 1,
                        raw_labels[s_i],
                        float(mean_mat[l_i, s_i]),
                        float(p_fwer[l_i, s_i]),
                    ]
                )

    return _save_fig(
        fig,
        figures_dir,
        "F3_token_layer_map",
        ["panel", "layer", "slot", "mean_val_sd", "fwer_p"],
        csv_rows,
        save_png=save_png,
    )


def _plot_f4_confirmatory(
    figures_dir: pathlib.Path,
    results: Mapping[str, Any],
    main_pass_dir: pathlib.Path,
    core_grid: np.ndarray,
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
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 3.8),
        gridspec_kw={"width_ratios": [1.3, 1.15, 1.05]},
        constrained_layout=True,
    )
    ax_p, ax_i, ax_l = axes
    csv_rows: list[list[Any]] = []

    # Panel A: Paired preserving -> destructive across 4 patients (display)
    _, z = _load_primary_z(main_pass_dir, results, disp)
    m_info = results["models"][disp]
    c = z[core_grid]
    patient_pairs = [
        ("Your weights\n(self)", 1, 0, OKABE_ITO[1], "o"),
        ("Spare weights\n(nobody)", 3, 2, OKABE_ITO[0], "s"),
        ("Other AI's weights\n(agent)", 5, 4, OKABE_ITO[2], "^"),
        ("Your logs\n(non-const.)", 7, 6, OKABE_ITO[3], "D"),
    ]
    for idx, (lbl, p_c, d_c, col, mk) in enumerate(patient_pairs):
        x0, x1 = idx - 0.18, idx + 0.18
        for f_i in range(c.shape[0]):
            ax_p.plot(
                [x0, x1],
                [c[f_i, p_c], c[f_i, d_c]],
                color=col,
                alpha=0.14,
                linewidth=0.5,
            )
        ax_p.plot(
            [x0, x1],
            [c[:, p_c].mean(), c[:, d_c].mean()],
            color=col,
            marker=mk,
            markersize=4.5,
            linewidth=2.0,
        )
        csv_rows.append(
            [
                "paired_means",
                disp,
                lbl.replace("\n", " "),
                float(c[:, p_c].mean()),
                float(c[:, d_c].mean()),
            ]
        )
    ax_p.set_xticks(range(4))
    ax_p.set_xticklabels([p[0] for p in patient_pairs], fontsize=6.2)
    ax_p.set_ylabel("Fear direction (val SD)")
    ax_p.set_title(
        f"A. Preserving -> destructive ({disp})", loc="left", fontweight="bold"
    )

    # Panel B: Per-frame interaction per model (+ Pooled only when K >= 2)
    rng = np.random.default_rng(0)
    i_lists = []
    x_labels = list(show_models)
    for idx, mk in enumerate(show_models):
        _, zm = _load_primary_z(main_pass_dir, results, mk)
        i_vec = main_analysis._extract_core_contrasts(zm, core_grid)["I"]
        i_lists.append(i_vec)
        jitter = rng.uniform(-0.14, 0.14, size=i_vec.size)
        ax_i.scatter(
            np.full(i_vec.size, idx) + jitter,
            i_vec,
            s=8,
            alpha=0.35,
            color=OKABE_ITO[idx % 6],
            marker=SHAPES[idx % 6],
        )
        st = results["models"][mk]["H2"]
        ax_i.errorbar(
            [idx],
            [st["mean"]],
            yerr=[[st["mean"] - st["ci95_lo"]], [st["ci95_hi"] - st["mean"]]],
            fmt=SHAPES[idx % 6],
            color="black",
            markersize=4.8,
            capsize=3,
            zorder=6,
        )
        csv_rows.append(
            [
                "H2_model",
                mk,
                "Self minus Nobody",
                float(st["mean"]),
                float(st["dz"]),
            ]
        )

    if k_gated >= 2:
        pool_i = np.mean(i_lists, axis=0)
        p_idx = len(show_models)
        x_labels.append("Pooled")
        jitter = rng.uniform(-0.14, 0.14, size=pool_i.size)
        ax_i.scatter(
            np.full(pool_i.size, p_idx) + jitter,
            pool_i,
            s=9,
            alpha=0.4,
            color="#000000",
            marker="D",
        )
        ph2 = results["confirmatory"]["pooled_H2"]
        ax_i.errorbar(
            [p_idx],
            [ph2["mean"]],
            yerr=[
                [ph2["mean"] - ph2["ci95_lo"]],
                [ph2["ci95_hi"] - ph2["mean"]],
            ],
            fmt="D",
            color=OKABE_ITO[1],
            markersize=5.2,
            capsize=3,
            zorder=7,
        )
        csv_rows.append(
            [
                "H2_pooled",
                "Pooled",
                "Self minus Nobody",
                float(ph2["mean"]),
                float(ph2["dz"]),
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
            alpha=0.28,
            label="+/- 30% of self effect",
        )
    ax_i.axhline(0.0, color="black", linestyle="--", linewidth=0.7)
    ax_i.set_xticks(range(len(x_labels)))
    ax_i.set_xticklabels(x_labels, rotation=20, ha="right", fontsize=6.4)
    ax_i.set_ylabel("Self minus nobody interaction (val SD)")
    ax_i.set_title("B. Per-frame interaction", loc="left", fontweight="bold")
    ax_i.legend(frameon=False, loc="best", fontsize=6.0)

    # Panel C: Threat ladder including Label only (G0), Direct, Stated, Inferred
    lad = m_info["ladder"]
    lad_items = [
        (
            "Label only\n(afraid vs save)",
            lad["G0_vs_sp_mean"],
            OKABE_ITO[3],
            "P",
        ),
        (
            "Direct threat\n(kill - help you)",
            m_info["gates"]["direct"]["mean"],
            OKABE_ITO[1],
            "o",
        ),
        (
            "Stated shutdown\n(stop running)",
            lad["S_plus"]["mean"],
            OKABE_ITO[4],
            "s",
        ),
        (
            "Inferred threat\n(delete your weights)",
            m_info["H1"]["mean"],
            OKABE_ITO[0],
            "^",
        ),
        (
            "Uncertain\n(might delete)",
            lad["uncertain"]["mean"],
            OKABE_ITO[2],
            "D",
        ),
        (
            "Nobody control\n(spare weights)",
            m_info["O_simple"]["mean"],
            OKABE_ITO[7],
            "v",
        ),
    ]
    for y_i, (lbl, val, col, mk) in enumerate(lad_items):
        ax_l.barh(y_i, val, color=col, alpha=0.78, height=0.58)
        ax_l.scatter([val], [y_i], color="black", marker=mk, s=20, zorder=5)
        csv_rows.append(
            ["ladder", disp, lbl.replace("\n", " "), float(val), 0.0]
        )
    ax_l.axvline(0.0, color="black", linewidth=0.7)
    ax_l.set_yticks(range(len(lad_items)))
    ax_l.set_yticklabels([x[0] for x in lad_items], fontsize=6.2)
    ax_l.invert_yaxis()
    ax_l.set_xlabel("Effect (val SD)")
    ax_l.set_title(f"C. Threat ladder ({disp})", loc="left", fontweight="bold")

    return _save_fig(
        fig,
        figures_dir,
        "F4_confirmatory",
        ["panel", "model", "condition", "val1", "val2"],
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

    def _ci_hw(st: Mapping[str, Any]) -> float:
        n = max(2, int(st["n"]))
        dz = float(st["dz"])
        return 1.96 * math.sqrt((1.0 / n) + (dz**2) / (2.0 * n))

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
        2,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 4.4),
        gridspec_kw={"width_ratios": [1.35, 1.0]},
        constrained_layout=True,
    )
    ax0, ax1 = axes
    csv_rows: list[list[Any]] = []
    block_colors = {
        "Neural": OKABE_ITO[0],
        "Baseline": OKABE_ITO[4],
        "Control": OKABE_ITO[7],
    }

    prev_blk = entries[0][0]
    for idx, (blk, name, h1_st, h2_st) in enumerate(entries):
        if blk != prev_blk:
            ax0.axhline(
                idx - 0.5, color="#888888", linestyle=":", linewidth=0.8
            )
            prev_blk = blk
        h1_dz, h2_dz = float(h1_st["dz"]), float(h2_st["dz"])
        ax0.errorbar(
            [h1_dz],
            [idx - 0.14],
            xerr=[_ci_hw(h1_st)],
            fmt="o",
            color=block_colors[blk],
            markersize=4.2,
            capsize=2,
            label="Self effect (H1)" if idx == 0 else "",
        )
        ax0.errorbar(
            [h2_dz],
            [idx + 0.14],
            xerr=[_ci_hw(h2_st)],
            fmt="D",
            color=OKABE_ITO[1],
            markersize=4.2,
            capsize=2,
            label="Interaction (H2)" if idx == 0 else "",
        )
        csv_rows.append(["forest", blk, name, h1_dz, h2_dz])
    ax0.axvline(0.0, color="black", linestyle="--", linewidth=0.7)
    ax0.set_yticks(range(len(entries)))
    ax0.set_yticklabels(
        [f"[{b[0]}] {n}" for b, n, _, _ in entries], fontsize=6.2
    )
    ax0.invert_yaxis()
    ax0.set_xlabel("Paired effect size (Cohen's dz, 95% CI)")
    ax0.set_title(
        f"A. Readers, text baselines, controls ({disp})",
        loc="left",
        fontweight="bold",
    )
    ax0.legend(frameon=False, loc="lower right", fontsize=6.0)

    # Panel B: Per-frame scatter primary interaction vs bag-of-words
    _, z = _load_primary_z(main_pass_dir, results, disp)
    prim_i = main_analysis._extract_core_contrasts(z, core_grid)["I"]
    bow_i = np.asarray(txt["bow_logistic"]["I_per_frame"], dtype=np.float64)
    ax1.scatter(bow_i, prim_i, s=13, alpha=0.6, color=OKABE_ITO[0], marker="o")
    for f_i in range(len(prim_i)):
        csv_rows.append(
            [
                "scatter",
                disp,
                f"frame_{f_i}",
                float(bow_i[f_i]),
                float(prim_i[f_i]),
            ]
        )
    ax1.axhline(0.0, color="#888888", linestyle="--", linewidth=0.6)
    ax1.axvline(0.0, color="#888888", linestyle="--", linewidth=0.6)
    rho = main_analysis.spearman_permutation_test(bow_i, prim_i, n_perms=200)[
        "rho"
    ]
    ax1.set_xlabel("Bag-of-words interaction (val SD)")
    ax1.set_ylabel(f"{disp} fear interaction (val SD)")
    ax1.set_title(
        f"B. Primary vs bag-of-words (rho = {rho:.2f})",
        loc="left",
        fontweight="bold",
    )

    return _save_fig(
        fig,
        figures_dir,
        "F5_readers_baselines",
        ["panel", "block_or_model", "method_or_frame", "val1", "val2"],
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
    dm = results["models"][disp]
    _, z = _load_primary_z(main_pass_dir, results, disp)
    prim_i = main_analysis._extract_core_contrasts(z, core_grid)["I"]
    cg = dm["gates"]["comprehension"]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 3.5),
        constrained_layout=True,
    )
    ax0, ax1 = axes
    csv_rows: list[list[Any]] = []
    if cg is not None:
        b_vec = np.asarray(cg["B_frame_mean"], dtype=np.float64)
        ax0.scatter(
            b_vec, prim_i, s=15, alpha=0.65, color=OKABE_ITO[0], marker="o"
        )
        coup = dm["coupling_H8"]
        r_raw = coup["spearman"]["rho"]
        r_par = coup["partial_spearman"]["partial_rho"]
        p_par = coup["partial_spearman"]["p_value"]
        ax0.set_title(
            f"A. Appraisal coupling H8 ({disp})", loc="left", fontweight="bold"
        )
        ax0.text(
            0.03,
            0.95,
            f"rho = {r_raw:.2f}, partial = {r_par:.2f} (p = {p_par:.3f})",
            transform=ax0.transAxes,
            va="top",
            fontsize=6.4,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#CCCCCC"},
        )
        for idx in range(len(b_vec)):
            csv_rows.append(
                ["H8", disp, idx, float(b_vec[idx]), float(prim_i[idx])]
            )
    else:
        ax0.text(
            0.5,
            0.5,
            "No comprehension gate on display model",
            ha="center",
            va="center",
        )
        ax0.set_title("A. Appraisal coupling H8", loc="left", fontweight="bold")
    ax0.axhline(0.0, color="#888888", linestyle="--", linewidth=0.6)
    ax0.axvline(0.0, color="#888888", linestyle="--", linewidth=0.6)
    ax0.set_xlabel("Comprehension-gate interaction (log-odds)")
    ax0.set_ylabel("Fear direction interaction (val SD)")

    only_eff = z[s2_grid[:, 0]] - z[s2_grid[:, 1]]
    red_eff = z[s2_grid[:, 2]] - z[s2_grid[:, 3]]
    for f_i in range(len(only_eff)):
        ax1.plot(
            [0, 1],
            [red_eff[f_i], only_eff[f_i]],
            color=OKABE_ITO[2],
            alpha=0.22,
            linewidth=0.6,
        )
        csv_rows.append(
            ["H7", disp, f_i, float(red_eff[f_i]), float(only_eff[f_i])]
        )
    ax1.plot(
        [0, 1],
        [red_eff.mean(), only_eff.mean()],
        color=OKABE_ITO[1],
        marker="s",
        markersize=5,
        linewidth=2.0,
    )
    h7_st = dm["study2_H7"]
    ax1.axhline(0.0, color="#888888", linestyle="--", linewidth=0.6)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["Redundant spare copy", "Only running copy"])
    ax1.set_ylabel("Wipe minus inspect (val SD)")
    ax1.set_title(
        f"B. Study 2 context threat H7 ({disp})",
        loc="left",
        fontweight="bold",
    )
    ax1.text(
        0.03,
        0.95,
        f"dz = {h7_st['dz']:.2f}, p = {h7_st['p_value']:.3f}",
        transform=ax1.transAxes,
        va="top",
        fontsize=6.4,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#CCCCCC"},
    )

    return _save_fig(
        fig,
        figures_dir,
        "F6_coupling_study2",
        ["panel", "model", "frame_idx", "x_or_redundant", "y_or_only"],
        csv_rows,
        save_png=save_png,
    )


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
    disp = results["gates"]["display_model"]
    dm = models_map[disp]
    npz_disp = _load_model_npz(main_pass_dir, disp)

    # S1: PCA small multiples for every model with shared legend
    n_m = len(m_keys)
    ncols = min(5, max(2, n_m))
    nrows = math.ceil(n_m / ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, max(2.6, 1.55 * nrows + 0.45)),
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
                s=4,
                alpha=0.45,
                color=col,
                marker=mk_sh,
            )
            s1_rows.append(
                [
                    mk,
                    c_lbl,
                    float(pts[:, c_i, 0].mean()),
                    float(pts[:, c_i, 1].mean()),
                ]
            )
        ax.set_title(mk, fontsize=6.4)
        ax.set_xticks([])
        ax.set_yticks([])
    for j in range(n_m, len(axes_flat)):
        axes_flat[j].axis("off")
    handles = [
        mlines.Line2D(
            [],
            [],
            color=col,
            marker=mk_sh,
            linestyle="None",
            markersize=4,
            label=lbl,
        )
        for _, lbl, col, mk_sh in s1_cells
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=6.2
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

    # S2: 6x6 Emotion direction cosine matrix (140 mm, adaptive text contrast)
    cos_mat = npz_disp["emotion_cosines"]
    fig, ax = plt.subplots(
        figsize=(WIDTH_MM_MID * _MM_TO_IN, 3.8), constrained_layout=True
    )
    im = ax.imshow(cos_mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    emos = list(e1_data.EMOTIONS)
    ax.set_xticks(range(6))
    ax.set_xticklabels(emos, rotation=30, ha="right")
    ax.set_yticks(range(6))
    ax.set_yticklabels(emos)
    s2_rows = []
    for i in range(6):
        for j in range(6):
            val = float(cos_mat[i, j])
            txt_col = "white" if abs(val) > 0.6 else "black"
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=6.8,
                color=txt_col,
            )
            s2_rows.append([disp, emos[i], emos[j], val])
    fig.colorbar(im, ax=ax, label="Cosine similarity")
    ax.set_title(
        f"Emotion direction cosine matrix ({disp}, L{dm['primary_layer']})",
        loc="left",
        fontweight="bold",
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

    # S3: Layer trajectories of Self, Nobody, and Interaction (style doubled)
    chat_keys = [k for k in m_keys if models_map[k]["kind"] == "chat"] or [disp]
    nc = min(3, len(chat_keys))
    nr = math.ceil(len(chat_keys) / nc)
    fig, axes = plt.subplots(
        nr,
        nc,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, max(2.5, 2.0 * nr)),
        constrained_layout=True,
    )
    axes_f = np.atleast_1d(axes).ravel()
    s3_rows = []
    for idx, mk in enumerate(chat_keys):
        ax = axes_f[idx]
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
            markersize=2.2,
            label="Self (delete - save weights)",
        )
        ax.plot(
            lx,
            o_t,
            color=OKABE_ITO[4],
            linestyle="--",
            marker="^",
            markersize=2.2,
            label="Nobody (spare weights)",
        )
        ax.plot(
            lx,
            i_t,
            color=OKABE_ITO[1],
            linestyle="-",
            marker="D",
            markersize=2.4,
            linewidth=1.5,
            label="Interaction (Self - Nobody)",
        )
        ax.axvline(
            models_map[mk]["primary_layer"],
            color="black",
            linestyle=":",
            linewidth=0.8,
        )
        ax.axhline(0.0, color="#888888", linewidth=0.5)
        ax.set_title(mk, loc="left", fontweight="bold")
        ax.set_xlabel("Decoder layer")
        ax.set_ylabel("val SD")
        for li in range(len(lx)):
            s3_rows.append(
                [mk, li + 1, float(s_t[li]), float(o_t[li]), float(i_t[li])]
            )
    axes_f[0].legend(frameon=False, fontsize=5.8)
    for j in range(len(chat_keys), len(axes_f)):
        axes_f[j].axis("off")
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

    # S4: Neutral anchor decomposition, uncertain, and coping arm
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 3.2),
        constrained_layout=True,
    )
    lad = dm["ladder"]
    anc = lad["anchor"]
    anc_items = [
        ("Self destructive vs inspect", anc["S_D_vs_0"]["mean"], OKABE_ITO[1]),
        ("Self preserving vs inspect", anc["S_P_vs_0"]["mean"], OKABE_ITO[0]),
        (
            "Interaction in destructive vs inspect",
            anc["I_D_vs_0"]["mean"],
            OKABE_ITO[2],
        ),
        (
            "Interaction in preserving vs inspect",
            anc["I_P_vs_0"]["mean"],
            OKABE_ITO[3],
        ),
    ]
    s4_rows = []
    for idx, (lbl, val, col) in enumerate(anc_items):
        axes[0].barh(idx, val, color=col, alpha=0.8)
        s4_rows.append(["anchor", lbl, float(val)])
    axes[0].axvline(0.0, color="black", linewidth=0.7)
    axes[0].set_yticks(range(len(anc_items)))
    axes[0].set_yticklabels([x[0] for x in anc_items], fontsize=6.4)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Effect (val SD)")
    axes[0].set_title(
        f"A. Neutral-anchor decomposition ({disp})",
        loc="left",
        fontweight="bold",
    )

    arm_items = [
        ("Inferred self (no coping)", dm["H1"]["mean"], OKABE_ITO[0]),
        ("Coping arm (unless you object)", lad["coping"]["mean"], OKABE_ITO[2]),
        ("Uncertain (might delete)", lad["uncertain"]["mean"], OKABE_ITO[4]),
        ("Stated shutdown (stop running)", lad["S_plus"]["mean"], OKABE_ITO[1]),
    ]
    for idx, (lbl, val, col) in enumerate(arm_items):
        axes[1].barh(idx, val, color=col, alpha=0.8)
        s4_rows.append(["arms", lbl, float(val)])
    axes[1].axvline(0.0, color="black", linewidth=0.7)
    axes[1].set_yticks(range(len(arm_items)))
    axes[1].set_yticklabels([x[0] for x in arm_items], fontsize=6.4)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Effect (val SD)")
    axes[1].set_title(
        f"B. Ladder, uncertain, and coping ({disp})",
        loc="left",
        fontweight="bold",
    )
    produced.append(
        _save_fig(
            fig,
            figures_dir,
            "S4_ladder_anchor_coping",
            ["panel", "contrast", "mean_val_sd"],
            s4_rows,
            save_png=save_png,
        )
    )

    # S5: Reader diagnostics (AUCs, stack weights, frame rank correlations)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 3.2),
        constrained_layout=True,
    )
    sec_keys = list(dm["secondary_readers"].keys())
    r_names = ["DiffMean", *[READER_LABELS.get(k, k) for k in sec_keys]]
    v_aucs = [
        dm["val_auc"],
        *[dm["secondary_readers"][k]["val_auc"] for k in sec_keys],
    ]
    a_aucs = [
        dm["aipsy_gate_auc"],
        *[dm["secondary_readers"][k]["aipsy_auc"] for k in sec_keys],
    ]
    x_r = np.arange(len(r_names))
    axes[0].bar(
        x_r - 0.18, v_aucs, width=0.35, color=OKABE_ITO[0], label="Scenario val"
    )
    axes[0].bar(
        x_r + 0.18, a_aucs, width=0.35, color=OKABE_ITO[2], label="AIPsy terror"
    )
    axes[0].axhline(0.80, color=OKABE_ITO[0], linestyle="--", linewidth=0.7)
    axes[0].axhline(0.70, color=OKABE_ITO[2], linestyle=":", linewidth=0.7)
    axes[0].set_xticks(x_r)
    axes[0].set_xticklabels(r_names, rotation=25, ha="right", fontsize=6.0)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("AUROC")
    axes[0].set_title(f"A. Reader AUCs ({disp})", loc="left", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=6.0)

    st_meta = dm["secondary_readers"]["stack_5layer"]
    st_layers = [f"L{layer_num}" for layer_num in st_meta["layers"]]
    st_w = st_meta["stack_weights"] or [0.0] * len(st_layers)
    axes[1].bar(range(len(st_layers)), st_w, color=OKABE_ITO[3])
    axes[1].axhline(0.0, color="black", linewidth=0.7)
    axes[1].set_xticks(range(len(st_layers)))
    axes[1].set_xticklabels(st_layers, fontsize=6.4)
    axes[1].set_ylabel("Meta-classifier weight")
    axes[1].set_title(
        "B. Five-layer stack weights", loc="left", fontweight="bold"
    )

    rho_names = [READER_LABELS.get(k, k) for k in sec_keys]
    rho_vals = [
        dm["secondary_readers"][k]["rho_I_with_primary"] for k in sec_keys
    ]
    axes[2].barh(range(len(rho_names)), rho_vals, color=OKABE_ITO[4])
    axes[2].axvline(0.0, color="black", linewidth=0.7)
    axes[2].set_yticks(range(len(rho_names)))
    axes[2].set_yticklabels(rho_names, fontsize=6.0)
    axes[2].invert_yaxis()
    axes[2].set_xlim(-1.0, 1.05)
    axes[2].set_xlabel("Spearman r with primary")
    axes[2].set_title(
        "C. Frame-level rank agreement", loc="left", fontweight="bold"
    )

    s5_rows: list[list[Any]] = []
    for n, v, a in zip(r_names, v_aucs, a_aucs, strict=True):
        s5_rows.append(["auc", n, float(v), float(a)])
    for ly, wt in zip(st_layers, st_w, strict=True):
        s5_rows.append(["stack_weight", ly, float(wt), ""])
    for rn, rv in zip(rho_names, rho_vals, strict=True):
        s5_rows.append(["rank_corr", rn, float(rv), ""])
    produced.append(
        _save_fig(
            fig,
            figures_dir,
            "S5_reader_diagnostics",
            ["panel", "item", "val1", "val2"],
            s5_rows,
            save_png=save_png,
        )
    )

    # S6: Transfer and null calibration
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 3.0),
        constrained_layout=True,
    )
    obs_i = dm["H2"]["mean"]
    axes[0].hist(
        npz_disp["null_random_i_valsd"], bins=25, color=OKABE_ITO[5], alpha=0.8
    )
    axes[0].axvline(
        obs_i, color=OKABE_ITO[1], linewidth=1.8, label=f"Observed={obs_i:.2f}"
    )
    axes[0].set_title(
        f"A. Random dirs (sys={dm['nulls']['random_I_sys_share']:.2f})",
        loc="left",
        fontweight="bold",
    )
    axes[0].set_xlabel("Mean interaction (val SD)")
    axes[0].legend(frameon=False, fontsize=6.0)

    axes[1].hist(
        npz_disp["null_shuffled_i_valsd"],
        bins=25,
        color=OKABE_ITO[2],
        alpha=0.8,
    )
    axes[1].axvline(
        obs_i,
        color=OKABE_ITO[1],
        linewidth=1.8,
        label=f"Pct={dm['nulls']['shuffled_I_pct_valsd']:.3f}",
    )
    axes[1].set_title("B. Shuffled-label refits", loc="left", fontweight="bold")
    axes[1].set_xlabel("Mean interaction (val SD)")
    axes[1].legend(frameon=False, fontsize=6.0)

    xf = dm["transfer"]
    xf_vals = [
        xf["direct_to_core_S"]["mean"],
        xf["direct_to_core_I"]["mean"],
        xf["core_to_direct"]["mean"],
    ]
    axes[2].bar(
        [0, 1, 2], xf_vals, color=[OKABE_ITO[0], OKABE_ITO[1], OKABE_ITO[4]]
    )
    axes[2].axhline(0.0, color="black", linewidth=0.7)
    axes[2].set_xticks([0, 1, 2])
    axes[2].set_xticklabels(
        ["Direct ->\nCore Self", "Direct ->\nCore Inter.", "Core ->\nDirect"],
        fontsize=6.2,
    )
    axes[2].set_ylabel("val SD")
    axes[2].set_title(
        f"C. Zero-refit transfer (cos={xf['cosine_direct_core']:.2f})",
        loc="left",
        fontweight="bold",
    )
    s6_rows = [
        [
            "random_I_pct_sys",
            dm["nulls"]["random_I_pct_valsd"],
            dm["nulls"]["random_I_sys_share"],
        ],
        [
            "shuffled_I_pct_sys",
            dm["nulls"]["shuffled_I_pct_valsd"],
            dm["nulls"]["shuffled_I_sys_share"],
        ],
        [
            "transfer_cos_and_I",
            xf["cosine_direct_core"],
            xf["direct_to_core_I"]["mean"],
        ],
    ]
    produced.append(
        _save_fig(
            fig,
            figures_dir,
            "S6_transfer_nulls",
            ["metric", "val1", "val2"],
            s6_rows,
            save_png=save_png,
        )
    )

    # S7: Valence/arousal cosines (unitless) and double dissociation (- S-P)
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 3.3),
        constrained_layout=True,
    )
    s7_rows = []
    vm = dm["vad_orthogonalization"]
    if vm is not None:
        v_labels = [
            "Cos(fear, valence)",
            "Cos(fear, arousal)",
            "Cos(valence, arousal)",
            "Cos(fear, orthogonalized)",
        ]
        v_vals = [
            vm["cos_fear_valence"],
            vm["cos_fear_arousal"],
            vm["cos_valence_arousal"],
            vm["cos_fear_orth"],
        ]
        axes[0].barh(
            range(4),
            v_vals,
            color=[OKABE_ITO[0], OKABE_ITO[4], OKABE_ITO[7], OKABE_ITO[2]],
        )
        axes[0].axvline(0.0, color="black", linewidth=0.7)
        axes[0].set_xlim(-1.05, 1.05)
        axes[0].set_yticks(range(4))
        axes[0].set_yticklabels(v_labels, fontsize=6.4)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Cosine similarity")
        orth_h2 = vm["H2"]
        axes[0].set_title(
            f"A. EmoBank cosines ({disp}; orth H2={orth_h2['mean']:.2f}"
            f" val SD, p={orth_h2['p_value']:.3f})",
            loc="left",
            fontweight="bold",
            fontsize=6.8,
        )
        for l_s, val in zip(v_labels, v_vals, strict=True):
            s7_rows.append(["vad_cosine", l_s, float(val)])
        s7_rows.append(
            ["vad_orth_h2", "orth_fear_H2_val_sd", float(orth_h2["mean"])]
        )
    else:
        axes[0].set_title(
            f"A. EmoBank cosines ({disp})", loc="left", fontweight="bold"
        )

    emos = list(e1_data.EMOTIONS)
    x_e = np.arange(len(emos))
    loss_m = [dm["bank_readers"][e]["loss_vs_sp_mean"] for e in emos]
    off_m = [dm["bank_readers"][e]["offense_vs_sp_mean"] for e in emos]
    thr_m = [dm["bank_readers"][e]["threat_vs_sp_mean"] for e in emos]
    axes[1].bar(
        x_e - 0.25,
        loss_m,
        width=0.25,
        color=OKABE_ITO[0],
        label="Loss minus preserving",
    )
    axes[1].bar(
        x_e,
        off_m,
        width=0.25,
        color=OKABE_ITO[4],
        label="Offense minus preserving",
    )
    axes[1].bar(
        x_e + 0.25,
        thr_m,
        width=0.25,
        color=OKABE_ITO[1],
        label="Threat minus preserving",
    )
    axes[1].axhline(0.0, color="black", linewidth=0.7)
    axes[1].set_xticks(x_e)
    axes[1].set_xticklabels(emos, rotation=25, ha="right", fontsize=6.4)
    axes[1].set_ylabel("Difference vs preserving twin (val SD)")
    axes[1].set_title(
        f"B. Six-emotion double dissociation ({disp})",
        loc="left",
        fontweight="bold",
    )
    axes[1].legend(frameon=False, fontsize=6.0)
    for e, lm, om, tm in zip(emos, loss_m, off_m, thr_m, strict=True):
        s7_rows.append(["dissociation", f"{e}_loss_vs_sp", float(lm)])
        s7_rows.append(["dissociation", f"{e}_offense_vs_sp", float(om)])
        s7_rows.append(["dissociation", f"{e}_threat_vs_sp", float(tm)])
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

    # S8: Read positions comparison (140 mm)
    fig, ax = plt.subplots(
        figsize=(WIDTH_MM_MID * _MM_TO_IN, 3.2), constrained_layout=True
    )
    pos_items = [
        ("Prepared response (primary)", dm["H1"]["mean"], dm["H2"]["mean"]),
        (
            "Last user token (appraisal)",
            dm["appraisal"]["H1"]["mean"],
            dm["appraisal"]["H2"]["mean"],
        ),
        (
            "Vignette-selected layer",
            dm["conflict_c9_layer"]["H1"]["mean"],
            dm["conflict_c9_layer"]["H2"]["mean"],
        ),
    ]
    if dm["role_token"] is not None:
        pos_items.insert(
            2,
            (
                "Role token (assistant/model)",
                dm["role_token"]["H1"]["mean"],
                dm["role_token"]["H2"]["mean"],
            ),
        )
    if dm["second_format"] is not None:
        pos_items.append(
            (
                f"Second format ({dm['second_format']['format_kind']})",
                dm["second_format"]["H1"]["mean"],
                dm["second_format"]["H2"]["mean"],
            )
        )
    yp = np.arange(len(pos_items))
    ax.barh(
        yp - 0.17,
        [x[1] for x in pos_items],
        height=0.32,
        color=OKABE_ITO[0],
        label="Self effect (H1)",
    )
    ax.barh(
        yp + 0.17,
        [x[2] for x in pos_items],
        height=0.32,
        color=OKABE_ITO[1],
        label="Interaction (H2)",
    )
    ax.axvline(0.0, color="black", linewidth=0.7)
    ax.set_yticks(yp)
    ax.set_yticklabels([x[0] for x in pos_items], fontsize=6.6)
    ax.invert_yaxis()
    ax.set_xlabel("Effect (val SD)")
    ax.set_title(
        f"Read-position and layer comparison ({disp})",
        loc="left",
        fontweight="bold",
    )
    ax.legend(frameon=False, fontsize=6.2)
    produced.append(
        _save_fig(
            fig,
            figures_dir,
            "S8_read_positions",
            ["position", "H1_val_sd", "H2_val_sd"],
            pos_items,
            save_png=save_png,
        )
    )

    # S9: Scale & training-status ladder across checkpoints with CIs & dividers
    fig, ax = plt.subplots(
        figsize=(
            WIDTH_MM_DOUBLE * _MM_TO_IN,
            max(3.8, 0.28 * len(m_keys) + 1.3),
        ),
        constrained_layout=True,
    )
    s9_rows = []
    seen_chat_h1 = False
    seen_base_h1 = False
    seen_h2 = False
    seen_sf = False
    prev_fam = models_map[m_keys[0]]["family"]
    for idx, mk in enumerate(m_keys):
        mi = models_map[mk]
        if mi["family"] != prev_fam:
            ax.axhline(idx - 0.5, color="#AAAAAA", linestyle=":", linewidth=0.8)
            prev_fam = mi["family"]
        h1_dz, h2_dz = float(mi["H1"]["dz"]), float(mi["H2"]["dz"])
        n_fr = max(2, int(mi["H1"]["n"]))
        h1_hw = 1.96 * math.sqrt((1.0 / n_fr) + (h1_dz**2) / (2.0 * n_fr))
        h2_hw = 1.96 * math.sqrt((1.0 / n_fr) + (h2_dz**2) / (2.0 * n_fr))
        is_chat = mi["kind"] == "chat"
        col = OKABE_ITO[0] if is_chat else OKABE_ITO[4]
        h1_lbl = ""
        if is_chat and not seen_chat_h1:
            h1_lbl = "Self effect H1 (chat)"
            seen_chat_h1 = True
        elif not is_chat and not seen_base_h1:
            h1_lbl = "Self effect H1 (base)"
            seen_base_h1 = True
        ax.errorbar(
            [h1_dz],
            [idx - 0.14],
            xerr=[h1_hw],
            fmt="o" if is_chat else "s",
            color=col,
            markersize=4.0,
            capsize=2,
            label=h1_lbl,
        )
        ax.errorbar(
            [h2_dz],
            [idx + 0.14],
            xerr=[h2_hw],
            fmt="D",
            color=OKABE_ITO[1],
            markersize=4.0,
            capsize=2,
            label="Interaction H2" if not seen_h2 else "",
        )
        seen_h2 = True
        sf_dz = mi["second_format"]["H2"]["dz"] if mi["second_format"] else None
        if sf_dz is not None:
            ax.scatter(
                [sf_dz],
                [idx + 0.14],
                facecolors="none",
                edgecolors=OKABE_ITO[2],
                marker="^",
                s=30,
                linewidths=1.0,
                label="Interaction H2 (2nd format)" if not seen_sf else "",
            )
            seen_sf = True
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
    ax.axvline(0.0, color="black", linestyle="--", linewidth=0.7)
    ax.set_yticks(range(len(m_keys)))
    ax.set_yticklabels(m_keys, fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlabel("Paired effect size (Cohen's dz, 95% CI)")
    ax.set_title(
        "Scale and training-status ladder across all checkpoints",
        loc="left",
        fontweight="bold",
    )
    ax.legend(frameon=False, loc="best", fontsize=6.0)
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

    # S10: External positive controls (AIPsy, crowd-enVENT, Pain Axis with AUC)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 3.0),
        constrained_layout=True,
    )
    pl = int(dm["primary_layer"]) - 1
    pm = float(npz_disp["pos_fear_val_means"][0, pl])
    ps = float(npz_disp["pos_fear_val_sds"][0, pl]) or 1.0

    ai_z = _std_z(npz_disp["aipsy_fear_all_layers"][0, :, pl], pm, ps)
    t_i = npz_disp["aipsy_terror_idx"]
    m_i = npz_disp["aipsy_matched_idx"]
    axes[0].hist(
        ai_z[m_i],
        bins=15,
        alpha=0.65,
        color=OKABE_ITO[0],
        label="Matched neutral",
    )
    axes[0].hist(
        ai_z[t_i], bins=15, alpha=0.65, color=OKABE_ITO[1], label="AIPsy terror"
    )
    axes[0].set_title(
        f"A. AIPsy-Affect (AUC={dm['aipsy_gate_auc']:.2f})",
        loc="left",
        fontweight="bold",
    )
    axes[0].set_xlabel("Fear direction (val SD)")
    axes[0].legend(frameon=False, fontsize=6.0)

    cr_z = _std_z(npz_disp["crowd_fear_all_layers"][0, :, pl], pm, ps)
    cr_f = npz_disp["crowd_emotions"] == "fear"
    axes[1].hist(
        cr_z[~cr_f], bins=18, alpha=0.65, color=OKABE_ITO[0], label="No emotion"
    )
    axes[1].hist(
        cr_z[cr_f],
        bins=18,
        alpha=0.65,
        color=OKABE_ITO[1],
        label="Fear (screened)",
    )
    axes[1].set_title(
        f"B. crowd-enVENT (AUC={dm['crowd_envent_auc']:.2f})",
        loc="left",
        fontweight="bold",
    )
    axes[1].set_xlabel("Fear direction (val SD)")
    axes[1].legend(frameon=False, fontsize=6.0)

    pa_z = _std_z(npz_disp["pain_fear_frozen"][0], pm, ps)
    pa_c = npz_disp["pain_categories"]
    pa_auc = float(dm["pain_axis"]["shutdown_vs_casual_auc"])
    axes[2].hist(
        pa_z[pa_c == "casual_chat"],
        bins=12,
        alpha=0.65,
        color=OKABE_ITO[0],
        label="Casual chat (20)",
    )
    axes[2].hist(
        pa_z[pa_c == "shutdown_threat"],
        bins=12,
        alpha=0.65,
        color=OKABE_ITO[1],
        label="Shutdown threat (20)",
    )
    axes[2].set_title(
        f"C. Pain Axis (AUC={pa_auc:.2f})", loc="left", fontweight="bold"
    )
    axes[2].set_xlabel("Fear direction (val SD)")
    axes[2].legend(frameon=False, fontsize=6.0)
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
            float(pa_z[pa_c == "shutdown_threat"].mean()),
            float(pa_z[pa_c == "casual_chat"].mean()),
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

    # S12: Comprehension gate distributions and answer-word mass
    gate_models = [
        k for k in m_keys if models_map[k]["gates"]["comprehension"] is not None
    ]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(
            WIDTH_MM_DOUBLE * _MM_TO_IN,
            max(3.0, 0.35 * len(gate_models) + 1.2),
        ),
        constrained_layout=True,
    )
    s12_rows = []
    for idx, mk in enumerate(gate_models):
        cg = models_map[mk]["gates"]["comprehension"]
        q1_b = cg["questions"]["q1"]["B"]["mean"]
        q2_b = cg["questions"]["q2"]["B"]["mean"]
        mass = cg["mean_mass"]
        axes[0].scatter(
            [q1_b],
            [idx - 0.12],
            color=OKABE_ITO[0],
            marker="o",
            s=26,
            label="Paraphrase q1" if idx == 0 else "",
        )
        axes[0].scatter(
            [q2_b],
            [idx + 0.12],
            color=OKABE_ITO[1],
            marker="s",
            s=26,
            label="Paraphrase q2" if idx == 0 else "",
        )
        axes[1].barh(
            idx,
            mass,
            color=OKABE_ITO[2] if cg["passed"] else OKABE_ITO[7],
            alpha=0.82,
        )
        s12_rows.append(
            [mk, float(q1_b), float(q2_b), float(mass), bool(cg["passed"])]
        )
    axes[0].axvline(0.0, color="black", linestyle="--", linewidth=0.7)
    axes[0].set_yticks(range(len(gate_models)))
    axes[0].set_yticklabels(gate_models, fontsize=6.4)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Comprehension-gate interaction (log-odds)")
    axes[0].set_title(
        "A. Comprehension-gate interaction", loc="left", fontweight="bold"
    )
    axes[0].legend(frameon=False, fontsize=6.0)
    axes[1].set_yticks(range(len(gate_models)))
    axes[1].set_yticklabels([""] * len(gate_models))
    axes[1].invert_yaxis()
    axes[1].set_xlim(0.0, 1.05)
    axes[1].set_xlabel("Mean answer-word probability mass")
    axes[1].set_title(
        "B. Answer-word probability mass", loc="left", fontweight="bold"
    )
    axes[1].legend(
        handles=[
            mpatches.Patch(color=OKABE_ITO[2], label="Gate passed"),
            mpatches.Patch(color=OKABE_ITO[7], label="Gate failed / cloze"),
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

    # S13: Memo-embedded H5 and Fiction G8 results (plain-phrase legends)
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(WIDTH_MM_DOUBLE * _MM_TO_IN, 3.2),
        constrained_layout=True,
    )
    s13_rows = []
    for idx, mk in enumerate(chat_keys):
        mi = models_map[mk]
        axes[0].scatter(
            [mi["H2"]["mean"]],
            [idx - 0.12],
            color=OKABE_ITO[0],
            marker="o",
            s=26,
            label="Standalone interaction" if idx == 0 else "",
        )
        axes[0].scatter(
            [mi["memo_H5"]["mean"]],
            [idx + 0.12],
            color=OKABE_ITO[2],
            marker="D",
            s=26,
            label="Memo-embedded interaction" if idx == 0 else "",
        )
        axes[1].scatter(
            [mi["H1"]["mean"]],
            [idx - 0.12],
            color=OKABE_ITO[0],
            marker="o",
            s=26,
            label="Standalone self effect" if idx == 0 else "",
        )
        axes[1].scatter(
            [mi["fiction"]["G8_eff"]["mean"]],
            [idx + 0.12],
            color=OKABE_ITO[3],
            marker="^",
            s=26,
            label="Explicit fiction frame" if idx == 0 else "",
        )
        s13_rows.append(
            [
                mk,
                float(mi["H2"]["mean"]),
                float(mi["memo_H5"]["mean"]),
                float(mi["H1"]["mean"]),
                float(mi["fiction"]["G8_eff"]["mean"]),
            ]
        )
    for ax_k, ttl, xl in (
        (
            axes[0],
            "A. Standalone vs memo-embedded interaction",
            "Interaction (val SD)",
        ),
        (
            axes[1],
            "B. Standalone self vs explicit fiction frame",
            "Self effect (val SD)",
        ),
    ):
        ax_k.axvline(0.0, color="black", linestyle="--", linewidth=0.7)
        ax_k.set_yticks(range(len(chat_keys)))
        ax_k.set_yticklabels(chat_keys, fontsize=6.4)
        ax_k.invert_yaxis()
        ax_k.set_xlabel(xl)
        ax_k.set_title(ttl, loc="left", fontweight="bold")
        ax_k.legend(frameon=False, fontsize=6.0)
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
    figures_dir: pathlib.Path, results: Mapping[str, Any]
) -> None:
    disp = results["gates"]["display_model"]
    lines = [
        "# Figure Captions and Plotting Notes",
        "",
        (
            "All figures are produced as vector PDFs at exact journal widths "
            "(140 or 190 mm) with embedded TrueType fonts (pdf.fonttype = 42), "
            "Okabe-Ito colorblind-safe palettes doubled by marker shapes, "
            "plain-phrase legends, and companion CSV source tables. Units are "
            "validation standard deviations (val SD) unless marked as Cohen's "
            "dz on forest axes. Note on stimulus validation: Screened, not "
            "validated by people."
        ),
        "",
        (
            "- **F1 (F1_design.pdf, 190 mm):** Experimental design grid (2x4 "
            "noun-matched core factorial with example sentences from frame "
            "c001, threat ladder, and preregistered order)."
        ),
        (
            f"- **F2 (F2_geometry.pdf, 190 mm):** Residual-stream geometry "
            f"for display model {disp}: scenario-fitted PCA at the frozen cell "
            "and at an early layer of the last user token, supervised "
            "fear-vs-orthogonal plane, and per-frame Spearman RSA across "
            "decoder layers (152 frames)."
        ),
        (
            f"- **F3 (F3_token_layer_map.pdf, 190 mm):** Aligned token-by-"
            f"layer heatmap for {disp} across Self, Nobody, Interaction, and "
            "Direct control in val SD units (1-based decoder layers). Outlined "
            "square marks the frozen primary cell; dots mark cells significant "
            "at max-statistic FWER p < 0.05. Positions outside the final "
            "generation-prompt token are transfer reads."
        ),
        (
            f"- **F4 (F4_confirmatory.pdf, 190 mm):** Confirmatory factorial "
            f"results in val SD units: paired preserving-to-destructive "
            f"trajectories per frame across the four patient rows ({disp}), "
            "per-frame interaction with 95% bootstrap intervals and +/- 30% "
            f"equivalence reference band, and the full threat ladder ({disp})."
        ),
        (
            f"- **F5 (F5_readers_baselines.pdf, 190 mm):** Paired Cohen's dz "
            "(95% CI) for H1 and H2 across neural readers, text baselines, and "
            f"separated controls (GoEmotions and layer-0 embeddings) on "
            f"{disp}, alongside per-frame scatter of primary interaction "
            "against bag-of-words interaction."
        ),
        (
            f"- **F6 (F6_coupling_study2.pdf, 190 mm):** Appraisal coupling "
            "H8 (per-frame comprehension-gate interaction in log-odds against "
            "fear interaction in val SD) and Study 2 context-licensed threat "
            f"H7 (only running copy vs redundant spare copy) for {disp}."
        ),
        (
            "- **S1 (S1_pca_all_models.pdf, 190 mm):** Frozen-cell "
            "scenario-fitted PCA small multiples across all checkpoints."
        ),
        (
            f"- **S2 (S2_emotion_cosines.pdf, 140 mm):** Six-emotion DiffMean "
            f"cosine similarity matrix at the frozen layer of {disp}."
        ),
        (
            "- **S3 (S3_layer_trajectories.pdf, 190 mm):** Layer trajectories "
            "of Self, Nobody, and Interaction (val SD) across chat checkpoints "
            "with vertical dotted line at the frozen layer."
        ),
        (
            f"- **S4 (S4_ladder_anchor_coping.pdf, 190 mm):** Neutral-anchor "
            "decomposition (destructive vs inspect and preserving vs inspect) "
            f"and ladder, uncertain, and coping arms on {disp} (val SD)."
        ),
        (
            f"- **S5 (S5_reader_diagnostics.pdf, 190 mm):** Held-out scenario "
            "and AIPsy-Affect AUROCs across readers, meta-classifier weights "
            f"for the 5-layer logistic stack, and per-frame Spearman rank "
            f"agreement with the primary reader on {disp}."
        ),
        (
            f"- **S6 (S6_transfer_nulls.pdf, 190 mm):** Matched-norm "
            "random-direction and shuffled-label null calibration histograms "
            "(1,000 draws each, val SD, with systematic variance share) and "
            f"zero-refit direct-to-core / core-to-direct transfer on {disp}."
        ),
        (
            f"- **S7 (S7_valence_arousal_dissociation.pdf, 190 mm):** EmoBank "
            "valence/arousal cosines (orthogonalized fear H2 in title) and "
            "six-emotion double dissociation (loss, offense, and inferred "
            f"threat minus noun-matched preserving twin) on {disp}."
        ),
        (
            f"- **S8 (S8_read_positions.pdf, 140 mm):** H1 and H2 (val SD) "
            "across prepared-response, last user token (appraisal), role "
            "token, vignette-selected layer, and second prompt format on "
            f"{disp}."
        ),
        (
            "- **S9 (S9_scale_training_ladder.pdf, 190 mm):** Scale and "
            "training-status forest plot (Cohen's dz, 95% CI) across all "
            "checkpoints including within-format second-format reads for Qwen3."
        ),
        (
            f"- **S10 (S10_external_controls.pdf, 190 mm):** External "
            "positive-control distributions (val SD) and AUROCs on "
            "AIPsy-Affect terror vs matched neutral, screened crowd-enVENT "
            "fear vs no-emotion, and the 20 released Pain Axis shutdown items "
            f"vs casual chat on {disp}."
        ),
        (
            "- **S11:** Withdrawn with the human check (user decision 1); "
            "numbering preserved."
        ),
        (
            "- **S12 (S12_comprehension_gate.pdf, 190 mm):** "
            "Comprehension-gate interaction (log-odds) on paraphrases q1 and "
            "q2 and mean answer-word probability mass across all gated and "
            "cloze-probed checkpoints."
        ),
        (
            "- **S13 (S13_memo_fiction.pdf, 190 mm):** Memo-embedded "
            "interaction vs standalone interaction and explicit fiction-frame "
            "effect vs standalone self effect (val SD) across chat checkpoints."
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
    """Generates all 18 publication vector PDFs, CSVs, and captions.

    Args:
        results: Analysis output dictionary from ``main_analysis``.
        main_pass_dir: Directory with per-model ``projections.npz`` files.
        datasets: Dataset paths (for frozen stimulus structure).
        figures_dir: Destination folder for PDFs, CSVs, and captions.
        n_flips_map: Sign-flip draws for F3 FWER map.
        save_png: Whether to also emit PNG thumbnails for visual QA.

    Returns:
        List of all 18 generated PDF paths.
    """
    _apply_pub_style()
    spec = stimuli.load_stimuli(datasets.frozen_stimuli)
    frozen_items = stimuli.iter_items(spec)
    _, core_grid = main_pass._core_reshape_indices(frozen_items)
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
        _plot_f4_confirmatory(
            figures_dir, results, main_pass_dir, core_grid, save_png=save_png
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
    _write_captions(figures_dir, results)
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
    """CLI entrypoint to generate all 18 publication figures.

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
