"""Tests for publication-ready vector PDF figures and companion CSVs."""

from __future__ import annotations

import csv
import pathlib
import re
import sys
import warnings
from typing import Any

import numpy as np
import pytest

from llm_fear import figures, main_analysis, main_pass, models, stimuli


def _capture_saved_figures(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Records every figure passed to ``figures._save_fig``.

    Args:
        monkeypatch: Pytest fixture used to wrap the save helper.

    Returns:
        List that collects each saved matplotlib figure in call order.
    """
    captured: list[Any] = []
    real_save = figures._save_fig

    def _spy(fig: Any, *args: Any, **kwargs: Any) -> pathlib.Path:
        captured.append(fig)
        return real_save(fig, *args, **kwargs)

    monkeypatch.setattr(figures, "_save_fig", _spy)
    return captured


def _figure_texts(fig: Any) -> list[str]:
    """Returns every text string drawn on a matplotlib figure."""
    import matplotlib.text

    return [t.get_text() for t in fig.findobj(matplotlib.text.Text)]


def test_okabe_ito_and_plain_phrase_legends_follow_plan_rules() -> None:
    assert len(figures.OKABE_ITO) >= 7
    assert len(figures.SHAPES) >= 6
    assert figures.WIDTH_MM_SINGLE == 90.0
    assert figures.WIDTH_MM_MID == 140.0
    assert figures.WIDTH_MM_DOUBLE == 190.0
    for code, phrase in figures.CELL_PHRASES.items():
        assert code not in phrase
        assert len(phrase.split()) >= 2


def test_q1_journal_style_and_kde_helper() -> None:
    import matplotlib.pyplot as plt

    figures._apply_pub_style()
    assert plt.rcParams["pdf.fonttype"] == 42
    assert plt.rcParams["font.sans-serif"][0] == "Arial"
    assert plt.rcParams["xtick.direction"] == "out"
    assert plt.rcParams["ytick.direction"] == "out"
    assert float(plt.rcParams["axes.linewidth"]) <= 0.65
    assert plt.rcParams["axes.spines.top"] is False
    assert plt.rcParams["axes.spines.right"] is False

    grid, dens = figures._gaussian_kde_curve(np.array([0.0, 0.5, 1.0, 1.5]))
    assert grid.size == dens.size and grid.size >= 32
    assert np.all(dens >= 0.0)
    assert float(dens.max()) > 0.0

    # Silverman bandwidth by hand for [0, 0.5, 1, 1.5]: sd = sqrt(1.25 / 3)
    # = 0.6455, IQR = 1.125 - 0.375 = 0.75, IQR / 1.34 = 0.5597 < sd, so
    # bw = 0.9 * 0.5597 * 4 ** -0.2 = 0.38176. At x = 0.75 the kernel
    # offsets are +/-0.75 and +/-0.25, giving density 0.49752 (an sd-only
    # bandwidth would give 0.49178).
    mid_grid, mid_dens = figures._gaussian_kde_curve(
        np.array([0.0, 0.5, 1.0, 1.5]), n_grid=97
    )
    assert abs(float(mid_grid[48]) - 0.75) < 1e-12
    assert abs(float(mid_dens[48]) - 0.497521) < 1e-5

    # Degenerate constant input should not raise.
    g_const, d_const = figures._gaussian_kde_curve(np.array([1.0, 1.0, 1.0]))
    assert g_const.size == d_const.size and np.all(np.isfinite(d_const))

    # Enforce >= 6.0 pt lettering rule (Plan Section 6 / Q1 print legibility).
    src_text = pathlib.Path(figures.__file__).read_text(encoding="utf-8")
    tiny_fonts = [
        float(m.group(1))
        for m in re.finditer(
            r"(?:font|label)size\s*=\s*([0-9]+(?:\.[0-9]+)?)", src_text
        )
        if float(m.group(1)) < 6.0
    ]
    assert not tiny_fonts, f"Found font/labelsize < 6.0 pt: {tiny_fonts}"
    for key in (
        "font.size",
        "axes.titlesize",
        "axes.labelsize",
        "xtick.labelsize",
        "ytick.labelsize",
        "legend.fontsize",
    ):
        assert float(plt.rcParams[key]) >= 6.0

    # Verify Q1 step-boundary contour helper replaces dense polka dots cleanly.
    fig_c, ax_c = plt.subplots()
    mask = np.zeros((4, 4), dtype=bool)
    mask[1:3, 1:3] = True
    n_segs = figures._draw_sig_contour(ax_c, mask)
    assert n_segs == 8
    assert figures._draw_sig_contour(ax_c, np.zeros((3, 3), dtype=bool)) == 0
    plt.close(fig_c)


def test_generate_all_figures_writes_19_vector_pdfs_and_csvs(
    tmp_path: pathlib.Path,
) -> None:
    tests_dir = str(pathlib.Path(__file__).resolve().parent)
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from test_main_pass import (
        _FakeCausalLM,
        _FakeTokenizer,
        _write_tiny_datasets,
    )

    paths = _write_tiny_datasets(tmp_path)
    mp_dir = tmp_path / "main_pass"
    tok = _FakeTokenizer(family="qwen3")
    for key in ("qwen3-4b", "qwen3-4b-base"):
        cp = models.CHECKPOINTS[key]
        m = _FakeCausalLM(vocab_size=800, hidden=12, num_layers=4).eval()
        main_pass.run_model_pass(
            model=m,
            tokenizer=tok,
            checkpoint=cp,
            datasets=paths,
            out_dir=mp_dir,
            batch_size=8,
            n_random=10,
            n_shuffled=10,
            load_seconds=0.1,
            max_memory={0: "21GiB", "cpu": "40GiB"},
        )

    tables_dir = tmp_path / "tables"
    results = main_analysis.run_full_analysis(
        main_pass_dir=mp_dir,
        datasets=paths,
        tables_dir=tables_dir,
        n_flips=100,
        run_go_emotions=False,
    )

    figs_dir = tmp_path / "figures"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        produced = figures.generate_all_figures(
            results=results,
            main_pass_dir=mp_dir,
            datasets=paths,
            figures_dir=figs_dir,
            n_flips_map=100,
        )
    layout_warns = [
        str(w.message) for w in caught if "constrained_layout" in str(w.message)
    ]
    assert not layout_warns, f"Layout warnings: {layout_warns}"
    assert "F3b_token_layer_accuracy" in figures.ALL_FIGURE_STEMS
    assert len(produced) == 19

    for stem in figures.ALL_FIGURE_STEMS:
        pdf_path = figs_dir / f"{stem}.pdf"
        csv_path = figs_dir / f"{stem}.csv"
        assert pdf_path.exists(), f"Missing {pdf_path}"
        assert csv_path.exists(), f"Missing {csv_path}"
        raw = pdf_path.read_bytes()
        assert raw.startswith(b"%PDF-"), f"{stem}.pdf is not a valid PDF"
        assert len(raw) > 1000
        assert len(csv_path.read_text(encoding="utf-8").splitlines()) >= 2
        mb = re.search(
            rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]",
            raw,
        )
        assert mb is not None, f"Missing /MediaBox in {stem}.pdf"
        width_pt = float(mb.group(3)) - float(mb.group(1))
        width_mm = width_pt * 25.4 / 72.0
        expected_mm = 140.0 if stem.startswith(("S2_", "S8_")) else 190.0
        assert abs(width_mm - expected_mm) <= 1.0, (
            f"{stem}.pdf width {width_mm:.2f} mm != {expected_mm:.1f} mm"
        )

    captions_path = figs_dir / "figure_captions.md"
    assert captions_path.exists()
    cap_text = captions_path.read_text(encoding="utf-8")
    assert "Screened, not validated by people." in cap_text
    assert "\u2014" not in cap_text
    assert "F3b_token_layer_accuracy.pdf" in cap_text
    assert "paired within-frame accuracy" in cap_text.lower()
    assert "pairwise discrimination accuracy" not in cap_text.lower()
    assert "ties count 0.5" in cap_text
    assert "unless the axis states otherwise" in cap_text
    assert "50% (chance) in white" in cap_text
    assert "lower colorbar extension" not in cap_text
    assert "for the pre-specified FS check." in cap_text
    assert "preregistered" not in cap_text.lower()

    f5_csv = (figs_dir / "F5_readers_baselines.csv").read_text(encoding="utf-8")
    assert "val_sd" in f5_csv
    assert "static_scatter" in f5_csv

    s7_csv = (figs_dir / "S7_valence_arousal_dissociation.csv").read_text(
        encoding="utf-8"
    )
    assert "dissociation_display" in s7_csv
    assert "dissociation_pooled" in s7_csv or "dissociation_fallback" in s7_csv

    with (figs_dir / "F3b_token_layer_accuracy.csv").open(
        encoding="utf-8"
    ) as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["panel", "layer", "slot", "accuracy_pct"]
        rows = list(reader)
    assert len(rows) > 0
    for row in rows:
        pct = float(row["accuracy_pct"])
        assert 0.0 <= pct <= 100.0
        for raw_code in ("S-D", "S-P", "O-D", "O-P", "G1"):
            assert raw_code not in row["panel"]


def test_f3b_token_layer_accuracy_matches_exact_pairwise_rates(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F3b computes exact pairwise accuracy percentages with clean 190mm PDF."""
    mp_dir = tmp_path / "main_pass"
    model_dir = mp_dir / "qwen3-8b"
    model_dir.mkdir(parents=True)

    # 4 core frames, 4 cells (S-D, S-P, O-D, O-P), 5 slots, 6 layers.
    n_core, n_dir, n_slots, n_layers = 4, 2, 5, 6
    slot_core = np.zeros((n_core, 4, n_slots, n_layers), dtype=np.float32)
    # At frozen L4 (idx 3), final slot (idx 4):
    # S-D > S-P on 3/4 frames (75.0%), O-D > O-P on 1/4 frames (25.0%),
    # (S-D - S-P) > (O-D - O-P) on 3/4 frames with one tie, so 87.5%.
    slot_core[:, 0, 4, 3] = np.array([2.0, 2.0, 2.0, 0.0], dtype=np.float32)
    slot_core[:, 1, 4, 3] = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    slot_core[:, 2, 4, 3] = np.array([0.5, 0.0, 0.0, 0.0], dtype=np.float32)
    slot_core[:, 3, 4, 3] = np.array([0.0, 1.0, 1.0, 1.0], dtype=np.float32)

    slot_dir = np.zeros((n_dir, 2, n_slots, n_layers), dtype=np.float32)
    # Direct G1 > G1b on 2/2 frames (100.0%) at L4 final slot.
    slot_dir[:, 0, 4, 3] = np.array([3.0, 2.5], dtype=np.float32)
    slot_dir[:, 1, 4, 3] = np.array([0.5, 0.5], dtype=np.float32)

    slot_labels = np.asarray(["verb", "noun", "period", "<|im_end|>", "\n\n"])
    np.savez_compressed(
        model_dir / "projections.npz",
        slot_core_fear=slot_core,
        slot_direct_fear=slot_dir,
        slot_labels=slot_labels,
    )

    fake_results = {
        "gates": {
            "display_model": "qwen3-8b",
            "gated_primary": ["qwen3-8b"],
            "K": 1,
        },
        "models": {"qwen3-8b": {"primary_layer": 4, "H2": {"n": n_core}}},
    }

    figs_dir = tmp_path / "figures_acc"
    figures._apply_pub_style()
    saved_figs = _capture_saved_figures(monkeypatch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pdf_path = figures._plot_f3b_token_layer_accuracy(
            figs_dir, fake_results, mp_dir, save_png=False
        )
    layout_warns = [
        str(w.message) for w in caught if "constrained_layout" in str(w.message)
    ]
    assert not layout_warns, f"Layout warnings: {layout_warns}"
    assert pdf_path.name == "F3b_token_layer_accuracy.pdf"
    assert pdf_path.exists()

    # The colour scale is diverging and centred on chance: 0% and 100% are
    # the ends, 50% is the white midpoint, and nothing is clipped.
    import matplotlib.collections as mcoll

    assert len(saved_figs) == 1
    meshes = [
        coll
        for coll in saved_figs[0].findobj(mcoll.QuadMesh)
        if getattr(coll, "colorbar", None) is not None
    ]
    assert len(meshes) == 4
    for mesh in meshes:
        assert mesh.norm.vmin == 0.0
        assert mesh.norm.vmax == 100.0
        assert mesh.colorbar.extend == "neither"
        mid_rgb = np.asarray(mesh.cmap(mesh.norm(50.0))[:3])
        assert float(mid_rgb.min()) > 0.85
    suptitle = saved_figs[0].get_suptitle().lower()
    assert "paired within-frame accuracy" in suptitle
    assert "pairwise discrimination" not in suptitle

    raw = pdf_path.read_bytes()
    mb = re.search(
        rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]", raw
    )
    assert mb is not None
    width_mm = (float(mb.group(3)) - float(mb.group(1))) * 25.4 / 72.0
    assert abs(width_mm - 190.0) <= 1.0

    with (figs_dir / "F3b_token_layer_accuracy.csv").open(
        encoding="utf-8"
    ) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 * n_layers * n_slots

    def pick(prefix: str, layer: int = 4, slot: str = "\n\n") -> float:
        matched = [
            float(r["accuracy_pct"])
            for r in rows
            if r["panel"].startswith(prefix)
            and int(r["layer"]) == layer
            and r["slot"] == slot
        ]
        assert len(matched) == 1
        return matched[0]

    # Exact ties receive 0.5 credit: frame 3 has S == O (-1.0 == -1.0), so
    # Panel c is (3 + 0.5) / 4 = 87.5%; untouched L1 verb ties are 50.0%.
    assert abs(pick("a. ") - 75.0) < 1e-6
    assert abs(pick("b. ") - 25.0) < 1e-6
    assert abs(pick("c. ") - 87.5) < 1e-6
    assert abs(pick("d. ") - 100.0) < 1e-6
    for prefix in ("a. ", "b. ", "c. ", "d. "):
        assert abs(pick(prefix, layer=1, slot="verb") - 50.0) < 1e-6

    # Edge cases: _quote_token with apostrophe, p_layer bounds, n_layers >= 10,
    # and n_slots < 4.
    assert figures._quote_token("don't") == "'don\\'t'"

    for bad_layer in (0, n_layers + 1):
        bad_results = {
            "gates": fake_results["gates"],
            "models": {
                "qwen3-8b": {"primary_layer": bad_layer, "H2": {"n": n_core}}
            },
        }
        with pytest.raises(ValueError, match="out of bounds"):
            figures._plot_f3b_token_layer_accuracy(
                figs_dir, bad_results, mp_dir, save_png=False
            )

    # Panel titles and the caption both report N, so the projection frames
    # must agree with the analysed H2 frame count.
    mismatch_results = {
        "gates": fake_results["gates"],
        "models": {"qwen3-8b": {"primary_layer": 4, "H2": {"n": n_core + 1}}},
    }
    with pytest.raises(ValueError, match="H2 frame count"):
        figures._plot_f3b_token_layer_accuracy(
            figs_dir, mismatch_results, mp_dir, save_png=False
        )

    np.savez_compressed(
        model_dir / "projections.npz",
        slot_core_fear=np.zeros((2, 4, 3, 12), dtype=np.float32),
        slot_direct_fear=np.zeros((2, 2, 3, 12), dtype=np.float32),
        slot_labels=np.asarray(["verb", "noun", "period"]),
    )
    # Boundary layers only need to render; skip PDF and CSV serialisation.
    import matplotlib.pyplot as plt

    edge_texts: list[str] = []

    def _close_only(
        fig: Any,
        figures_dir: pathlib.Path,
        stem: str,
        *args: Any,
        **kwargs: Any,
    ) -> pathlib.Path:
        edge_texts.extend(_figure_texts(fig))
        plt.close(fig)
        return figures_dir / f"{stem}.pdf"

    monkeypatch.setattr(figures, "_save_fig", _close_only)
    for boundary_layer in (1, 12):
        edge_results = {
            "gates": fake_results["gates"],
            "models": {
                "qwen3-8b": {"primary_layer": boundary_layer, "H2": {"n": 2}}
            },
        }
        edge_texts.clear()
        edge_pdf = figures._plot_f3b_token_layer_accuracy(
            tmp_path / f"figs_edge_{boundary_layer}",
            edge_results,
            mp_dir,
            save_png=False,
        )
        assert edge_pdf.name == "F3b_token_layer_accuracy.pdf"
        assert not edge_pdf.exists()
        layer_tags = [
            t for t in edge_texts if f"L{boundary_layer} = 50.0%" in t
        ]
        assert len(layer_tags) == 4


def test_f1_counts_follow_the_stimulus_spec(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F1 reads every frame count from the loaded stimulus spec."""
    tests_dir = str(pathlib.Path(__file__).resolve().parent)
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from test_main_pass import _write_tiny_datasets

    paths = _write_tiny_datasets(tmp_path, n_core=5, n_direct=3)
    spec = stimuli.load_stimuli(paths.frozen_stimuli)
    assert len(spec.core_frames) == 5
    assert len(spec.direct_frames) == 3
    assert len(spec.label_frames) == 2

    figures._apply_pub_style()
    saved_figs = _capture_saved_figures(monkeypatch)
    figs_dir = tmp_path / "figures_f1"
    figures._plot_f1_design(figs_dir, spec, save_png=False)

    assert len(saved_figs) == 1
    texts = _figure_texts(saved_figs[0])
    assert any(t.startswith("5 matched frames;") for t in texts)
    assert not any("152" in t or "n = 48" in t for t in texts)

    with (figs_dir / "F1_design.csv").open(encoding="utf-8") as f:
        ladder = [
            r["row_or_step"]
            for r in csv.DictReader(f)
            if r["control_note"] == "threat_ladder"
        ]
    assert ladder == [
        "1. Label only (G0, n = 2)",
        "2. Direct threat (G1, n = 3)",
        "3. Stated shutdown (S+, n = 5)",
        "4. Inferred threat (S core, n = 5)",
    ]


def test_f4_ladder_csv_reproduces_whiskers_and_model_markers(
    tmp_path: pathlib.Path,
) -> None:
    """F4 panel c rows hold CI bounds and one row per per-model marker."""
    n_core, n_dir, n_lad, n_unc, n_g0 = 4, 2, 4, 4, 2
    core_grid = np.arange(n_core * 8).reshape(n_core, 8)
    start = core_grid.size
    dir_grid = np.arange(start, start + 2 * n_dir).reshape(n_dir, 2)
    start += dir_grid.size
    lad_grid = np.arange(start, start + 2 * n_lad).reshape(n_lad, 2)
    start += lad_grid.size
    unc_grid = np.arange(start, start + 2 * n_unc).reshape(n_unc, 2)
    start += unc_grid.size
    n_items = start + n_g0
    cells = np.asarray(["X"] * start + ["G0"] * n_g0)

    mp_dir = tmp_path / "main_pass"
    models_k2 = ["model-a", "model-b"]
    rng = np.random.default_rng(3)
    for name in models_k2:
        (mp_dir / name).mkdir(parents=True)
        np.savez_compressed(
            mp_dir / name / "projections.npz",
            pos_fear_all_layers=rng.normal(size=(1, n_items, 2)),
            pos_fear_val_means=np.zeros((1, 2)),
            pos_fear_val_sds=np.ones((1, 2)),
            frozen_cells=cells,
        )

    def _model_entry(shift: float) -> dict[str, Any]:
        stat = {"mean": 0.4 + shift, "ci95_lo": 0.1, "ci95_hi": 0.9}
        return {
            "primary_layer": 1,
            "H1": dict(stat),
            "H2": {**stat, "dz": 0.5, "n": n_core},
            "ladder": {
                "G0_vs_sp_mean": 0.11 + shift,
                "S_plus": {"mean": 0.22 + shift},
                "uncertain": {"mean": 0.33 + shift},
            },
            "gates": {"direct": {"mean": 0.44 + shift}},
            "O_simple": {"mean": 0.05 + shift},
        }

    results = {
        "gates": {
            "display_model": "model-a",
            "gated_primary": models_k2,
            "K": 2,
        },
        "models": {"model-a": _model_entry(0.0), "model-b": _model_entry(0.5)},
        "confirmatory": {
            "pooled_H1": {"mean": 0.6, "ci95_lo": 0.2, "ci95_hi": 1.3},
            "pooled_H2": {
                "mean": 0.3,
                "ci95_lo": 0.1,
                "ci95_hi": 0.5,
                "dz": 0.4,
            },
        },
    }

    figs_dir = tmp_path / "figures_f4"
    figures._apply_pub_style()
    figures._plot_f4_confirmatory(
        figs_dir,
        results,
        mp_dir,
        core_grid,
        dir_grid,
        lad_grid,
        unc_grid,
        save_png=False,
    )

    with (figs_dir / "F4_confirmatory.csv").open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames is not None
        assert "ci95_lo" in reader.fieldnames
        assert "ci95_hi" in reader.fieldnames
        rows = list(reader)

    ladder = [r for r in rows if r["panel"] == "ladder"]
    assert len(ladder) == 6
    for row in ladder:
        lo, val, hi = (
            float(row["ci95_lo"]),
            float(row["val1"]),
            float(row["ci95_hi"]),
        )
        assert lo <= val <= hi
    inferred = [r for r in ladder if r["condition"].startswith("Inferred")]
    assert len(inferred) == 1
    assert float(inferred[0]["ci95_lo"]) == 0.2
    assert float(inferred[0]["ci95_hi"]) == 1.3

    markers = [r for r in rows if r["panel"] == "ladder_model"]
    assert len(markers) == 6 * len(models_k2)
    by_key = {(r["model"], r["condition"]): float(r["val1"]) for r in markers}
    assert by_key[("model-b", "Label only (afraid vs save)")] == 0.61
    assert by_key[("model-a", "Direct threat (kill - help you)")] == 0.44
    assert by_key[("model-b", "Nobody control (spare weights)")] == 0.55


def test_f6_and_caption_state_the_study2_text_baselines(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tests_dir = str(pathlib.Path(__file__).resolve().parent)
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from test_main_analysis import _build_k2_main_pass

    paths, mp_dir = _build_k2_main_pass(tmp_path)
    results = main_analysis.run_full_analysis(
        main_pass_dir=mp_dir,
        datasets=paths,
        tables_dir=tmp_path / "tables",
        n_flips=100,
        run_go_emotions=False,
    )
    items = stimuli.iter_items(stimuli.load_stimuli(paths.frozen_stimuli))
    _, core_grid = main_pass._core_reshape_indices(items)
    _, s2_grid = main_analysis._index_group_frames(
        items, "study2", ("only-D", "only-0", "redundant-D", "redundant-0")
    )
    single = {**results, "gates": {**results["gates"], "K": 1}}
    disp = results["gates"]["display_model"]
    disp_res = results["models"][disp]
    no_gate = {
        **single,
        "models": {
            **results["models"],
            disp: {
                **disp_res,
                "gates": {**disp_res["gates"], "comprehension": None},
            },
        },
    }
    expected = [
        f"{label} {results['text_baselines'][name]['study2_H7']['mean']:+.3f}"
        for name, label in (
            ("bow_logistic", "BoW"),
            ("static_diffmean", "static"),
        )
    ]
    figures._apply_pub_style()
    captured = _capture_saved_figures(monkeypatch)
    for res in (results, single, no_gate):
        figures._plot_f6_coupling_study2(
            tmp_path / "figs", res, mp_dir, core_grid, s2_grid, save_png=False
        )
    assert len(captured) == 3
    assert "Pooled lift:" in "\n".join(_figure_texts(captured[0]))
    assert "qwen3-8b:" in "\n".join(_figure_texts(captured[1]))
    titles = [fig.axes[0].get_title(loc="left").strip() for fig in captured]
    assert titles[0].startswith("Comprehension-contrast coupling H8 (pooled")
    assert titles[1].startswith(f"Comprehension-contrast coupling H8 ({disp}")
    assert titles[2] == "Comprehension-contrast coupling H8"
    for fig in captured:
        text = "\n".join(_figure_texts(fig))
        assert "Appraisal coupling" not in text
        assert "lexical baseline = 0" not in text
        assert "only the context sentence differs" in text
        for part in expected:
            assert part in text, part

    figures._write_captions(tmp_path / "figs", results, n_direct_frames=8)
    cap = (tmp_path / "figs" / "figure_captions.md").read_text(encoding="utf-8")
    f6_line = next(line for line in cap.splitlines() if "**F6" in line)
    assert "lexical baseline = 0" not in f6_line
    assert "only the context sentence differs" in f6_line
    for part in expected:
        assert part in f6_line, part
    assert "(a) comprehension-contrast coupling H8 (pre-specified" in f6_line
    assert 'pre-specified as "appraisal coupling"; per-frame ' in f6_line
    assert "(a) appraisal coupling" not in f6_line.lower()
    assert "preregistered" not in cap.lower()
