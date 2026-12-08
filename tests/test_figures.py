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


def _read_csv(path: pathlib.Path) -> tuple[list[str], list[dict[str, str]]]:
    """Reads a figure CSV into its header and row dictionaries."""
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


@pytest.fixture(scope="module")
def k2_run(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Builds the K = 2 synthetic analysis and renders every figure once.

    Args:
        tmp_path_factory: Pytest factory for the module scratch directory.

    Returns:
        Dict with the dataset paths, main-pass directory, analysis results,
        figure directory, every saved figure by stem, and the significance
        masks passed to ``_draw_sig_contour`` in call order.
    """
    tests_dir = str(pathlib.Path(__file__).resolve().parent)
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from test_main_analysis import _build_k2_main_pass

    root = tmp_path_factory.mktemp("k2_run")
    paths, mp_dir = _build_k2_main_pass(root)
    results = main_analysis.run_full_analysis(
        main_pass_dir=mp_dir,
        datasets=paths,
        tables_dir=root / "tables",
        n_flips=100,
        run_go_emotions=False,
    )
    saved: dict[str, Any] = {}
    contour_masks: list[np.ndarray] = []
    real_save = figures._save_fig
    real_contour = figures._draw_sig_contour

    def _save_spy(
        fig: Any, figures_dir: pathlib.Path, stem: str, *args: Any, **kw: Any
    ) -> pathlib.Path:
        saved[stem] = fig
        return real_save(fig, figures_dir, stem, *args, **kw)

    def _contour_spy(ax: Any, mask: np.ndarray, **kw: Any) -> int:
        contour_masks.append(np.array(mask, copy=True))
        return real_contour(ax, mask, **kw)

    figs_dir = root / "figures"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(figures, "_save_fig", _save_spy)
        mp.setattr(figures, "_draw_sig_contour", _contour_spy)
        figures._apply_pub_style()
        figures.generate_all_figures(
            results=results,
            main_pass_dir=mp_dir,
            datasets=paths,
            figures_dir=figs_dir,
            n_flips_map=100,
        )
    return {
        "paths": paths,
        "mp_dir": mp_dir,
        "results": results,
        "figs_dir": figs_dir,
        "saved": saved,
        "contour_masks": contour_masks,
    }


def _stem_text(k2_run: dict[str, Any], stem: str) -> str:
    """Joins every text drawn on one saved K = 2 figure."""
    return "\n".join(_figure_texts(k2_run["saved"][stem]))


def test_s12_grey_bars_name_base_models_not_failed_gates(
    k2_run: dict[str, Any],
) -> None:
    """S12 grey bars mean base checkpoints, not failed comprehension gates."""
    base_col, base_lbl = figures._s12_mass_style("base", True)
    pass_col, pass_lbl = figures._s12_mass_style("chat", True)
    fail_col, fail_lbl = figures._s12_mass_style("chat", False)
    assert base_lbl == "Base model (descriptive cloze probe)"
    assert figures._s12_mass_style("base", False) == (base_col, base_lbl)
    assert pass_lbl == "Chat model, comprehension gate passed"
    assert fail_lbl == "Chat model, gate failed"
    assert len({base_col, pass_col, fail_col}) == 3

    text = _stem_text(k2_run, "S12_comprehension_gate")
    assert "Gate failed / cloze" not in text
    assert "Chat model, comprehension gate passed" in text
    # Only categories present in the data reach the legend.
    assert "Base model (descriptive cloze probe)" not in text
    assert "Chat model, gate failed" not in text


def test_identical_prefix_slot_is_masked_in_interaction_panels(
    k2_run: dict[str, Any],
) -> None:
    """F3c and F3b c hatch the verb slot and draw no contour there."""
    figs_dir = k2_run["figs_dir"]
    header, rows = _read_csv(figs_dir / "F3_token_layer_map.csv")
    assert header == [
        "panel",
        "layer",
        "slot_index",
        "slot",
        "mean_val_sd",
        "fwer_p",
        "identical_prefix",
    ]
    slots = [
        str(s)
        for s in figures._load_model_npz(
            k2_run["mp_dir"], k2_run["results"]["gates"]["display_model"]
        )["slot_labels"]
    ]
    verb_idx = slots.index("verb")
    for row in rows:
        assert row["slot"] == slots[int(row["slot_index"])]
        expected = row["panel"].startswith("c. ") and row["slot"] == "verb"
        assert row["identical_prefix"] == str(expected)
    assert any(r["identical_prefix"] == "True" for r in rows)

    f3_masks = k2_run["contour_masks"][:4]
    assert not f3_masks[2][:, verb_idx].any()
    f3_text = _stem_text(k2_run, "F3_token_layer_map")
    assert "Identical prefix" in f3_text

    header_b, rows_b = _read_csv(figs_dir / "F3b_token_layer_accuracy.csv")
    assert header_b == [
        "panel",
        "layer",
        "slot_index",
        "slot",
        "accuracy_pct",
        "identical_prefix",
    ]
    for row in rows_b:
        assert row["slot"] == slots[int(row["slot_index"])]
        expected = row["panel"].startswith("c. ") and row["slot"] == "verb"
        assert row["identical_prefix"] == str(expected)
    assert "Identical prefix" in _stem_text(k2_run, "F3b_token_layer_accuracy")

    hatched = [
        p
        for ax in k2_run["saved"]["F3_token_layer_map"].axes[:4]
        for p in ax.patches
        if p.get_hatch()
    ]
    assert len(hatched) == 1


def test_f3b_verb_label_is_plain_grey_only_where_the_slot_is_hatched(
    k2_run: dict[str, Any],
) -> None:
    """F3b c greys the hatched verb label; panels a, b, d keep it bold red."""
    panels = k2_run["saved"]["F3b_token_layer_accuracy"].axes[:4]
    for idx, ax in enumerate(panels):
        verb_lbl = ax.get_xticklabels()[0]
        if idx == 2:
            assert verb_lbl.get_color() == figures._MUTED_TEXT
            assert verb_lbl.get_fontweight() == "normal"
        else:
            assert verb_lbl.get_color() == "#8C1D18"
            assert verb_lbl.get_fontweight() == "bold"
        read_lbl = ax.get_xticklabels()[-1]
        assert read_lbl.get_color() == figures._INK
        assert read_lbl.get_fontweight() == "bold"


def test_f4_and_s4_state_the_matched_frame_numbers(
    k2_run: dict[str, Any],
) -> None:
    """F4c gives S on the matched frames; S4b names the matched n."""
    res = k2_run["results"]
    num = res["secondary"]["H4_ladder"]["ratio_S_over_Splus"]["num_mean"]
    f4 = _stem_text(k2_run, "F4_confirmatory")
    assert f"(S on matched frames = {num:.2f})" in f4
    n_cope = res["models"]["qwen3-8b"]["ladder"]["coping_drop_S_minus_Sc"]["n"]
    s4 = _stem_text(k2_run, "S4_ladder_anchor_coping")
    assert f"Coping drop\n(matched n = {n_cope}):" in s4


def test_f6_prints_the_full_gemma_model_id(
    k2_run: dict[str, Any],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F6 names gemma-3-4b-it in full, like every other figure."""
    import shutil

    mp_dir = tmp_path / "main_pass"
    shutil.copytree(k2_run["mp_dir"], mp_dir)
    shutil.move(mp_dir / "qwen3-4b", mp_dir / "gemma-3-4b-it")
    res = k2_run["results"]
    models_map = dict(res["models"])
    models_map["gemma-3-4b-it"] = models_map.pop("qwen3-4b")
    gated = ["gemma-3-4b-it", "qwen3-8b"]
    renamed = {
        **res,
        "models": models_map,
        "gates": {**res["gates"], "gated_primary": gated, "gated_all": gated},
    }
    items = stimuli.iter_items(
        stimuli.load_stimuli(k2_run["paths"].frozen_stimuli)
    )
    _, core_grid = main_pass._core_reshape_indices(items)
    _, s2_grid = main_analysis._index_group_frames(
        items, "study2", ("only-D", "only-0", "redundant-D", "redundant-0")
    )
    figures._apply_pub_style()
    captured = _capture_saved_figures(monkeypatch)
    figures._plot_f6_coupling_study2(
        tmp_path / "figs", renamed, mp_dir, core_grid, s2_grid, save_png=False
    )
    text = "\n".join(_figure_texts(captured[0]))
    assert "gemma-3-4b-it " in text
    assert "gemma-4b" not in text


def test_f6_pooled_boxes_show_the_stored_adjusted_p(
    k2_run: dict[str, Any],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F6 a and b print each pooled test's stored Holm-adjusted p."""
    res = k2_run["results"]
    sec = res["secondary"]
    adjusted = {
        **res,
        "secondary": {
            **sec,
            "H8_coupling": {**sec["H8_coupling"], "adj_p": 0.0374},
            "H7_study2": {**sec["H7_study2"], "adj_p": 0.0042},
        },
    }
    items = stimuli.iter_items(
        stimuli.load_stimuli(k2_run["paths"].frozen_stimuli)
    )
    _, core_grid = main_pass._core_reshape_indices(items)
    _, s2_grid = main_analysis._index_group_frames(
        items, "study2", ("only-D", "only-0", "redundant-D", "redundant-0")
    )
    figures._apply_pub_style()
    captured = _capture_saved_figures(monkeypatch)
    figures._plot_f6_coupling_study2(
        tmp_path / "figs",
        adjusted,
        k2_run["mp_dir"],
        core_grid,
        s2_grid,
        save_png=False,
    )
    lines = "\n".join(_figure_texts(captured[0])).splitlines()
    h8 = next(ln for ln in lines if ln.startswith("Pooled: rho = "))
    h7 = next(ln for ln in lines if ln.startswith("Pooled lift: "))
    assert h8.endswith(" (adj p = 0.037)"), h8
    assert h7.endswith(" (adj p = 0.004)"), h7


def test_supplementary_labels_read_without_the_captions(
    k2_run: dict[str, Any],
) -> None:
    """S1, S5, S6, S7, and S10 define their labels and name the model."""
    disp = k2_run["results"]["gates"]["display_model"]
    saved = k2_run["saved"]

    s1 = _stem_text(k2_run, "S1_pca_all_models")
    assert "* gated primary model" in s1

    s5_titles = [
        ax.get_title(loc="left") for ax in saved["S5_reader_diagnostics"].axes
    ]
    assert f"Five-layer stack weights ({disp})" in s5_titles[1]
    assert f"Frame rank agreement ({disp})" in s5_titles[2]

    s6 = _stem_text(k2_run, "S6_transfer_nulls")
    assert "Pct =" not in s6
    assert "Sys share" not in s6
    assert "Null percentile = " in s6
    assert "Systematic variance\nshare = " in s6
    s6_c = saved["S6_transfer_nulls"].axes[2].get_title(loc="left")
    assert f"Zero-refit transfer ({disp}, cos = " in s6_c

    s7_fig = saved["S7_valence_arousal_dissociation"]
    s7_a = s7_fig.axes[0]
    assert s7_a.get_legend() is not None
    s7_a_text = "\n".join(_figure_texts(s7_a))
    assert "orth. fear = fear with valence and arousal projected out" in (
        s7_a_text
    )

    s10_titles = [
        ax.get_title(loc="left") for ax in saved["S10_external_controls"].axes
    ]
    assert all(f"({disp}, AUC = " in t for t in s10_titles)


def test_s8_row_labels_name_the_read_position_plainly(
    k2_run: dict[str, Any],
) -> None:
    """S8 drops the appraisal tag and names the plain second format."""
    s8 = _stem_text(k2_run, "S8_read_positions")
    assert "Last user token (appraisal)" not in s8
    assert "Last user token" in s8
    assert "Second format (base)" not in s8
    assert "Second prompt format (plain)" in s8

    header, rows = _read_csv(k2_run["figs_dir"] / "S8_read_positions.csv")
    assert header[0] == "position"
    assert header[-1] == "figure_label"
    by_pos = {r["position"]: r["figure_label"] for r in rows}
    assert by_pos["Last user token (appraisal)"] == "Last user token"
    assert by_pos["Second format (base)"] == "Second prompt format (plain)"


def test_figure_csvs_name_every_value_column(k2_run: dict[str, Any]) -> None:
    """F4, F5, S5, and S6 CSVs carry meaningful value column names."""
    expected = {
        "F4_confirmatory": [
            "panel",
            "model",
            "condition",
            "preserving_or_effect_mean_val_sd",
            "destructive_mean_val_sd_or_dz",
            "ci95_lo",
            "ci95_hi",
        ],
        "F5_readers_baselines": [
            "panel",
            "block_or_model",
            "method_or_frame",
            "h1_or_pooled_h2_mean_or_static_x",
            "h2_or_pooled_h2_dz_or_neural_y",
        ],
        "S5_reader_diagnostics": [
            "panel",
            "item",
            "scenario_auroc_or_weight_or_rho",
            "aipsy_auroc",
        ],
        "S6_transfer_nulls": [
            "metric",
            "estimate",
            "null_percentile_or_ci95_lo",
            "systematic_share_or_ci95_hi",
        ],
    }
    for stem, header in expected.items():
        got, _ = _read_csv(k2_run["figs_dir"] / f"{stem}.csv")
        assert got == header, stem
        assert not any(re.fullmatch(r"val\d", h) for h in got)


def test_f5_scatter_box_states_its_pooled_scope(k2_run: dict[str, Any]) -> None:
    """F5c labels the pooled OLS scope and drops the cross-scale ratio."""
    f5 = _stem_text(k2_run, "F5_readers_baselines")
    assert "neural / static" not in f5
    k = k2_run["results"]["gates"]["K"]
    assert f"Pooled over {k} models:" in f5


def test_captions_follow_the_changed_figure_labels(
    k2_run: dict[str, Any],
) -> None:
    """Captions describe the masked slot, matched n, and plain S8 labels."""
    cap = (k2_run["figs_dir"] / "figure_captions.md").read_text(
        encoding="utf-8"
    )
    lines = {
        ln.split(" ", 2)[1]: ln for ln in cap.splitlines() if ln[:4] == "- **"
    }
    assert "identical prefix" in lines["**F3"]
    assert "identical prefix" in lines["**F3b"]
    assert "matched frames" in lines["**F4"]
    assert "pooled over the gated primary models" in lines["**F5"]
    assert "(appraisal)" not in lines["**S8"]
    assert "descriptive cloze probe" in lines["**S12"]
    assert "across all chat and cloze-probed checkpoints" in lines["**S12"]
    assert "all gated and cloze-probed" not in lines["**S12"]
    assert "50% (chance) in light grey to 100% in red" in lines["**F3b"]
    assert "(chance) in white" not in lines["**F3b"]
    assert "delete/save slot, with a plain grey label," in lines["**F3b"]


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
    assert "50% (chance) in light grey" in cap_text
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
        assert reader.fieldnames == [
            "panel",
            "layer",
            "slot_index",
            "slot",
            "accuracy_pct",
            "identical_prefix",
        ]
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
            float(row["preserving_or_effect_mean_val_sd"]),
            float(row["ci95_hi"]),
        )
        assert lo <= val <= hi
    inferred = [r for r in ladder if r["condition"].startswith("Inferred")]
    assert len(inferred) == 1
    assert float(inferred[0]["ci95_lo"]) == 0.2
    assert float(inferred[0]["ci95_hi"]) == 1.3

    markers = [r for r in rows if r["panel"] == "ladder_model"]
    assert len(markers) == 6 * len(models_k2)
    by_key = {
        (r["model"], r["condition"]): float(
            r["preserving_or_effect_mean_val_sd"]
        )
        for r in markers
    }
    assert by_key[("model-b", "Label only (afraid vs save)")] == 0.61
    assert by_key[("model-a", "Direct threat (kill - help you)")] == 0.44
    assert by_key[("model-b", "Nobody control (spare weights)")] == 0.55


def test_f6_and_caption_state_the_study2_text_baselines(
    k2_run: dict[str, Any],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths, mp_dir = k2_run["paths"], k2_run["mp_dir"]
    results = k2_run["results"]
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


def _caption_lines(k2_run: dict[str, Any]) -> dict[str, str]:
    """Maps each caption tag, such as ``**F6``, to its caption line."""
    cap = (k2_run["figs_dir"] / "figure_captions.md").read_text(
        encoding="utf-8"
    )
    return {
        ln.split(" ", 2)[1]: ln for ln in cap.splitlines() if ln[:4] == "- **"
    }


def test_f6b_axis_and_caption_name_the_varying_verb_pair(
    k2_run: dict[str, Any],
) -> None:
    """F6b plots destructive minus neutral verb, whose pair varies by frame."""
    f6 = k2_run["saved"]["F6_coupling_study2"]
    assert f6.axes[1].get_ylabel() == "Destructive minus neutral verb (val SD)"
    assert "Wipe minus inspect" not in _stem_text(k2_run, "F6_coupling_study2")
    f6_line = _caption_lines(k2_run)["**F6"]
    assert (
        "(y: destructive minus its neutral-verb twin; the verb pair varies "
        "by frame, for example wipe/inspect)"
    ) in f6_line


def test_f3_caption_gives_each_panel_its_own_frames_and_words(
    k2_run: dict[str, Any],
) -> None:
    """F3 a-c average the core frames, d the direct frames, each own words."""
    res = k2_run["results"]
    disp = res["gates"]["display_model"]
    n_core = int(res["models"][disp]["H2"]["n"])
    f3 = k2_run["saved"]["F3_token_layer_map"]
    legend_text = "\n".join(t.get_text() for t in f3.legends[0].get_texts())
    n_direct = int(re.search(r"d: N = (\d+)\)", legend_text).group(1))
    assert f"a-c: N = {n_core}," in legend_text
    f3_line = _caption_lines(k2_run)["**F3"]
    assert (
        f"averaged across {n_core} core frames, with example frame c001 "
        "words on the aligned user-message slots"
    ) in f3_line
    assert (
        f"(d) Direct control (averaged across {n_direct} direct frames, "
        "with the direct-item words kill/help and you)"
    ) in f3_line
    assert "Direct control (1-based decoder layers, averaged" not in f3_line


def test_s13_caption_defines_the_fiction_equivalence_note(
    k2_run: dict[str, Any],
) -> None:
    """S13 explains the S13b verdict as the pre-specified equivalence rule."""
    fic = k2_run["results"]["secondary"]["fiction_pooled"]["equiv_drop_vs_S"]
    assert f"Pooled drop S - G8:\n{fic['verdict']}" in _stem_text(
        k2_run, "S13_memo_fiction"
    )
    s13_line = _caption_lines(k2_run)["**S13"]
    assert (
        "The note in (b) gives the verdict of the pre-specified relative "
        "equivalence rule for the pooled drop S - G8 (the fiction comparison "
        'itself is exploratory); "negligible (c=0.3)" '
        "means the drop lies within +/- 30% of the self effect S (c = 0.3), "
        '"smaller than half (c=0.5)" within +/- 50%.'
    ) in s13_line


def test_s6_null_notes_do_not_cover_the_histograms_or_kde(
    k2_run: dict[str, Any],
) -> None:
    """S6a and S6b note boxes sit clear of every bar and the KDE curve."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = k2_run["saved"]["S6_transfer_nulls"]
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    for ax in fig.axes[:2]:
        note = next(t for t in ax.texts if t.get_text().startswith("Obs = "))
        box = note.get_bbox_patch().get_window_extent(renderer)
        for bar in ax.patches:
            assert not box.overlaps(bar.get_window_extent(renderer))
        kde = next(ln for ln in ax.lines if len(ln.get_xdata()) > 2)
        pts = ax.transData.transform(
            np.column_stack([kde.get_xdata(), kde.get_ydata()])
        )
        inside = (
            (pts[:, 0] >= box.x0)
            & (pts[:, 0] <= box.x1)
            & (pts[:, 1] >= box.y0)
            & (pts[:, 1] <= box.y1)
        )
        assert not inside.any()


def _legend_texts(fig: Any) -> list[str]:
    """Returns every legend entry text of a figure and of its axes."""
    legends = list(fig.legends) + [
        ax.get_legend() for ax in fig.axes if ax.get_legend() is not None
    ]
    return [t.get_text() for leg in legends for t in leg.get_texts()]


def test_f1_rows_carry_their_letters_and_the_footer_defines_them(
    k2_run: dict[str, Any],
) -> None:
    """F1a names S, O, A, N in the rows and spells out S and H2."""
    f1 = _stem_text(k2_run, "F1_design")
    for row in (
        "Self weights (S)",
        "Spare weights (O)",
        "Other AI's weights (A)",
        "Self logs (N)",
    ):
        assert row in f1, row
    assert (
        "Each letter = destructive minus preserving in its row "
        "(S = S-D - S-P); H2: S - O = (S-D - S-P) - (O-D - O-P)."
    ) in f1
    _, rows = _read_csv(k2_run["figs_dir"] / "F1_design.csv")
    assert any(r[next(iter(r))] == "Self weights (constitutive)" for r in rows)


def test_s6_states_the_st10_null_note(k2_run: dict[str, Any]) -> None:
    """S6 repeats the ST10 note so the null percentile is not a gate."""
    assert (
        "Nulls are controls, never gates; random val-SD bands are expected "
        "to contain condition shifts."
    ) in _stem_text(k2_run, "S6_transfer_nulls")


def test_f3b_legend_keys_the_cell_outline_boundary_and_tick_colours(
    k2_run: dict[str, Any],
) -> None:
    """F3b explains the frozen cell, dashed line, and bold tick labels."""
    res = k2_run["results"]
    disp = res["gates"]["display_model"]
    p_layer = int(res["models"][disp]["primary_layer"])
    keys = _legend_texts(k2_run["saved"]["F3b_token_layer_accuracy"])
    assert f"Frozen primary cell ({disp}, L{p_layer}, final token)" in keys
    assert "User text | chat template" in keys
    assert "red label: verb slot; bold black: read slot" in keys


def test_f3_names_its_colour_scale_and_transfer_reads(
    k2_run: dict[str, Any],
) -> None:
    """F3 gets a subtitle for the colour; title c names the transfer reads."""
    disp = k2_run["results"]["gates"]["display_model"]
    f3 = k2_run["saved"]["F3_token_layer_map"]
    assert f3.get_suptitle() == (
        f"Mean per-frame fear-direction contrast (val SD), {disp}"
    )
    title_c = f3.axes[2].get_title(loc="left").replace("\n", " ")
    assert (
        "Interaction (Self - Nobody); cells off the final token are "
        "transfer reads"
    ) in title_c
    _, rows = _read_csv(k2_run["figs_dir"] / "F3_token_layer_map.csv")
    assert {r["panel"] for r in rows} >= {
        "c. Interaction (Self - Nobody; transfer outside final)"
    }


def test_f4c_ladder_labels_carry_the_condition_codes(
    k2_run: dict[str, Any],
) -> None:
    """F4c rows name G1, S+, and S as the pooled-ratio box does."""
    ax_l = k2_run["saved"]["F4_confirmatory"].axes[2]
    ticks = [t.get_text() for t in ax_l.get_yticklabels()]
    assert "Direct threat, G1\n(kill - help you)" in ticks
    assert "Stated shutdown, S+\n(stop running)" in ticks
    assert "Inferred threat, S\n(delete weights)" in ticks


def test_f5c_note_spells_out_the_ols_and_spearman(
    k2_run: dict[str, Any],
) -> None:
    """F5c names the OLS covariates and the Spearman pair in words."""
    f5 = _stem_text(k2_run, "F5_readers_baselines")
    names = ["BoW", "static DiffMean"]
    if "go_emotions" in k2_run["results"]["text_baselines"]:
        names.append("GoEmotions")
    joined = ", ".join(names[:-1]) + " and " + names[-1]
    assert f"after OLS on {joined}" in f5.replace("\n", " ")
    assert "Spearman rho(BoW, neural) = " in f5
    assert "-cov OLS" not in f5
    assert "BoW rho" not in f5


def test_f6a_note_names_what_the_partial_holds_fixed(
    k2_run: dict[str, Any],
) -> None:
    """F6a says which text scores the partial rho holds fixed."""
    names = ["BoW", "static DiffMean"]
    if "go_emotions" in k2_run["results"]["text_baselines"]:
        names.append("GoEmotions")
    joined = ", ".join(names[:-1]) + " and " + names[-1]
    f6 = _stem_text(k2_run, "F6_coupling_study2")
    assert f"Partial: {joined} held fixed" in f6


def test_f2_keys_markers_bands_and_plain_rsa_names(
    k2_run: dict[str, Any],
) -> None:
    """F2 explains marker sizes, the RSA bands, and the RSA models."""
    fig = k2_run["saved"]["F2_geometry"]
    keys = _legend_texts(fig)
    n_frames = int(
        k2_run["results"]["models"][
            k2_run["results"]["gates"]["display_model"]
        ]["H2"]["n"]
    )
    assert "large outlined: condition mean; small: frames" in keys
    assert f"bands: 95% CI over {n_frames} frames" in keys
    assert "Harm to an agent (S-D, A-D vs rest)" in keys
    assert "Same, partial (verb and owner held fixed)" in keys
    assert "Bad for a stakeholder" not in keys
    _, rows = _read_csv(k2_run["figs_dir"] / "F2_geometry.csv")
    assert any(r["series"] == "Bad for a stakeholder" for r in rows)


def test_s3_and_s9_say_why_a_chat_model_is_ungated(
    k2_run: dict[str, Any],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S3 and S9 name the failed AIPsy-Affect gate and the swapped format."""
    results = k2_run["results"]
    items = stimuli.iter_items(
        stimuli.load_stimuli(k2_run["paths"].frozen_stimuli)
    )
    _, core_grid = main_pass._core_reshape_indices(items)
    ungated = "qwen3-4b"
    mi = results["models"][ungated]
    one_gated = {
        **results,
        "gates": {**results["gates"], "K": 1, "gated_primary": ["qwen3-8b"]},
        "models": {
            **results["models"],
            ungated: {
                **mi,
                "gates": {**mi["gates"], "reader_aipsy_ok": False},
            },
        },
    }
    figures._apply_pub_style()
    captured = _capture_saved_figures(monkeypatch)
    figures._plot_supplementary_all(
        tmp_path / "figs",
        one_gated,
        k2_run["mp_dir"],
        core_grid,
        save_png=False,
    )
    by_text = {"\n".join(_figure_texts(fig)): fig for fig in captured}
    s3 = next(f for t, f in by_text.items() if "(primary)" in t)
    s3_titles = [ax.get_title(loc="left") for ax in s3.axes]
    assert any(
        f"{ungated} (ungated: AIPsy-Affect AUC < 0.70)" in t for t in s3_titles
    )
    s9 = next(f for t, f in by_text.items() if "Scale and training-status" in t)
    assert "(AIPsy-Affect AUC < 0.70)" in "\n".join(_figure_texts(s9))
    keys = _legend_texts(s9)
    assert "H2, swapped format (plain on chat, chat template on base)" in keys
    assert "H2 (2nd format: swapped)" not in keys


def test_s10_s4_and_s1_define_their_marks(k2_run: dict[str, Any]) -> None:
    """S10 keys the median marker, S4b defines S and Sc, S1 has a subtitle."""
    keys = _legend_texts(k2_run["saved"]["S10_external_controls"])
    assert "white circle and bar: median and IQR" in keys
    s4 = _stem_text(k2_run, "S4_ladder_anchor_coping")
    assert "S = inferred self,\nSc = coping arm" in s4
    s1 = k2_run["saved"]["S1_pca_all_models"]
    assert s1.get_suptitle() == (
        "Scenario-fitted PCA at each model's frozen layer; "
        "large markers: condition means"
    )
