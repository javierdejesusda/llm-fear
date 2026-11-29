"""Tests for publication-ready vector PDF figures and companion CSVs."""

from __future__ import annotations

import pathlib
import sys

from llm_fear import figures, main_analysis, main_pass, models


def test_okabe_ito_and_plain_phrase_legends_follow_plan_rules() -> None:
    assert len(figures.OKABE_ITO) >= 7
    assert len(figures.SHAPES) >= 6
    assert figures.WIDTH_MM_SINGLE == 90.0
    assert figures.WIDTH_MM_MID == 140.0
    assert figures.WIDTH_MM_DOUBLE == 190.0
    for code, phrase in figures.CELL_PHRASES.items():
        assert code not in phrase
        assert len(phrase.split()) >= 2


def test_generate_all_figures_writes_18_vector_pdfs_and_csvs(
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
    produced = figures.generate_all_figures(
        results=results,
        main_pass_dir=mp_dir,
        datasets=paths,
        figures_dir=figs_dir,
        n_flips_map=100,
    )
    assert len(produced) == 18
    import re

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
