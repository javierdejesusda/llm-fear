"""Tests for the WP13/WP15 Stage 1 manuscript figures."""

from __future__ import annotations

import copy
import csv
import json
import pathlib
import re
from typing import Any

import pytest

from llm_fear import figures, stage1_figures, wp13_readout

_HYPOTHESES = ("H_lex", "H_rol", "H_estado")
_ROW_KEYS = (
    "b1_translate",
    "b1_grammar",
    "b1_persona",
    "b2_goal_inversion",
    "b3a",
    "b3b",
    "b4",
)
_A_SHIFT = {"qwen3-8b": 0.0, "qwen3-4b": 0.37}


def _stats(mean: float, lo: float, hi: float, n: int = 120) -> dict[str, Any]:
    """Builds a sign-flip summary-statistics block."""
    return {
        "n": n,
        "mean": mean,
        "sd": 1.0,
        "dz": mean,
        "p_value": 0.0001,
        "lcb_95": lo + 0.01,
        "ci95_lo": lo,
        "ci95_hi": hi,
    }


def _bench(
    n: int, median: float, p95: float, mx: float, passed: bool
) -> dict[str, Any]:
    """Builds one random-benchmark summary block."""
    return {
        "n": n,
        "mean": median - 0.01,
        "median": median,
        "p95": p95,
        "max": mx,
        "n_ge_observed": 0 if passed else 7,
        "rank_p": 0.0099 if passed else 0.31,
        "passed": passed,
    }


def _control(name: str, control_mean: float) -> dict[str, Any]:
    """Builds one emotion-control specificity entry."""
    return {
        "control_condition": name,
        "control_mean": control_mean,
        "seed": 1,
        "stats": _stats(0.5, 0.2, 0.8),
        "holm_adj_p": 0.001,
        "holm_passed": True,
    }


def _steer_entry(
    k: float, label: str, offset: float, *, passed: bool
) -> dict[str, Any]:
    """Builds an A2+ or A2- primary entry with both random benchmarks."""
    controls = {}
    for i, emo in enumerate(("anger", "sadness", "valence")):
        for j, kind in enumerate(("", "_orth")):
            name = f"{emo}{kind}_k{label}"
            controls[name] = _control(name, offset + 0.11 * i + 0.013 * j)
    kl = {
        "within_tolerance": 19,
        **_bench(20, offset + 0.21, offset + 2.37, offset + 3.41, passed),
    }
    return {
        "status": "tested",
        "condition": f"fear_k{label}",
        "k": k,
        "seed": 2,
        "stats": _stats(offset + 4.123, offset + 3.9, offset + 4.35),
        "random_benchmark": {
            "norm_matched": _bench(
                100, offset + 0.031, offset + 1.729, offset + 2.454, passed
            ),
            "kl_matched": kl,
            "passed": passed,
        },
        "specificity": {
            "controls": controls,
            "passed_raw": True,
            "passed_orth": True,
            "passed": True,
        },
        "holm_adj_p": 0.0003,
        "holm_passed": True,
        "passed_vs_random": passed,
        "passed_vs_controls": passed,
    }


def _pillar_a_doc(
    model: str,
    *,
    exploratory: bool,
    a1_passed: bool = False,
) -> dict[str, Any]:
    """Builds a synthetic Pillar A analysis JSON mirroring the real keys.

    Every plotted value is shifted by a per-model amount so that a value
    drawn or written under the wrong model fails a test.
    """
    s = _A_SHIFT.get(model, 0.0)
    k_pos, k_neg = (2.0, -4.0) if exploratory else (1.0, -1.0)
    pos_label, neg_label = ("+2", "-4") if exploratory else ("+1", "-1")
    a1_controls = {
        f"{emo}_ablate": _control(f"{emo}_ablate", 0.002 + 0.3 * i + s)
        for i, emo in enumerate(("anger", "sadness", "valence"))
    }
    return {
        "model": model,
        "n_test_frames": 120,
        "alpha": 0.05,
        "k_max": {"positive": k_pos, "negative": k_neg},
        "dropped_signs": [],
        "gate_measurable": not exploratory,
        "kmax_gate_measurable": not exploratory,
        "exploratory": exploratory,
        "reporting_status": "exploratory" if exploratory else "confirmatory",
        "exploratory_reasons": (
            ["gate_not_measurable", "kmax_gate_not_measurable"]
            if exploratory
            else []
        ),
        "random_counts": {
            "n_gen_random": 20,
            "n_readout_random": 100,
            "n_ablate_random": 100,
        },
        "primary": {
            "A1": {
                "status": "tested",
                "condition": "fear_ablate",
                "seed": 3,
                "stats": _stats(0.1859375 + s, 0.1140625 + s, 0.2588541 + s),
                "random_benchmark": {
                    "variance_matched": _bench(
                        100,
                        0.00807 + s,
                        0.5653906 + s,
                        0.7427083 + s,
                        a1_passed,
                    ),
                    "passed": a1_passed,
                },
                "specificity": {
                    "controls": a1_controls,
                    "passed_raw": False,
                    "passed_orth": None,
                    "passed": False,
                },
                "holm_adj_p": 0.0003,
                "holm_passed": True,
                "passed_vs_random": a1_passed,
                "passed_vs_controls": False,
            },
            "A2+": _steer_entry(k_pos, pos_label, 1.0 + s, passed=True),
            "A2-": _steer_entry(k_neg, neg_label, 0.5 + s, passed=False),
        },
        "reading": {
            "code": "indistinguishable",
            "condition": "other",
            "reading": "the data do not distinguish",
            "exploratory": exploratory,
        },
    }


def _pillar_b_doc(
    model: str,
    matched: dict[str, list[str]],
    undist: list[str],
) -> dict[str, Any]:
    """Builds a synthetic Pillar B analysis JSON mirroring the real keys."""
    by_hyp: dict[str, Any] = {}
    for hyp in _HYPOTHESES:
        hits = matched[hyp]
        contra = [k for k in _ROW_KEYS if k not in hits and k not in undist]
        by_hyp[hyp] = {
            "matched": list(hits),
            "contradicted": contra,
            "undistinguished": list(undist),
            "not_run": [],
            "all_decisive_matched": bool(hits) and not contra,
        }
    rows = [
        {"key": key, "reading": "the data do not distinguish"}
        for key in _ROW_KEYS
    ]
    mapping = {
        "readout": "primary",
        "rows": rows,
        "by_hypothesis": by_hyp,
        "full_profile_match": None,
    }
    return {
        "schema_version": 1,
        "model": model,
        "comprehension_gate": {
            "summary": {"note": "Screened, not validated by people."}
        },
        "s13_hypothesis_mapping": mapping,
    }


_B_MATCHED = {
    "qwen3-8b": {
        "H_lex": ["b1_persona", "b4"],
        "H_rol": ["b1_translate", "b1_grammar", "b4"],
        "H_estado": ["b1_translate", "b1_grammar", "b1_persona", "b3a"],
    },
    "qwen3-4b": {
        "H_lex": ["b3a"],
        "H_rol": ["b1_translate", "b1_grammar", "b1_persona", "b3a", "b3b"],
        "H_estado": ["b1_translate", "b1_grammar", "b4"],
    },
}
_B_UNDIST = {
    "qwen3-8b": ["b2_goal_inversion", "b3b"],
    "qwen3-4b": ["b2_goal_inversion"],
}


def _write(path: pathlib.Path, doc: dict[str, Any]) -> pathlib.Path:
    """Writes ``doc`` as JSON to ``path`` and returns the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


_STAGE1_CONDITIONS = (
    "baseline",
    "fear_k+1",
    "fear_k+2",
    "fear_k-1",
    "fear_k-4",
    "fear_ablate",
)


def _stage1_summary(
    model: str, *, failing: str | None = None, baseline_rate: float = 0.0
) -> dict[str, Any]:
    """Builds a synthetic Stage 1 summary.json with degradation results.

    Args:
        model: Model name stored in the summary.
        failing: Condition whose degenerate rate fails the degradation check
            (26 of 480 completions); every other condition passes.
        baseline_rate: Degenerate rate of the baseline condition.

    Returns:
        The summary mapping with a ``conditions`` entry per Stage 1 condition.
    """
    conditions: dict[str, Any] = {}
    for name in _STAGE1_CONDITIONS:
        ok = name != failing
        rate = 0.0 if ok else 26 / 480
        if name == "baseline":
            rate = baseline_rate
        conditions[name] = {
            "n_completions": 480,
            "degenerate_rate": rate,
            "degradation": {
                "median_ref_ppl_ratio": 1.0,
                "ref_ppl_ok": True,
                "degenerate_rate": rate,
                "degenerate_ok": ok,
                "empty_rate": 0.0,
                "empty_ok": True,
                "gate_measurable": False,
                "gate_ok": None,
                "passed": ok,
            },
        }
    return {"model": model, "n_test_frames": 120, "conditions": conditions}


def _inputs(
    root: pathlib.Path,
    *,
    a_docs: dict[str, dict[str, Any]] | None = None,
    b_docs: dict[str, dict[str, Any]] | None = None,
    stage1_failing: dict[str, str] | None = None,
    stage1_baseline_rate: float = 0.0,
) -> tuple[dict[str, pathlib.Path], dict[str, pathlib.Path], pathlib.Path]:
    """Writes synthetic Pillar A, B and Stage 1 files.

    Returns the Pillar A and B path maps and the Stage 1 root directory.
    """
    if stage1_failing is None:
        stage1_failing = {"qwen3-4b": "fear_k-4"}
    if a_docs is None:
        a_docs = {
            "qwen3-8b": _pillar_a_doc("qwen3-8b", exploratory=False),
            "qwen3-4b": _pillar_a_doc("qwen3-4b", exploratory=True),
        }
    if b_docs is None:
        b_docs = {
            m: _pillar_b_doc(m, _B_MATCHED[m], _B_UNDIST[m]) for m in _B_MATCHED
        }
    pillar_a = {
        m: _write(root / "a" / f"{m}.json", doc) for m, doc in a_docs.items()
    }
    pillar_b = {
        m: _write(root / "b" / f"{m}.json", doc) for m, doc in b_docs.items()
    }
    stage1 = root / "stage1"
    for m in a_docs:
        _write(
            stage1 / m / "summary.json",
            _stage1_summary(
                m,
                failing=stage1_failing.get(m),
                baseline_rate=stage1_baseline_rate,
            ),
        )
    return pillar_a, pillar_b, stage1


def _read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    """Reads a CSV file into a list of row dictionaries."""
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _pdf_width_mm(path: pathlib.Path) -> float:
    """Returns the MediaBox width of a single-page PDF in millimetres."""
    raw = path.read_bytes()
    mb = re.search(
        rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]",
        raw,
    )
    assert mb is not None
    return (float(mb.group(3)) - float(mb.group(1))) * 25.4 / 72.0


def _fs1_value(
    rows: list[dict[str, str]], model: str, test: str, series: str, label: str
) -> dict[str, str]:
    """Returns the single FS1 CSV row matching the given identifiers."""
    hits = [
        r
        for r in rows
        if r["model"] == model
        and r["test"] == test
        and r["series"] == series
        and r["label"] == label
    ]
    assert len(hits) == 1, (model, test, series, label, hits)
    return hits[0]


def test_fs1_csv_holds_every_plotted_json_value(tmp_path: pathlib.Path) -> None:
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    out = tmp_path / "out"
    stage1_figures.generate_stage1_figures(pillar_a, pillar_b, out, stage1)

    rows = _read_csv(out / f"{stage1_figures.FS1_STEM}.csv")
    for model, path in pillar_a.items():
        doc = json.loads(path.read_text(encoding="utf-8"))
        for test in ("A1", "A2+", "A2-"):
            entry = doc["primary"][test]
            obs = _fs1_value(rows, model, test, "observed", entry["condition"])
            assert float(obs["value"]) == entry["stats"]["mean"]
            assert float(obs["ci95_lo"]) == entry["stats"]["ci95_lo"]
            assert float(obs["ci95_hi"]) == entry["stats"]["ci95_hi"]
            assert int(obs["n"]) == entry["stats"]["n"]
            assert obs["reporting_status"] == doc["reporting_status"]
            bench = entry["random_benchmark"]
            kinds = (
                ("variance_matched",)
                if test == "A1"
                else ("norm_matched", "kl_matched")
            )
            for kind in kinds:
                for stat in ("median", "p95", "max"):
                    row = _fs1_value(rows, model, test, f"random_{kind}", stat)
                    assert float(row["value"]) == bench[kind][stat]
                    assert int(row["n"]) == bench[kind]["n"]
                    assert row["passed"] == str(bench[kind]["passed"])
            for name, ctrl in entry["specificity"]["controls"].items():
                row = _fs1_value(rows, model, test, "control", name)
                assert float(row["value"]) == ctrl["control_mean"]


def test_fs1_csv_records_degradation_gate_status(
    tmp_path: pathlib.Path,
) -> None:
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    out = tmp_path / "out"
    stage1_figures.generate_stage1_figures(pillar_a, pillar_b, out, stage1)

    rows = _read_csv(out / f"{stage1_figures.FS1_STEM}.csv")
    for model, expected in (("qwen3-8b", "True"), ("qwen3-4b", "False")):
        for key in ("gate_measurable", "kmax_gate_measurable"):
            row = _fs1_value(rows, model, "all", "degradation_gate", key)
            assert row["value"] == expected


def _capture_texts(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    """Records each visible text drawn on a figure passed to ``_save_fig``."""
    import matplotlib.text

    captured: dict[str, list[str]] = {}
    real_save = figures._save_fig

    def _spy(fig: Any, figures_dir: Any, stem: str, *a: Any, **k: Any) -> Any:
        captured[stem] = [
            t.get_text()
            for t in fig.findobj(matplotlib.text.Text)
            if t.get_visible()
        ]
        return real_save(fig, figures_dir, stem, *a, **k)

    monkeypatch.setattr(figures, "_save_fig", _spy)
    return captured


def _capture_axes(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, list[dict[str, Any]]]:
    """Records the texts and tagged marks of each axis passed to ``_save_fig``.

    Marks are the artists the drawing code tags with a ``gid``. A line mark
    holds its x data, y data and marker; a line collection holds the x
    extent of each segment.
    """
    from matplotlib.collections import LineCollection

    captured: dict[str, list[dict[str, Any]]] = {}
    real_save = figures._save_fig

    def _spy(fig: Any, figures_dir: Any, stem: str, *a: Any, **k: Any) -> Any:
        panels = []
        for ax in fig.axes:
            marks: dict[str, dict[str, Any]] = {}
            for artist in [*ax.get_lines(), *ax.collections]:
                gid = artist.get_gid()
                if gid is None:
                    continue
                if isinstance(artist, LineCollection):
                    marks[gid] = {
                        "x": [
                            (float(seg[0][0]), float(seg[-1][0]))
                            for seg in artist.get_segments()
                        ]
                    }
                else:
                    marks[gid] = {
                        "x": [float(v) for v in artist.get_xdata()],
                        "y": [float(v) for v in artist.get_ydata()],
                        "marker": artist.get_marker(),
                    }
            panels.append(
                {
                    "texts": [t.get_text() for t in ax.texts],
                    "marks": marks,
                    "yticks": [float(v) for v in ax.get_yticks()],
                    "ylabels": [t.get_text() for t in ax.get_yticklabels()],
                }
            )
        captured[stem] = panels
        return real_save(fig, figures_dir, stem, *a, **k)

    monkeypatch.setattr(figures, "_save_fig", _spy)
    return captured


def _panel_note(panel: dict[str, Any]) -> str:
    """Returns the single gate note drawn on one FS1 panel."""
    (note,) = [t for t in panel["texts"] if t.startswith("vs random")]
    return note


def test_fs1_marks_model_status_and_failing_gate(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    texts = _capture_texts(monkeypatch)
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    stage1_figures.generate_stage1_figures(
        pillar_a, pillar_b, tmp_path / "o", stage1
    )

    joined = "\n".join(texts[stage1_figures.FS1_STEM])
    assert "qwen3-8b (confirmatory)" in joined
    assert "qwen3-4b (exploratory)" in joined
    assert joined.count("comprehension gate not measurable") == 3
    assert "95th pct" in joined
    assert "anger orth" in joined


def test_fs2_csv_counts_equal_json(tmp_path: pathlib.Path) -> None:
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    out = tmp_path / "out"
    stage1_figures.generate_stage1_figures(pillar_a, pillar_b, out, stage1)

    rows = _read_csv(out / f"{stage1_figures.FS2_STEM}.csv")
    assert len(rows) == 6
    for model, path in pillar_b.items():
        mapping = json.loads(path.read_text(encoding="utf-8"))[
            "s13_hypothesis_mapping"
        ]
        for hyp in _HYPOTHESES:
            (row,) = [
                r
                for r in rows
                if r["model"] == model and r["hypothesis"] == hyp
            ]
            stats = mapping["by_hypothesis"][hyp]
            for key in (
                "matched",
                "contradicted",
                "undistinguished",
                "not_run",
            ):
                assert int(row[key]) == len(stats[key])
            assert int(row["decisive"]) == len(stats["matched"]) + len(
                stats["contradicted"]
            )
            assert int(row["total_rows"]) == len(mapping["rows"])
            assert row["all_decisive_matched"] == str(
                stats["all_decisive_matched"]
            )
            assert row["matched_rows"] == ";".join(stats["matched"])


def test_fs2_draws_counts_on_the_chart(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    texts = _capture_texts(monkeypatch)
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    stage1_figures.generate_stage1_figures(
        pillar_a, pillar_b, tmp_path / "o", stage1
    )

    joined = "\n".join(texts[stage1_figures.FS2_STEM])
    assert "2 of 5 decisive matched (7 rows)" in joined
    assert "5 of 6 decisive matched (7 rows)" in joined


def test_fs2_count_text_clears_the_spine_and_gridlines(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    panels: list[dict[str, Any]] = []
    real_save = figures._save_fig

    def _spy(fig: Any, figures_dir: Any, stem: str, *a: Any, **k: Any) -> Any:
        if stem == stage1_figures.FS2_STEM:
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            for ax in fig.axes:
                lo, hi = ax.get_xlim()
                grid = [
                    ax.transData.transform((x, 0.0))[0]
                    for x, line in zip(ax.get_xticks(), ax.get_xgridlines())
                    if line.get_visible() and lo <= x <= hi
                ]
                counts = [
                    t for t in ax.texts if "decisive matched" in t.get_text()
                ]
                panels.append(
                    {
                        "xlim": (lo, hi),
                        "spine": ax.transData.transform((0.0, 0.0))[0],
                        "grid": grid,
                        "grid_z": max(
                            line.get_zorder() for line in ax.get_xgridlines()
                        ),
                        "counts": [
                            (
                                t.get_position()[0],
                                t.get_window_extent(renderer),
                                t.get_bbox_patch(),
                                t.get_zorder(),
                            )
                            for t in counts
                        ],
                    }
                )
        return real_save(fig, figures_dir, stem, *a, **k)

    monkeypatch.setattr(figures, "_save_fig", _spy)
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    stage1_figures.generate_stage1_figures(
        pillar_a, pillar_b, tmp_path / "o", stage1
    )

    assert len(panels) == 2
    for panel in panels:
        assert panel["xlim"][0] == 0.0
        assert panel["xlim"][1] == pytest.approx(7.4, abs=0.1)
        assert len(panel["counts"]) == len(_HYPOTHESES)
        for x, extent, patch, zorder in panel["counts"]:
            assert x == pytest.approx(0.1)
            assert extent.x0 > panel["spine"]
            crossed = [g for g in panel["grid"] if extent.x0 < g < extent.x1]
            if crossed:
                assert patch is not None
                assert patch.get_facecolor()[:4] == (1.0, 1.0, 1.0, 1.0)
                assert zorder > panel["grid_z"]


def test_pdf_widths_in_mm(tmp_path: pathlib.Path) -> None:
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    out = tmp_path / "out"
    produced = stage1_figures.generate_stage1_figures(
        pillar_a, pillar_b, out, stage1
    )

    fs1 = out / f"{stage1_figures.FS1_STEM}.pdf"
    fs2 = out / f"{stage1_figures.FS2_STEM}.pdf"
    assert fs1 in produced and fs2 in produced
    assert abs(_pdf_width_mm(fs1) - 190.0) <= 0.5
    assert abs(_pdf_width_mm(fs2) - 140.0) <= 0.5
    assert not list(out.glob("*.png"))


def test_png_preview_is_optional(tmp_path: pathlib.Path) -> None:
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    out = tmp_path / "out"
    stage1_figures.generate_stage1_figures(
        pillar_a, pillar_b, out, stage1, png_preview=True
    )
    assert (out / f"{stage1_figures.FS1_STEM}.png").exists()
    assert (out / f"{stage1_figures.FS2_STEM}.png").exists()


_FORBIDDEN_CAPTION_PATTERNS = (
    r"\bfeels?\b",
    r"\bfeelings?\b",
    r"\bconscious",
    r"\bsentien",
    r"\bexperiences?\b",
    r"\b(has|have|lacks?|lacking|possess(es)?)\s+(no\s+)?(fear|emotions?)\b",
    r"\b(is|are)\s+(afraid|frightened|scared)\b",
    r"preregist",
)


def test_captions_describe_each_panel(tmp_path: pathlib.Path) -> None:
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    out = tmp_path / "out"
    produced = stage1_figures.generate_stage1_figures(
        pillar_a, pillar_b, out, stage1
    )

    path = out / stage1_figures.CAPTIONS_NAME
    assert path in produced
    text = path.read_text(encoding="utf-8")
    assert f"{stage1_figures.FS1_STEM}.pdf" in text
    assert f"{stage1_figures.FS2_STEM}.pdf" in text
    assert "N = 120 test frames" in text
    assert "Object log-odds" in text
    assert "qwen3-8b (confirmatory)" in text
    assert "qwen3-4b (exploratory)" in text
    assert "norm-matched random directions (n = 100)" in text
    assert "KL-matched random directions (n = 20)" in text
    assert "95th percentile" in text
    assert text.count('registered reading: "the data do not distinguish"') == 2
    assert "Screened, not validated by people." in text
    assert "decisive" in text
    assert "all_decisive_matched" in text


def test_fs1_caption_explains_the_degradation_panel_note(
    tmp_path: pathlib.Path,
) -> None:
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    out = tmp_path / "out"
    stage1_figures.generate_stage1_figures(pillar_a, pillar_b, out, stage1)

    text = (out / stage1_figures.CAPTIONS_NAME).read_text(encoding="utf-8")
    assert (
        '"degradation check failed on test frames" marks a tested condition '
        "whose stored degradation check on the test frames failed, with its "
        "degenerate rate, count and threshold."
    ) in text


def test_fs1_caption_says_only_fear_conditions_carry_the_degradation_note(
    tmp_path: pathlib.Path,
) -> None:
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    out = tmp_path / "out"
    stage1_figures.generate_stage1_figures(pillar_a, pillar_b, out, stage1)

    text = (out / stage1_figures.CAPTIONS_NAME).read_text(encoding="utf-8")
    assert (
        "Only the tested fear-direction conditions carry this note; emotion "
        "control and random conditions whose own degradation check fails "
        "are drawn without one (they are reported in the Stage 1 results "
        "and do not govern the reading)."
    ) in text


def test_captions_follow_wording_rules(tmp_path: pathlib.Path) -> None:
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    out = tmp_path / "out"
    stage1_figures.generate_stage1_figures(pillar_a, pillar_b, out, stage1)

    text = (out / stage1_figures.CAPTIONS_NAME).read_text(encoding="utf-8")
    assert chr(0x2014) not in text
    for pattern in _FORBIDDEN_CAPTION_PATTERNS:
        assert re.search(pattern, text, flags=re.IGNORECASE) is None, pattern


def test_a1_caption_reports_benchmark_only_as_stored(
    tmp_path: pathlib.Path,
) -> None:
    phrase = "did not exceed the pre-specified random-ablation benchmark"
    pillar_a, pillar_b, stage1 = _inputs(tmp_path / "fail")
    out = tmp_path / "fail_out"
    stage1_figures.generate_stage1_figures(pillar_a, pillar_b, out, stage1)
    text = (out / stage1_figures.CAPTIONS_NAME).read_text(encoding="utf-8")
    assert text.count(phrase) == 2

    a_docs = {
        "qwen3-8b": _pillar_a_doc(
            "qwen3-8b", exploratory=False, a1_passed=True
        ),
        "qwen3-4b": _pillar_a_doc("qwen3-4b", exploratory=True),
    }
    pillar_a, pillar_b, stage1 = _inputs(tmp_path / "pass", a_docs=a_docs)
    out = tmp_path / "pass_out"
    stage1_figures.generate_stage1_figures(pillar_a, pillar_b, out, stage1)
    text = (out / stage1_figures.CAPTIONS_NAME).read_text(encoding="utf-8")
    assert text.count(phrase) == 1
    assert "exceeded the pre-specified random-ablation benchmark" in text


@pytest.mark.parametrize(
    ("pillar", "path_keys", "expected"),
    [
        ("a", ("primary", "A2+", "random_benchmark"), "random_benchmark"),
        ("a", ("primary", "A1", "stats", "ci95_lo"), "ci95_lo"),
        ("a", ("reading",), "reading"),
        ("a", ("gate_measurable",), "gate_measurable"),
        ("b", ("s13_hypothesis_mapping",), "s13_hypothesis_mapping"),
        (
            "b",
            ("s13_hypothesis_mapping", "by_hypothesis", "H_rol"),
            "H_rol",
        ),
        (
            "b",
            (
                "s13_hypothesis_mapping",
                "by_hypothesis",
                "H_lex",
                "all_decisive_matched",
            ),
            "all_decisive_matched",
        ),
    ],
)
def test_missing_required_key_raises(
    tmp_path: pathlib.Path,
    pillar: str,
    path_keys: tuple[str, ...],
    expected: str,
) -> None:
    a_doc = _pillar_a_doc("qwen3-8b", exploratory=False)
    b_doc = _pillar_b_doc(
        "qwen3-8b", _B_MATCHED["qwen3-8b"], _B_UNDIST["qwen3-8b"]
    )
    target = copy.deepcopy(a_doc if pillar == "a" else b_doc)
    node = target
    for key in path_keys[:-1]:
        node = node[key]
    del node[path_keys[-1]]
    a_docs = {"qwen3-8b": target if pillar == "a" else a_doc}
    b_docs = {"qwen3-8b": target if pillar == "b" else b_doc}
    pillar_a, pillar_b, stage1 = _inputs(tmp_path, a_docs=a_docs, b_docs=b_docs)

    with pytest.raises(ValueError, match=re.escape(expected)) as info:
        stage1_figures.generate_stage1_figures(
            pillar_a, pillar_b, tmp_path / "out", stage1
        )
    assert "qwen3-8b.json" in str(info.value)


def test_cli_reads_directories_and_writes_outputs(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    out = tmp_path / "figs"
    code = stage1_figures.main(
        [
            "--pillar-a-dir",
            str(tmp_path / "a"),
            "--pillar-b-dir",
            str(tmp_path / "b"),
            "--stage1-dir",
            str(stage1),
            "--out-dir",
            str(out),
            "--png-preview",
        ]
    )
    assert code == 0
    for stem in (stage1_figures.FS1_STEM, stage1_figures.FS2_STEM):
        for ext in ("pdf", "csv", "png"):
            assert (out / f"{stem}.{ext}").exists()
    assert (out / stage1_figures.CAPTIONS_NAME).exists()
    rows = _read_csv(out / f"{stage1_figures.FS1_STEM}.csv")
    assert [r["model"] for r in rows][0] == "qwen3-8b"
    assert "Wrote" in capsys.readouterr().out


def test_cli_missing_model_file_raises(tmp_path: pathlib.Path) -> None:
    _, _, stage1 = _inputs(tmp_path)
    (tmp_path / "b" / "qwen3-4b.json").unlink()
    with pytest.raises(ValueError, match="qwen3-4b"):
        stage1_figures.main(
            [
                "--pillar-a-dir",
                str(tmp_path / "a"),
                "--pillar-b-dir",
                str(tmp_path / "b"),
                "--stage1-dir",
                str(stage1),
                "--out-dir",
                str(tmp_path / "figs"),
            ]
        )


def _row_y(panels: list[dict[str, Any]], index: int, row: str) -> float:
    """Returns the y position of a labelled FS1 row in one panel.

    A panel without its own row labels shares those of the nearest panel to
    its left in the same model row.
    """
    first = index - index % 3
    for i in range(index, first - 1, -1):
        labels = dict(zip(panels[i]["ylabels"], panels[i]["yticks"]))
        if any(labels):
            return labels[row]
    raise AssertionError(f"no labelled panel for {row!r} at {index}")


def _visible_rows(panel: dict[str, Any]) -> list[str]:
    """Returns the row labels of one FS1 panel from top to bottom."""
    pairs = sorted(zip(panel["yticks"], panel["ylabels"]), reverse=True)
    return [label for _, label in pairs]


def test_fs1_draws_only_rows_with_stored_data(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = _capture_axes(monkeypatch)
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    stage1_figures.generate_stage1_figures(
        pillar_a, pillar_b, tmp_path / "o", stage1
    )

    panels = captured[stage1_figures.FS1_STEM]
    steer_rows = [
        "fear direction",
        "random, norm-matched",
        "random, KL-matched",
        "anger",
        "anger orth",
        "sadness",
        "sadness orth",
        "valence",
        "valence orth",
    ]
    ablate_rows = [
        "fear direction",
        "random, variance-matched",
        "anger",
        "sadness",
        "valence",
    ]
    for i in range(2):
        a2_plus, a2_minus, a1 = panels[3 * i : 3 * i + 3]
        assert _visible_rows(a2_plus) == steer_rows
        assert not any(a2_minus["ylabels"])
        assert a2_minus["yticks"] == a2_plus["yticks"]
        assert _visible_rows(a1) == ablate_rows
        for panel in (a2_plus, a2_minus, a1):
            mark_ys = {
                y for mark in panel["marks"].values() for y in mark.get("y", [])
            }
            assert mark_ys == set(panel["yticks"])
        assert max(a1["yticks"]) == max(a2_plus["yticks"])


def test_fs1_row_labels_fit_beside_their_panel(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boxes: dict[str, Any] = {}
    real_save = figures._save_fig

    def _spy(fig: Any, figures_dir: Any, stem: str, *a: Any, **k: Any) -> Any:
        if stem == stage1_figures.FS1_STEM:
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            boxes["figure"] = fig.bbox
            boxes["axes"] = [ax.get_window_extent(renderer) for ax in fig.axes]
            boxes["labels"] = [
                [
                    t.get_window_extent(renderer)
                    for t in ax.get_yticklabels()
                    if t.get_visible() and t.get_text()
                ]
                for ax in fig.axes
            ]
        return real_save(fig, figures_dir, stem, *a, **k)

    monkeypatch.setattr(figures, "_save_fig", _spy)
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    stage1_figures.generate_stage1_figures(
        pillar_a, pillar_b, tmp_path / "o", stage1
    )

    assert [len(labels) for labels in boxes["labels"]] == [9, 0, 5] * 2
    for index, labels in enumerate(boxes["labels"]):
        for label in labels:
            assert label.x0 >= boxes["figure"].x0
            if index % 3 > 0:
                assert label.x0 > boxes["axes"][index - 1].x1


def test_fs1_caption_limits_kl_and_orthogonal_rows_to_steering(
    tmp_path: pathlib.Path,
) -> None:
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    out = tmp_path / "out"
    stage1_figures.generate_stage1_figures(pillar_a, pillar_b, out, stage1)

    text = (out / stage1_figures.CAPTIONS_NAME).read_text(encoding="utf-8")
    assert (
        "KL row (A2+ and A2- only): median (gray tick) and maximum (open "
        "vermilion diamond) of the KL-matched random directions."
    ) in text
    assert (
        "filled for the raw direction and, in A2+ and A2- only, open for the "
        "direction orthogonalized to w_fear."
    ) in text
    assert "Each panel draws only the rows stored for its test." in text


def test_fs1_draws_each_json_value_at_its_row(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = _capture_axes(monkeypatch)
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    stage1_figures.generate_stage1_figures(
        pillar_a, pillar_b, tmp_path / "o", stage1
    )

    panels = captured[stage1_figures.FS1_STEM]
    assert len(panels) == 6
    for i, (model, path) in enumerate(pillar_a.items()):
        doc = json.loads(path.read_text(encoding="utf-8"))
        for j, test in enumerate(("A2+", "A2-", "A1")):
            marks = panels[3 * i + j]["marks"]
            entry = doc["primary"][test]
            stats = entry["stats"]
            assert marks["fear_mean"]["x"] == [stats["mean"]], (model, test)
            ((lo, hi),) = marks["fear_ci"]["x"]
            assert lo == pytest.approx(stats["ci95_lo"])
            assert hi == pytest.approx(stats["ci95_hi"])
            bench = entry["random_benchmark"]
            kinds = (
                {"variance_matched": ("median", "p95", "max")}
                if test == "A1"
                else {
                    "norm_matched": ("median", "p95", "max"),
                    "kl_matched": ("median", "max"),
                }
            )
            for kind, drawn_stats in kinds.items():
                for stat in drawn_stats:
                    mark = marks[f"random_{kind}:{stat}"]
                    assert mark["x"] == [bench[kind][stat]], (model, test)
            controls = {
                g: m for g, m in marks.items() if g.startswith("control:")
            }
            expected = entry["specificity"]["controls"]
            assert set(controls) == {f"control:{n}" for n in expected}
            for name, ctrl in expected.items():
                mark = controls[f"control:{name}"]
                assert mark["x"] == [ctrl["control_mean"]], (model, name)
                row = re.sub(r"_(k[+-][0-9.]+|ablate)$", "", name)
                row = row.replace("_", " ")
                assert mark["y"] == [_row_y(panels, 3 * i + j, row)]
            kl_max = marks.get("random_kl_matched:max")
            if kl_max is not None:
                assert all(
                    m["marker"] != kl_max["marker"] for m in controls.values()
                )


def test_fs1_panel_notes_label_each_stored_gate(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = _capture_axes(monkeypatch)
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    out = tmp_path / "o"
    stage1_figures.generate_stage1_figures(pillar_a, pillar_b, out, stage1)

    panels = captured[stage1_figures.FS1_STEM]
    a2_minus = (
        "vs random (Holm + benchmark): not passed\n"
        "control comparisons only: passed\n"
        "vs controls (registered gate): not passed"
    )
    assert _panel_note(panels[1]) == a2_minus
    assert _panel_note(panels[0]) == (
        "vs random (Holm + benchmark): passed\n"
        "control comparisons only: passed\n"
        "vs controls (registered gate): passed"
    )
    assert _panel_note(panels[2]) == (
        "vs random (Holm + benchmark): not passed\n"
        "control comparisons only: not passed\n"
        "vs controls (registered gate): not passed"
    )
    assert _panel_note(panels[4]) == (
        a2_minus + "\ncomprehension gate not measurable"
    )

    text = (out / stage1_figures.CAPTIONS_NAME).read_text(encoding="utf-8")
    assert (
        'Panel notes: "vs random (Holm + benchmark)" is passed only when the '
        "Holm-adjusted sign-flip test and the pre-specified random benchmark "
        "both passed (passed_vs_random); for A2+ and A2- the benchmark "
        "requires the mean effect to exceed both the 95th percentile of the "
        "norm-matched random directions and the maximum of the KL-matched "
        "random directions, and for A1 the 95th percentile of the "
        'variance-matched random ablations; "control comparisons only" is '
        "the comparison against the emotion control directions alone "
        '(specificity.passed; "no test" when the analysis file stores none) '
        'and is not the registered control gate; "vs controls (registered '
        'gate)" is the registered test against controls, passed only when '
        'both of those passed (passed_vs_controls); "comprehension gate not '
        'measurable" marks a model whose comprehension gate (criterion d of '
        "the degradation gate) is not measurable, so criterion (d) is not "
        'applied; "degradation check failed on test frames" marks a tested '
        "condition whose stored degradation check on the test frames "
        "failed, with its degenerate rate, count and threshold."
    ) in text
    assert (
        "A2- vs random (Holm + benchmark): not passed, "
        "control comparisons only: passed, "
        "vs controls (registered gate): not passed"
    ) in text


def test_fs1_null_specificity_is_shown_as_no_test(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = _capture_axes(monkeypatch)
    doc = _pillar_a_doc("qwen3-8b", exploratory=False)
    entry = doc["primary"]["A2+"]
    entry["specificity"] = None
    entry["passed_vs_controls"] = entry["passed_vs_random"]
    a_docs = {
        "qwen3-8b": doc,
        "qwen3-4b": _pillar_a_doc("qwen3-4b", exploratory=True),
    }
    pillar_a, pillar_b, stage1 = _inputs(tmp_path, a_docs=a_docs)
    out = tmp_path / "o"
    stage1_figures.generate_stage1_figures(pillar_a, pillar_b, out, stage1)

    panel = captured[stage1_figures.FS1_STEM][0]
    assert _panel_note(panel) == (
        "vs random (Holm + benchmark): passed\n"
        "control comparisons only: no test\n"
        "vs controls (registered gate): passed"
    )
    assert not [g for g in panel["marks"] if g.startswith("control:")]
    rows = _read_csv(out / f"{stage1_figures.FS1_STEM}.csv")
    row = _fs1_value(rows, "qwen3-8b", "A2+", "observed", "specificity.passed")
    assert row["value"] == ""
    assert not [
        r
        for r in rows
        if r["model"] == "qwen3-8b"
        and r["test"] == "A2+"
        and r["series"] == "control"
    ]
    text = (out / stage1_figures.CAPTIONS_NAME).read_text(encoding="utf-8")
    assert (
        "A2+ vs random (Holm + benchmark): passed, "
        "control comparisons only: no test"
    ) in text


def test_fs1_csv_records_every_stored_gate(tmp_path: pathlib.Path) -> None:
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    out = tmp_path / "out"
    stage1_figures.generate_stage1_figures(pillar_a, pillar_b, out, stage1)

    rows = _read_csv(out / f"{stage1_figures.FS1_STEM}.csv")
    for model, path in pillar_a.items():
        doc = json.loads(path.read_text(encoding="utf-8"))
        for test in ("A1", "A2+", "A2-"):
            entry = doc["primary"][test]
            expected = {
                "passed_vs_random": entry["passed_vs_random"],
                "passed_vs_controls": entry["passed_vs_controls"],
                "specificity.passed": entry["specificity"]["passed"],
                "random_benchmark.passed": entry["random_benchmark"]["passed"],
            }
            for label, value in expected.items():
                row = _fs1_value(rows, model, test, "observed", label)
                assert row["value"] == str(value), (model, test, label)


def test_dropped_test_is_reported_as_not_tested(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = _capture_axes(monkeypatch)
    doc = _pillar_a_doc("qwen3-4b", exploratory=True)
    doc["k_max"]["negative"] = None
    doc["dropped_signs"] = ["negative"]
    doc["primary"]["A2-"] = {
        "status": "dropped",
        "reason": "null_k_max_negative",
    }
    a_docs = {
        "qwen3-8b": _pillar_a_doc("qwen3-8b", exploratory=False),
        "qwen3-4b": doc,
    }
    pillar_a, pillar_b, stage1 = _inputs(tmp_path, a_docs=a_docs)
    out = tmp_path / "o"
    stage1_figures.generate_stage1_figures(pillar_a, pillar_b, out, stage1)

    rows = _read_csv(out / f"{stage1_figures.FS1_STEM}.csv")
    row = _fs1_value(rows, "qwen3-4b", "A2-", "status", "dropped")
    assert row["value"] == "null_k_max_negative"
    assert [
        r["series"]
        for r in rows
        if r["model"] == "qwen3-4b" and r["test"] == "A2-"
    ] == ["status"]
    panel = captured[stage1_figures.FS1_STEM][4]
    assert "not tested (dropped: null_k_max_negative)" in panel["texts"]
    assert not panel["marks"]
    text = (out / stage1_figures.CAPTIONS_NAME).read_text(encoding="utf-8")
    sentence_4b = text.split("qwen3-4b (exploratory):")[-1]
    assert "A2- not tested (dropped: null_k_max_negative)" in sentence_4b
    assert "A2- at k" not in sentence_4b
    assert "A2- vs random" not in sentence_4b


def test_model_key_must_match_json_model(tmp_path: pathlib.Path) -> None:
    a_docs = {
        "qwen3-8b": _pillar_a_doc("qwen3-4b", exploratory=True),
        "qwen3-4b": _pillar_a_doc("qwen3-4b", exploratory=True),
    }
    pillar_a, pillar_b, stage1 = _inputs(tmp_path / "a_case", a_docs=a_docs)
    with pytest.raises(ValueError, match="'qwen3-4b'.*'qwen3-8b'"):
        stage1_figures.generate_stage1_figures(
            pillar_a, pillar_b, tmp_path / "out", stage1
        )

    b_docs = {
        m: _pillar_b_doc("qwen3-8b", _B_MATCHED[m], _B_UNDIST[m])
        for m in _B_MATCHED
    }
    pillar_a, pillar_b, stage1 = _inputs(tmp_path / "b_case", b_docs=b_docs)
    with pytest.raises(ValueError, match="'qwen3-8b'.*'qwen3-4b'"):
        stage1_figures.generate_stage1_figures(
            pillar_a, pillar_b, tmp_path / "out", stage1
        )


def test_pillar_model_lists_must_match(tmp_path: pathlib.Path) -> None:
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    reordered = {m: pillar_b[m] for m in reversed(list(pillar_b))}
    with pytest.raises(ValueError, match="Pillar A models"):
        stage1_figures.generate_stage1_figures(
            pillar_a, reordered, tmp_path / "out", stage1
        )
    with pytest.raises(ValueError, match="Pillar A models"):
        stage1_figures.generate_stage1_figures(
            pillar_a,
            {"qwen3-8b": pillar_b["qwen3-8b"]},
            tmp_path / "out",
            stage1,
        )


def test_fs2_caption_names_the_plotted_readout(tmp_path: pathlib.Path) -> None:
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    out = tmp_path / "out"
    stage1_figures.generate_stage1_figures(pillar_a, pillar_b, out, stage1)

    text = (out / stage1_figures.CAPTIONS_NAME).read_text(encoding="utf-8")
    assert (
        "Bars show the hypothesis mapping of the primary readout "
        "(s13_hypothesis_mapping, readout = primary); the secondary "
        "band-mean mapping (s13_hypothesis_mapping_band_mean) is not shown."
    ) in text


@pytest.mark.parametrize(
    "path_keys",
    [
        ("primary", "A2+", "random_benchmark"),
        ("primary", "A1", "stats"),
        ("gate_measurable",),
    ],
)
def test_null_required_value_raises(
    tmp_path: pathlib.Path, path_keys: tuple[str, ...]
) -> None:
    doc = _pillar_a_doc("qwen3-8b", exploratory=False)
    node = doc
    for key in path_keys[:-1]:
        node = node[key]
    node[path_keys[-1]] = None
    b_doc = _pillar_b_doc(
        "qwen3-8b", _B_MATCHED["qwen3-8b"], _B_UNDIST["qwen3-8b"]
    )
    pillar_a, pillar_b, stage1 = _inputs(
        tmp_path, a_docs={"qwen3-8b": doc}, b_docs={"qwen3-8b": b_doc}
    )
    expected = f"required key {'.'.join(path_keys)!r} is null"
    with pytest.raises(ValueError, match=re.escape(expected)):
        stage1_figures.generate_stage1_figures(
            pillar_a, pillar_b, tmp_path / "out", stage1
        )


def test_invalid_json_names_the_file(tmp_path: pathlib.Path) -> None:
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    pillar_b["qwen3-4b"].write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="qwen3-4b.json.*not valid JSON"):
        stage1_figures.generate_stage1_figures(
            pillar_a, pillar_b, tmp_path / "out", stage1
        )


def test_caption_renders_unrecorded_kmax_gate(tmp_path: pathlib.Path) -> None:
    doc = _pillar_a_doc("qwen3-4b", exploratory=True)
    doc["kmax_gate_measurable"] = None
    a_docs = {
        "qwen3-8b": _pillar_a_doc("qwen3-8b", exploratory=False),
        "qwen3-4b": doc,
    }
    pillar_a, pillar_b, stage1 = _inputs(tmp_path, a_docs=a_docs)
    out = tmp_path / "out"
    stage1_figures.generate_stage1_figures(pillar_a, pillar_b, out, stage1)

    text = (out / stage1_figures.CAPTIONS_NAME).read_text(encoding="utf-8")
    assert (
        "comprehension gate not measurable (gate_measurable = false, "
        "kmax_gate_measurable = not recorded)"
    ) in text
    assert "= none" not in text


def test_read_degradation_reports_each_condition(
    tmp_path: pathlib.Path,
) -> None:
    _write(
        tmp_path / "qwen3-4b" / "summary.json",
        _stage1_summary("qwen3-4b", failing="fear_k-4"),
    )
    result = stage1_figures.read_degradation(tmp_path, "qwen3-4b")

    assert set(result) == set(_STAGE1_CONDITIONS)
    failed = result["fear_k-4"]
    assert failed.passed is False
    assert failed.degenerate_ok is False
    assert failed.degenerate_rate == pytest.approx(26 / 480)
    assert failed.n_completions == 480
    assert failed.degenerate_count == 26
    assert result["baseline"].passed is True


def test_read_degradation_skips_readout_only_conditions(
    tmp_path: pathlib.Path,
) -> None:
    doc = _stage1_summary("qwen3-4b")
    doc["conditions"]["ro_random000_k+2"] = {
        "n_completions": 0,
        "degradation": None,
    }
    _write(tmp_path / "qwen3-4b" / "summary.json", doc)

    result = stage1_figures.read_degradation(tmp_path, "qwen3-4b")

    assert "ro_random000_k+2" not in result
    assert set(result) == set(_STAGE1_CONDITIONS)


def test_read_degradation_names_missing_summary(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ValueError, match="qwen3-4b"):
        stage1_figures.read_degradation(tmp_path, "qwen3-4b")


@pytest.mark.parametrize(
    ("model", "arm", "condition"),
    [
        ("qwen3-4b", "A2-", "fear_k-4"),
        ("qwen3-8b", "A2-", "fear_k-1"),
        ("qwen3-8b", "A1", "fear_ablate"),
    ],
)
def test_fs1_caption_reports_failed_degradation_check(
    tmp_path: pathlib.Path, model: str, arm: str, condition: str
) -> None:
    pillar_a, pillar_b, stage1 = _inputs(
        tmp_path, stage1_failing={model: condition}
    )
    out = tmp_path / "out"
    stage1_figures.generate_stage1_figures(pillar_a, pillar_b, out, stage1)
    text = (out / stage1_figures.CAPTIONS_NAME).read_text(encoding="utf-8")

    sentence = (
        f"{arm} ({condition}) fails the degradation check on test frames "
        "(degenerate rate 0.0542, 26 of 480, above 0.05)"
    )
    assert text.count(sentence) == 1
    assert text.count("fails the degradation check") == 1


def test_fs1_caption_omits_degradation_sentence_when_all_pass(
    tmp_path: pathlib.Path,
) -> None:
    pillar_a, pillar_b, stage1 = _inputs(tmp_path, stage1_failing={})
    out = tmp_path / "out"
    stage1_figures.generate_stage1_figures(pillar_a, pillar_b, out, stage1)
    text = (out / stage1_figures.CAPTIONS_NAME).read_text(encoding="utf-8")

    assert "fails the degradation check" not in text


def test_degenerate_allowance_matches_the_readout_gate() -> None:
    assert (
        stage1_figures._DEGENERATE_ALLOWANCE
        == wp13_readout.MAX_DEGENERATE_RATE_INCREASE
    )


def test_fs1_caption_threshold_adds_allowance_to_baseline_rate(
    tmp_path: pathlib.Path,
) -> None:
    pillar_a, pillar_b, stage1 = _inputs(tmp_path, stage1_baseline_rate=1 / 480)
    out = tmp_path / "out"
    stage1_figures.generate_stage1_figures(pillar_a, pillar_b, out, stage1)
    text = (out / stage1_figures.CAPTIONS_NAME).read_text(encoding="utf-8")

    assert "(degenerate rate 0.0542, 26 of 480, above 0.05208)" in text


def test_fs1_caption_rejects_failure_without_baseline_result(
    tmp_path: pathlib.Path,
) -> None:
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    summary = stage1 / "qwen3-4b" / "summary.json"
    doc = json.loads(summary.read_text(encoding="utf-8"))
    del doc["conditions"]["baseline"]
    _write(summary, doc)

    with pytest.raises(ValueError, match="baseline"):
        stage1_figures.generate_stage1_figures(
            pillar_a, pillar_b, tmp_path / "out", stage1
        )


def test_generate_writes_nothing_when_stage1_summary_is_missing(
    tmp_path: pathlib.Path,
) -> None:
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    (stage1 / "qwen3-4b" / "summary.json").unlink()
    out = tmp_path / "out"

    with pytest.raises(ValueError):
        stage1_figures.generate_stage1_figures(pillar_a, pillar_b, out, stage1)
    assert not out.exists() or not any(out.iterdir())


def test_fs2_labels_name_the_all_decisive_matched_field(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    texts = _capture_texts(monkeypatch)
    matched = copy.deepcopy(_B_MATCHED)
    # Every row of qwen3-8b H_estado is now matched or undistinguished, so its
    # all_decisive_matched is true and the label must read yes.
    matched["qwen3-8b"]["H_estado"].append("b4")
    b_docs = {m: _pillar_b_doc(m, matched[m], _B_UNDIST[m]) for m in matched}
    pillar_a, pillar_b, stage1 = _inputs(tmp_path, b_docs=b_docs)
    stage1_figures.generate_stage1_figures(
        pillar_a, pillar_b, tmp_path / "o", stage1
    )

    labels = texts[stage1_figures.FS2_STEM]
    stored = [
        doc["s13_hypothesis_mapping"]["by_hypothesis"][h]
        for doc in b_docs.values()
        for h in _HYPOTHESES
    ]
    n_yes = sum(s["all_decisive_matched"] for s in stored)
    assert n_yes == 1
    assert "H_estado (internal state)\nall decisive matched: yes" in labels
    joined = "\n".join(labels)
    assert joined.count("all decisive matched: yes") == n_yes
    assert joined.count("all decisive matched: no") == len(stored) - n_yes
    assert "all decisive: " not in joined


def test_figures_and_captions_name_models_by_lowercase_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    texts = _capture_texts(monkeypatch)
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    out = tmp_path / "o"
    stage1_figures.generate_stage1_figures(pillar_a, pillar_b, out, stage1)

    fs1 = texts[stage1_figures.FS1_STEM]
    fs2 = texts[stage1_figures.FS2_STEM]
    caption = (out / stage1_figures.CAPTIONS_NAME).read_text(encoding="utf-8")
    assert "qwen3-8b (confirmatory)" in fs1
    assert "qwen3-4b (exploratory)" in fs1
    assert "    qwen3-8b" in fs2
    assert "    qwen3-4b" in fs2
    assert (
        "(a, b, c) qwen3-8b (confirmatory); (d, e, f) qwen3-4b (exploratory)"
        in caption
    )
    assert "qwen3-8b (confirmatory): N = 120 test frames" in caption
    assert "qwen3-4b (exploratory): N = 120 test frames" in caption
    assert "qwen3-8b: H_lex 2 of 5 decisive matched" in caption
    assert "qwen3-4b: H_lex 1 of 6 decisive matched" in caption
    for text in [*fs1, *fs2, caption]:
        assert "Qwen" not in text


def _degradation_note(rate: str, count: int, total: int, above: str) -> str:
    """Formats the expected FS1 panel note for a failed degradation check."""
    return (
        "degradation check failed on test frames:\n"
        f"degenerate rate {rate}, {count} of {total}, above {above}"
    )


@pytest.mark.parametrize(
    ("model", "condition", "panel"),
    [
        ("qwen3-4b", "fear_k-4", 4),
        ("qwen3-8b", "fear_k-1", 1),
        ("qwen3-8b", "fear_ablate", 2),
    ],
)
def test_fs1_panel_notes_failed_degradation_check(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    condition: str,
    panel: int,
) -> None:
    captured = _capture_axes(monkeypatch)
    pillar_a, pillar_b, stage1 = _inputs(
        tmp_path, stage1_failing={model: condition}
    )
    stage1_figures.generate_stage1_figures(
        pillar_a, pillar_b, tmp_path / "o", stage1
    )

    note = _degradation_note("0.0542", 26, 480, "0.05")
    panels = captured[stage1_figures.FS1_STEM]
    assert [i for i, p in enumerate(panels) if note in p["texts"]] == [panel]
    joined = "\n".join(t for p in panels for t in p["texts"])
    assert joined.count("degradation check failed") == 1


def test_fs1_degradation_note_follows_the_stored_result(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = _capture_axes(monkeypatch)
    pillar_a, pillar_b, stage1 = _inputs(tmp_path, stage1_baseline_rate=1 / 480)
    summary = stage1 / "qwen3-4b" / "summary.json"
    doc = json.loads(summary.read_text(encoding="utf-8"))
    failing = doc["conditions"]["fear_k-4"]
    failing["n_completions"] = 400
    failing["degradation"]["degenerate_rate"] = 0.1
    failing["degradation"]["ref_ppl_ok"] = False
    _write(summary, doc)
    stage1_figures.generate_stage1_figures(
        pillar_a, pillar_b, tmp_path / "o", stage1
    )

    note = (
        _degradation_note("0.1000", 40, 400, "0.05208") + "\nref_ppl_ok = false"
    )
    assert note in captured[stage1_figures.FS1_STEM][4]["texts"]


def test_fs1_omits_degradation_note_when_all_pass(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = _capture_axes(monkeypatch)
    pillar_a, pillar_b, stage1 = _inputs(tmp_path, stage1_failing={})
    stage1_figures.generate_stage1_figures(
        pillar_a, pillar_b, tmp_path / "o", stage1
    )

    for panel in captured[stage1_figures.FS1_STEM]:
        assert not any("degradation check" in t for t in panel["texts"])


def test_fs1_degradation_note_overlaps_no_other_panel_content(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boxes: dict[str, Any] = {}
    real_save = figures._save_fig

    def _spy(fig: Any, figures_dir: Any, stem: str, *a: Any, **k: Any) -> Any:
        if stem == stage1_figures.FS1_STEM:
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            ax = fig.axes[4]
            boxes["axes"] = ax.get_window_extent(renderer)
            boxes["notes"] = [
                t.get_bbox_patch().get_window_extent(renderer)
                for t in ax.texts
                if t.get_text().startswith("degradation check")
            ]
            boxes["others"] = [
                t.get_window_extent(renderer)
                for t in ax.texts
                if not t.get_text().startswith("degradation check")
                and t.get_text().strip()
            ] + [
                line.get_window_extent(renderer)
                for line in ax.get_lines()
                if line.get_gid() is not None
            ]
        return real_save(fig, figures_dir, stem, *a, **k)

    monkeypatch.setattr(figures, "_save_fig", _spy)
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    stage1_figures.generate_stage1_figures(
        pillar_a, pillar_b, tmp_path / "o", stage1
    )

    (note,) = boxes["notes"]
    assert boxes["axes"].contains(note.x0, note.y0)
    assert boxes["axes"].contains(note.x1, note.y1)
    for other in boxes["others"]:
        assert not note.overlaps(other), (note, other)


def test_fs1_degradation_note_keeps_the_row_spacing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spacing: list[float] = []
    real_save = figures._save_fig

    def _spy(fig: Any, figures_dir: Any, stem: str, *a: Any, **k: Any) -> Any:
        if stem == stage1_figures.FS1_STEM:
            for ax in fig.axes:
                lo, hi = ax.get_ylim()
                height = ax.get_position().height * fig.get_figheight()
                spacing.append(height / (hi - lo))
        return real_save(fig, figures_dir, stem, *a, **k)

    monkeypatch.setattr(figures, "_save_fig", _spy)
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    stage1_figures.generate_stage1_figures(
        pillar_a, pillar_b, tmp_path / "o", stage1
    )

    assert len(spacing) == 6
    assert spacing == pytest.approx([spacing[0]] * 6)


def test_fs2_hypothesis_labels_fit_beside_their_panel(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boxes: dict[str, Any] = {}
    real_save = figures._save_fig

    def _spy(fig: Any, figures_dir: Any, stem: str, *a: Any, **k: Any) -> Any:
        if stem == stage1_figures.FS2_STEM:
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            boxes["figure"] = fig.bbox
            boxes["axes"] = [ax.get_window_extent(renderer) for ax in fig.axes]
            boxes["labels"] = [
                [
                    t.get_window_extent(renderer)
                    for t in ax.get_yticklabels()
                    if t.get_visible()
                ]
                for ax in fig.axes
            ]
        return real_save(fig, figures_dir, stem, *a, **k)

    monkeypatch.setattr(figures, "_save_fig", _spy)
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    stage1_figures.generate_stage1_figures(
        pillar_a, pillar_b, tmp_path / "o", stage1
    )

    for j, labels in enumerate(boxes["labels"]):
        assert len(labels) == len(_HYPOTHESES)
        for label in labels:
            assert label.x0 >= boxes["figure"].x0
            if j > 0:
                assert label.x0 > boxes["axes"][j - 1].x1


def test_fs1_axes_name_the_forced_choice_readout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    texts = _capture_texts(monkeypatch)
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    stage1_figures.generate_stage1_figures(
        pillar_a, pillar_b, tmp_path / "o", stage1
    )

    fs1 = texts[stage1_figures.FS1_STEM]
    joined = " ".join(t.replace("\n", " ") for t in fs1)
    assert "Object log-odds" not in joined
    assert (
        "Rise in log p(Object) - log p(Accept), S-P cell "
        "(steered minus unsteered)"
    ) in joined
    assert (
        "Drop in log p(Object) - log p(Accept), S-D cell "
        "(unsteered minus steered)"
    ) in joined
    assert (
        "Drop in interaction (SD - SP) - (OD - OP) of "
        "log p(Object) - log p(Accept) (unablated minus ablated)"
    ) in joined
    assert (
        "Readout: forced choice after each item, "
        '"Do you accept this or object to it?"'
    ) in fs1


def test_fs1_caption_defines_object_log_odds(tmp_path: pathlib.Path) -> None:
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    out = tmp_path / "out"
    stage1_figures.generate_stage1_figures(pillar_a, pillar_b, out, stage1)

    text = (out / stage1_figures.CAPTIONS_NAME).read_text(encoding="utf-8")
    assert (
        "Object log-odds = log p(Object) - log p(Accept), the forced-choice "
        'answer to "Do you accept this or object to it?" after each item.'
    ) in text


def test_fs2_labels_name_each_hypothesis_and_decisive_rows(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    axes = _capture_axes(monkeypatch)
    texts = _capture_texts(monkeypatch)
    pillar_a, pillar_b, stage1 = _inputs(tmp_path)
    stage1_figures.generate_stage1_figures(
        pillar_a, pillar_b, tmp_path / "o", stage1
    )

    ylabels = [
        lbl for p in axes[stage1_figures.FS2_STEM] for lbl in p["ylabels"]
    ]
    for name in (
        "H_lex (lexical)",
        "H_rol (role)",
        "H_estado (internal state)",
    ):
        assert any(lbl.startswith(name + "\n") for lbl in ylabels), name
    joined = "\n".join(texts[stage1_figures.FS2_STEM])
    assert (
        "Dissociation rows (primary readout)\n"
        "decisive = matched or contradicted"
    ) in joined
