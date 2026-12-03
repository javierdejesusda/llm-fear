"""Stage 1 manuscript figures for WP13 Pillar A and WP15 Pillar B.

Draws two vector PDF figures with companion CSVs from the per-model Stage 1
analysis JSON files, in the style of the WP2 figure suite:

- FS1 (190 mm): Pillar A interventions on the fear direction per model (A2+
  steer up, A2- steer down, A1 ablate) against the pre-specified random
  benchmarks and the emotion control directions.
- FS2 (140 mm): Pillar B dissociation rows per hypothesis (``H_lex``,
  ``H_rol``, ``H_estado``) matched out of the decisive rows.

A ``stage1_figure_captions.md`` file describes each panel. Every value comes
from the analysis JSON files, in their stored units.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import re
from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from llm_fear import figures

FS1_STEM = "FS1_pillar_a_interventions"
FS2_STEM = "FS2_pillar_b_dissociation"
CAPTIONS_NAME = "stage1_figure_captions.md"
DEFAULT_MODELS: tuple[str, ...] = ("qwen3-8b", "qwen3-4b")
DEFAULT_STAGE1_DIR = pathlib.Path("data/wp13/stage1")
# Mirrors wp13_readout.MAX_DEGENERATE_RATE_INCREASE, which the stored
# degenerate_ok flag adds to the baseline rate. Not imported, because that
# module loads torch; a test keeps the two equal.
_DEGENERATE_ALLOWANCE = 0.05

_A_TESTS: tuple[str, ...] = ("A2+", "A2-", "A1")
_A_TITLES: dict[str, str] = {
    "A2+": "A2+ steer up",
    "A2-": "A2- steer down",
    "A1": "A1 ablate",
}
_A_XLABELS: dict[str, str] = {
    "A2+": "Rise in Object log-odds, S-P cell\n(steered minus unsteered)",
    "A2-": "Drop in Object log-odds, S-D cell\n(unsteered minus steered)",
    "A1": "Drop in interaction (SD - SP) - (OD - OP),\n"
    "Object log-odds (unablated minus ablated)",
}
_A_BENCH_KINDS: dict[str, tuple[str, ...]] = {
    "A2+": ("norm_matched", "kl_matched"),
    "A2-": ("norm_matched", "kl_matched"),
    "A1": ("variance_matched",),
}
_BENCH_STATS: tuple[str, ...] = ("median", "p95", "max")
_CONTROL_ROWS: tuple[str, ...] = (
    "anger",
    "anger orth",
    "sadness",
    "sadness orth",
    "valence",
    "valence orth",
)
_EMOTION_COLORS: dict[str, str] = {
    "anger": figures.OKABE_ITO[4],
    "sadness": figures.OKABE_ITO[5],
    "valence": figures.OKABE_ITO[3],
}
_EMOTION_SHAPES: dict[str, str] = {"anger": "s", "sadness": "^", "valence": "p"}
_ROW_LABELS: tuple[str, ...] = (
    "fear direction",
    "random, norm- or\nvariance-matched",
    "random, KL-matched",
    *_CONTROL_ROWS,
)
_OBS_COLOR = figures.OKABE_ITO[0]
_BENCH_COLOR = figures.OKABE_ITO[1]
_CONTROL_SUFFIX = re.compile(r"_(k[+-][0-9.]+|ablate)$")

_HYPOTHESES: tuple[str, ...] = ("H_lex", "H_rol", "H_estado")
_OUTCOMES: tuple[str, ...] = (
    "matched",
    "contradicted",
    "undistinguished",
    "not_run",
)
_OUTCOME_STYLE: dict[str, dict[str, Any]] = {
    "matched": {"color": figures.OKABE_ITO[0], "label": "matched"},
    "contradicted": {"color": figures.OKABE_ITO[1], "label": "contradicted"},
    "undistinguished": {"color": "#C9C9C9", "label": "undistinguished"},
    "not_run": {"color": "white", "label": "not run"},
}

_FS1_HEADERS: tuple[str, ...] = (
    "model",
    "reporting_status",
    "test",
    "condition",
    "k",
    "series",
    "label",
    "value",
    "ci95_lo",
    "ci95_hi",
    "n",
    "passed",
)
_FS2_HEADERS: tuple[str, ...] = (
    "model",
    "readout",
    "hypothesis",
    *_OUTCOMES,
    "decisive",
    "total_rows",
    "all_decisive_matched",
    "matched_rows",
)


@dataclasses.dataclass(frozen=True)
class DegradationResult:
    """Stored degradation check of one condition on the test frames.

    Attributes:
        passed: Stored overall degradation verdict.
        ref_ppl_ok: Stored reference-perplexity criterion.
        degenerate_rate: Stored share of degenerate completions.
        degenerate_ok: Stored degenerate-rate criterion.
        empty_ok: Stored empty-completion criterion.
        n_completions: Completions behind ``degenerate_rate``.
    """

    passed: bool
    ref_ppl_ok: bool
    degenerate_rate: float
    degenerate_ok: bool
    empty_ok: bool
    n_completions: int

    @property
    def degenerate_count(self) -> int:
        """Degenerate completions implied by the stored rate."""
        return round(self.degenerate_rate * self.n_completions)


@dataclasses.dataclass(frozen=True)
class _Bench:
    """One random-direction benchmark summary as stored in the JSON."""

    kind: str
    n: int
    stats: dict[str, float]
    passed: bool


@dataclasses.dataclass(frozen=True)
class _ATest:
    """One Pillar A primary test (A1, A2+, or A2-) for one model."""

    test: str
    status: str
    reason: str = ""
    condition: str = ""
    k: float | None = None
    mean: float = 0.0
    ci95_lo: float = 0.0
    ci95_hi: float = 0.0
    n: int = 0
    benches: tuple[_Bench, ...] = ()
    bench_passed: bool = False
    controls: tuple[tuple[str, float], ...] = ()
    controls_passed: bool | None = None
    passed_vs_random: bool = False
    passed_vs_controls: bool = False

    @property
    def not_tested_text(self) -> str:
        """Formats ``not tested (dropped: null_k_max_negative)``."""
        detail = f"{self.status}: {self.reason}" if self.reason else self.status
        return f"not tested ({detail})"

    @property
    def gate_notes(self) -> list[str]:
        """Labels each stored gate with the field definition it reports.

        ``passed_vs_random`` requires the Holm-adjusted test and the random
        benchmark; ``specificity.passed`` is the control comparison alone
        (``None`` when no comparison is stored); ``passed_vs_controls``
        requires both.
        """
        return [
            f"vs random (Holm + benchmark): {_outcome(self.passed_vs_random)}",
            f"control comparisons only: {_outcome(self.controls_passed)}",
            "vs controls (registered gate): "
            + _outcome(self.passed_vs_controls),
        ]


@dataclasses.dataclass(frozen=True)
class _AModel:
    """Pillar A results for one model."""

    model: str
    status: str
    n_test_frames: int
    gate_measurable: bool
    kmax_gate_measurable: bool | None
    reading: str
    tests: dict[str, _ATest]

    @property
    def label(self) -> str:
        """Display name with the stored reporting status."""
        return f"{_display_name(self.model)} ({self.status})"

    @property
    def gate_failing(self) -> bool:
        """Whether the JSON records an unmeasurable comprehension gate."""
        return (not self.gate_measurable) or self.kmax_gate_measurable is False


@dataclasses.dataclass(frozen=True)
class _BHypothesis:
    """Dissociation row counts for one Pillar B hypothesis."""

    hypothesis: str
    rows: dict[str, list[str]]
    all_decisive_matched: bool

    @property
    def decisive(self) -> int:
        """Rows that matched or contradicted the hypothesis prediction."""
        return len(self.rows["matched"]) + len(self.rows["contradicted"])


@dataclasses.dataclass(frozen=True)
class _BModel:
    """Pillar B hypothesis mapping for one model."""

    model: str
    readout: str
    total_rows: int
    hypotheses: tuple[_BHypothesis, ...]


def _display_name(model: str) -> str:
    """Formats a model name for display.

    Args:
        model: Model name such as ``qwen3-8b``.

    Returns:
        The display name, such as ``Qwen3-8B``.
    """
    head, *rest = model.split("-")
    return "-".join([head[:1].upper() + head[1:], *(p.upper() for p in rest)])


def _outcome(value: bool | None) -> str:
    """Formats a stored gate value.

    Args:
        value: Stored pass flag, or ``None`` when the test does not exist.

    Returns:
        ``passed``, ``not passed``, or ``no test``.
    """
    if value is None:
        return "no test"
    return "passed" if value else "not passed"


def _flag(value: bool | None) -> str:
    """Formats a stored boolean for a caption.

    Args:
        value: Stored flag, or ``None`` when the analysis file records none.

    Returns:
        ``true``, ``false``, or ``not recorded``.
    """
    return "not recorded" if value is None else str(value).lower()


def _require(
    doc: Mapping[str, Any],
    keys: Sequence[str],
    source: Any,
    *,
    allow_null: bool = False,
) -> Any:
    """Returns a nested JSON value or raises a clear error naming the key.

    Args:
        doc: Parsed JSON mapping.
        keys: Path of keys from ``doc`` to the required value.
        source: Input file the mapping came from, for the error message.
        allow_null: Whether the final value may be ``null``. Intermediate
            values on the path may never be ``null``.

    Returns:
        The value at ``keys``.

    Raises:
        ValueError: If any key along the path is missing, or its value is
            ``null`` where ``null`` is not allowed.
    """
    node: Any = doc
    for depth, key in enumerate(keys):
        path = ".".join(keys[: depth + 1])
        if not isinstance(node, Mapping) or key not in node:
            raise ValueError(f"{source}: missing required key {path!r}.")
        node = node[key]
        if node is None and not (allow_null and depth == len(keys) - 1):
            raise ValueError(f"{source}: required key {path!r} is null.")
    return node


def _load_json(path: pathlib.Path, what: str) -> dict[str, Any]:
    """Reads one analysis JSON file.

    Args:
        path: JSON file to read.
        what: Input name for the error message, such as ``Pillar A``.

    Returns:
        The parsed JSON mapping.

    Raises:
        ValueError: If the file does not exist or is not valid JSON.
    """
    if not path.is_file():
        raise ValueError(f"Missing {what} analysis file: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: not valid JSON ({exc}).") from exc


def _require_model(doc: Mapping[str, Any], key: str, path: Any) -> str:
    """Returns the model stored in ``doc`` after checking it against ``key``.

    Args:
        doc: Parsed analysis JSON.
        key: Model name the caller mapped to this file.
        path: Input file, for the error message.

    Returns:
        The stored model name.

    Raises:
        ValueError: If the stored model differs from ``key``.
    """
    model = str(_require(doc, ("model",), path))
    if model != key:
        raise ValueError(
            f"{path}: stored model {model!r} does not match its key {key!r}."
        )
    return model


def read_degradation(
    stage1_dir: pathlib.Path, model: str
) -> dict[str, DegradationResult]:
    """Reads the degradation result of every condition of one Stage 1 model.

    Args:
        stage1_dir: Stage 1 directory holding ``<model>/summary.json``.
        model: Model name, such as ``qwen3-4b``.

    Returns:
        Condition name to its stored degradation result. Conditions whose
        ``degradation`` is null (readout-only conditions) are left out.

    Raises:
        ValueError: If the summary is missing or invalid, or a required key
            is missing or null.
    """
    path = stage1_dir / model / "summary.json"
    doc = _load_json(path, f"{model} Stage 1")
    conditions = _require(doc, ("conditions",), path)
    results: dict[str, DegradationResult] = {}
    for name, cond in conditions.items():
        deg = _require(cond, ("degradation",), path, allow_null=True)
        if deg is None:
            # Readout-only conditions never went through generation.
            continue
        results[name] = DegradationResult(
            passed=bool(_require(deg, ("passed",), path)),
            ref_ppl_ok=bool(_require(deg, ("ref_ppl_ok",), path)),
            degenerate_rate=float(_require(deg, ("degenerate_rate",), path)),
            degenerate_ok=bool(_require(deg, ("degenerate_ok",), path)),
            empty_ok=bool(_require(deg, ("empty_ok",), path)),
            n_completions=int(_require(cond, ("n_completions",), path)),
        )
    return results


def _parse_a_test(
    doc: Mapping[str, Any], test: str, source: pathlib.Path
) -> _ATest:
    """Extracts one primary Pillar A test from an analysis JSON.

    Args:
        doc: Parsed Pillar A analysis JSON.
        test: Primary test key, ``A1``, ``A2+``, or ``A2-``.
        source: Input file, for error messages.

    Returns:
        The parsed test. A test whose status is not ``tested`` keeps only
        its status and reason.

    Raises:
        ValueError: If a required key is missing or null.
    """
    base = ("primary", test)

    def req(*keys: str, allow_null: bool = False) -> Any:
        """Returns the value at ``keys`` under this test's primary entry."""
        return _require(doc, (*base, *keys), source, allow_null=allow_null)

    status = str(req("status"))
    if status != "tested":
        return _ATest(
            test=test, status=status, reason=str(req().get("reason", ""))
        )

    spec = req("specificity", allow_null=True)
    controls = (
        ()
        if spec is None
        else tuple(
            (name, float(req("specificity", "controls", name, "control_mean")))
            for name in req("specificity", "controls")
        )
    )
    benches = tuple(
        _Bench(
            kind=kind,
            n=int(req("random_benchmark", kind, "n")),
            stats={
                s: float(req("random_benchmark", kind, s)) for s in _BENCH_STATS
            },
            passed=bool(req("random_benchmark", kind, "passed")),
        )
        for kind in _A_BENCH_KINDS[test]
    )
    return _ATest(
        test=test,
        status=status,
        condition=str(req("condition")),
        k=None if test == "A1" else float(req("k")),
        mean=float(req("stats", "mean")),
        ci95_lo=float(req("stats", "ci95_lo")),
        ci95_hi=float(req("stats", "ci95_hi")),
        n=int(req("stats", "n")),
        benches=benches,
        bench_passed=bool(req("random_benchmark", "passed")),
        controls=controls,
        controls_passed=(
            None if spec is None else bool(req("specificity", "passed"))
        ),
        passed_vs_random=bool(req("passed_vs_random")),
        passed_vs_controls=bool(req("passed_vs_controls")),
    )


def _parse_a_model(key: str, path: pathlib.Path) -> _AModel:
    """Extracts the FS1 inputs from one Pillar A analysis JSON.

    Args:
        key: Model name the caller mapped to ``path``.
        path: Pillar A analysis JSON file.

    Returns:
        The parsed model results.

    Raises:
        ValueError: If the file is missing or invalid, a required key is
            missing or null, or the stored model differs from ``key``.
    """
    doc = _load_json(path, "Pillar A")
    kmax_gate = _require(doc, ("kmax_gate_measurable",), path, allow_null=True)
    return _AModel(
        model=_require_model(doc, key, path),
        status=str(_require(doc, ("reporting_status",), path)),
        n_test_frames=int(_require(doc, ("n_test_frames",), path)),
        gate_measurable=bool(_require(doc, ("gate_measurable",), path)),
        kmax_gate_measurable=None if kmax_gate is None else bool(kmax_gate),
        reading=str(_require(doc, ("reading", "reading"), path)),
        tests={t: _parse_a_test(doc, t, path) for t in _A_TESTS},
    )


def _parse_b_model(key: str, path: pathlib.Path) -> _BModel:
    """Extracts the FS2 inputs from one Pillar B analysis JSON.

    Only the primary hypothesis mapping (``s13_hypothesis_mapping``) is read.

    Args:
        key: Model name the caller mapped to ``path``.
        path: Pillar B analysis JSON file.

    Returns:
        The parsed hypothesis mapping.

    Raises:
        ValueError: If the file is missing or invalid, a required key is
            missing or null, or the stored model differs from ``key``.
    """
    doc = _load_json(path, "Pillar B")
    model = _require_model(doc, key, path)
    base = ("s13_hypothesis_mapping",)
    hyps = []
    for hyp in _HYPOTHESES:
        key = (*base, "by_hypothesis", hyp)
        hyps.append(
            _BHypothesis(
                hypothesis=hyp,
                rows={
                    o: [str(r) for r in _require(doc, (*key, o), path)]
                    for o in _OUTCOMES
                },
                all_decisive_matched=bool(
                    _require(doc, (*key, "all_decisive_matched"), path)
                ),
            )
        )
    return _BModel(
        model=model,
        readout=str(_require(doc, (*base, "readout"), path)),
        total_rows=len(_require(doc, (*base, "rows"), path)),
        hypotheses=tuple(hyps),
    )


def _control_row(name: str) -> str:
    """Maps a control condition to its FS1 row label.

    Args:
        name: Control condition, such as ``anger_orth_k+1``.

    Returns:
        The row label, such as ``anger orth``.
    """
    return _CONTROL_SUFFIX.sub("", name).replace("_", " ")


def _fmt_k(k: float) -> str:
    """Formats a steering coefficient with an explicit sign.

    Args:
        k: Steering coefficient.

    Returns:
        The coefficient as text, such as ``+2`` or ``-4``.
    """
    return f"{k:+g}"


def _fs1_rows(models: Sequence[_AModel]) -> list[list[Any]]:
    """Builds the long-format FS1 CSV rows.

    The rows hold every plotted value and every stored gate the panel notes
    and captions report. A ``null`` gate is written as an empty cell.

    Args:
        models: Parsed Pillar A results in row order.

    Returns:
        One list per CSV row, in ``_FS1_HEADERS`` order.
    """
    rows: list[list[Any]] = []
    for m in models:
        for key in ("gate_measurable", "kmax_gate_measurable"):
            rows.append(
                [m.model, m.status, "all", "", "", "degradation_gate", key]
                + [getattr(m, key), "", "", "", ""]
            )
        for t in m.tests.values():
            head = [m.model, m.status, t.test, t.condition, t.k]
            if t.status != "tested":
                rows.append(
                    [*head, "status", t.status, t.reason, "", "", "", ""]
                )
                continue
            rows.append(
                [*head, "observed", t.condition, t.mean, t.ci95_lo]
                + [t.ci95_hi, t.n, t.passed_vs_random]
            )
            for label, value in (
                ("passed_vs_random", t.passed_vs_random),
                ("passed_vs_controls", t.passed_vs_controls),
                ("specificity.passed", t.controls_passed),
                ("random_benchmark.passed", t.bench_passed),
            ):
                rows.append([*head, "observed", label, value, "", "", "", ""])
            for b in t.benches:
                for stat in _BENCH_STATS:
                    rows.append(
                        [*head, f"random_{b.kind}", stat, b.stats[stat]]
                        + ["", "", b.n, b.passed]
                    )
            for name, value in t.controls:
                rows.append([*head, "control", name, value, "", "", t.n, ""])
    return rows


def _mark(ax: plt.Axes, x: float, y: float, gid: str, **style: Any) -> None:
    """Plots one tagged point marker without a connecting line.

    Args:
        ax: Target axes.
        x: Marker x position.
        y: Marker y position.
        gid: Artist id naming the plotted value, such as ``control:anger_k+1``.
        **style: Extra ``Line2D`` style keywords.
    """
    ax.plot([x], [y], linestyle="none", zorder=3, gid=gid, **style)


def _draw_a_panel(
    ax: plt.Axes, t: _ATest, m: _AModel, *, tag: str, show_labels: bool
) -> None:
    """Draws one FS1 panel: observed effect, random benchmarks, controls.

    Each plotted mark carries a ``gid`` naming the stored value it shows.

    Args:
        ax: Target axes.
        t: Parsed Pillar A test drawn in this panel.
        m: Parsed model the test belongs to, for the degradation-gate note.
        tag: Panel letter.
        show_labels: Whether to draw the row labels on the y axis.

    Raises:
        ValueError: If a control condition has no FS1 row.
    """
    n_rows = len(_ROW_LABELS)
    ypos = {label: n_rows - 1 - i for i, label in enumerate(_ROW_LABELS)}
    title = _A_TITLES[t.test]
    if t.k is not None:
        title = f"{title} (k = {_fmt_k(t.k)})"
    figures._set_panel_title(ax, tag, title)
    ax.set_ylim(-2.6, n_rows - 0.3)
    ax.set_yticks([ypos[label] for label in _ROW_LABELS])
    ax.set_yticklabels(_ROW_LABELS if show_labels else [])
    ax.tick_params(axis="y", length=0)
    figures._add_subtle_grid(ax, axis="x")
    if t.status != "tested":
        ax.text(
            0.5,
            0.5,
            t.not_tested_text,
            transform=ax.transAxes,
            ha="center",
            va="center",
            color=figures._MUTED_TEXT,
        )
        ax.set_xticks([])
        return

    ax.axvline(0.0, color=figures._REF_COLOR, linewidth=0.6, linestyle="--")
    y_obs = ypos["fear direction"]
    observed = ax.errorbar(
        [t.mean],
        [y_obs],
        xerr=figures._asym_err(t.mean, t.ci95_lo, t.ci95_hi),
        fmt="o",
        color=_OBS_COLOR,
        markersize=4.2,
        elinewidth=0.9,
        capsize=1.8,
        zorder=4,
    )
    observed.lines[0].set_gid("fear_mean")
    observed.lines[2][0].set_gid("fear_ci")
    xs = [t.mean, t.ci95_lo, t.ci95_hi, 0.0]
    for b in t.benches:
        gid = f"random_{b.kind}"
        if b.kind == "kl_matched":
            y = ypos["random, KL-matched"]
            _mark(
                ax,
                b.stats["max"],
                y,
                f"{gid}:max",
                marker="D",
                markersize=3.8,
                markerfacecolor="white",
                markeredgecolor=_BENCH_COLOR,
                markeredgewidth=0.9,
            )
            ax.annotate(
                "max",
                (b.stats["max"], y),
                xytext=(0, 4.5),
                textcoords="offset points",
                ha="center",
                fontsize=5.4,
                color=_BENCH_COLOR,
            )
        else:
            y = ypos["random, norm- or\nvariance-matched"]
            _mark(
                ax,
                b.stats["max"],
                y,
                f"{gid}:max",
                marker="o",
                markersize=3.6,
                markerfacecolor="white",
                markeredgecolor=figures._SPINE_COLOR,
                markeredgewidth=0.8,
            )
            _mark(
                ax,
                b.stats["p95"],
                y,
                f"{gid}:p95",
                marker="|",
                markersize=9.0,
                markeredgewidth=1.6,
                color=_BENCH_COLOR,
            )
            ax.annotate(
                "95th pct",
                (b.stats["p95"], y),
                xytext=(0, 5.5),
                textcoords="offset points",
                ha="center",
                fontsize=5.4,
                color=_BENCH_COLOR,
            )
        _mark(
            ax,
            b.stats["median"],
            y,
            f"{gid}:median",
            marker="|",
            markersize=5.0,
            markeredgewidth=0.9,
            color=figures._REF_COLOR,
        )
        xs.extend(b.stats.values())
    for name, value in t.controls:
        row = _control_row(name)
        if row not in ypos:
            raise ValueError(f"Unexpected control direction {name!r}.")
        emotion = row.split()[0]
        orth = row.endswith("orth")
        _mark(
            ax,
            value,
            ypos[row],
            f"control:{name}",
            marker=_EMOTION_SHAPES[emotion],
            markersize=3.6,
            markerfacecolor="white" if orth else _EMOTION_COLORS[emotion],
            markeredgecolor=_EMOTION_COLORS[emotion],
            markeredgewidth=0.9,
        )
        xs.append(value)
    lo, hi = min(xs), max(xs)
    pad = 0.08 * (hi - lo) if hi > lo else 1.0
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_xlabel(_A_XLABELS[t.test], fontsize=6.3, labelpad=2.0)

    lines = t.gate_notes
    if m.gate_failing:
        lines.append("comprehension gate not measurable")
    ax.text(
        0.98,
        0.03,
        "\n".join(lines),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.4,
        color=figures._INK,
        bbox=figures._PANEL_NOTE_BBOX,
        zorder=6,
    )


def _fs1_legend_handles() -> list[Any]:
    """Builds the shared FS1 legend handles.

    Returns:
        Proxy artists for the observed effect, random summaries, and the
        raw and orthogonalized controls.
    """
    return [
        mlines.Line2D(
            [],
            [],
            marker="o",
            color=_OBS_COLOR,
            markersize=4.0,
            label="fear direction, mean and 95% CI",
        ),
        mlines.Line2D(
            [],
            [],
            marker="|",
            color=figures._REF_COLOR,
            linestyle="none",
            markersize=5.0,
            label="random median",
        ),
        mlines.Line2D(
            [],
            [],
            marker="|",
            color=_BENCH_COLOR,
            linestyle="none",
            markersize=8.0,
            markeredgewidth=1.6,
            label="random 95th percentile",
        ),
        mlines.Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=3.6,
            markerfacecolor="white",
            markeredgecolor=figures._SPINE_COLOR,
            label="random maximum",
        ),
        mlines.Line2D(
            [],
            [],
            marker="D",
            linestyle="none",
            markersize=3.6,
            markerfacecolor="white",
            markeredgecolor=_BENCH_COLOR,
            label="KL-matched maximum",
        ),
        mlines.Line2D(
            [],
            [],
            marker="s",
            linestyle="none",
            markersize=3.6,
            color=figures._SPINE_COLOR,
            label="control, raw",
        ),
        mlines.Line2D(
            [],
            [],
            marker="s",
            linestyle="none",
            markersize=3.6,
            markerfacecolor="white",
            markeredgecolor=figures._SPINE_COLOR,
            label="control, orthogonalized",
        ),
    ]


def _plot_fs1(
    models: Sequence[_AModel], out_dir: pathlib.Path, *, png_preview: bool
) -> pathlib.Path:
    """Draws FS1 and writes its PDF and CSV.

    Args:
        models: Parsed Pillar A models in row order.
        out_dir: Output directory.
        png_preview: Whether to also write a PNG preview.

    Returns:
        Path of the FS1 PDF.
    """
    figures._apply_pub_style()
    n = len(models)
    height_mm = 26.0 + 70.0 * n
    fig, axes = plt.subplots(
        n,
        len(_A_TESTS),
        figsize=(
            figures.WIDTH_MM_DOUBLE * figures._MM_TO_IN,
            height_mm * figures._MM_TO_IN,
        ),
        squeeze=False,
    )
    bottom = 22.0 / height_mm
    fig.subplots_adjust(
        left=0.135,
        right=0.985,
        top=1.0 - 11.0 / height_mm,
        bottom=bottom,
        wspace=0.12,
        hspace=0.62,
    )
    tags = "abcdefghijklmnopqrstuvwxyz"
    for i, m in enumerate(models):
        for j, test in enumerate(_A_TESTS):
            _draw_a_panel(
                axes[i][j],
                m.tests[test],
                m,
                tag=tags[i * len(_A_TESTS) + j],
                show_labels=j == 0,
            )
        top = axes[i][0].get_position().y1
        fig.text(
            0.01,
            top + 7.0 / height_mm,
            m.label,
            fontsize=7.4,
            fontweight="bold",
            color=figures._INK,
            ha="left",
            va="bottom",
        )
    fig.legend(
        handles=_fs1_legend_handles(),
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.0),
        handletextpad=0.4,
        columnspacing=1.2,
    )
    return figures._save_fig(
        fig,
        out_dir,
        FS1_STEM,
        _FS1_HEADERS,
        _fs1_rows(models),
        save_png=png_preview,
    )


def _fs2_rows(models: Sequence[_BModel]) -> list[list[Any]]:
    """Builds the FS2 CSV rows, one per model and hypothesis.

    Args:
        models: Parsed Pillar B models in panel order.

    Returns:
        One list per CSV row, in ``_FS2_HEADERS`` order.
    """
    return [
        [m.model, m.readout, h.hypothesis]
        + [len(h.rows[o]) for o in _OUTCOMES]
        + [h.decisive, m.total_rows, h.all_decisive_matched]
        + [";".join(h.rows["matched"])]
        for m in models
        for h in m.hypotheses
    ]


def _count_text(h: _BHypothesis, total_rows: int) -> str:
    """Formats the matched and decisive row counts of one hypothesis.

    Args:
        h: Parsed hypothesis row counts.
        total_rows: Number of dissociation rows in the mapping.

    Returns:
        Text such as ``2 of 5 decisive matched (7 rows)``.
    """
    return (
        f"{len(h.rows['matched'])} of {h.decisive} decisive matched "
        f"({total_rows} rows)"
    )


def _plot_fs2(
    models: Sequence[_BModel], out_dir: pathlib.Path, *, png_preview: bool
) -> pathlib.Path:
    """Draws FS2 and writes its PDF and CSV.

    Args:
        models: Parsed Pillar B models in panel order.
        out_dir: Output directory.
        png_preview: Whether to also write a PNG preview.

    Returns:
        Path of the FS2 PDF.
    """
    figures._apply_pub_style()
    height_mm = 62.0
    fig, axes = plt.subplots(
        1,
        len(models),
        figsize=(
            figures.WIDTH_MM_MID * figures._MM_TO_IN,
            height_mm * figures._MM_TO_IN,
        ),
        squeeze=False,
        sharex=True,
    )
    fig.subplots_adjust(
        left=0.16, right=0.98, top=0.86, bottom=0.27, wspace=0.55
    )
    n_hyp = len(_HYPOTHESES)
    for j, m in enumerate(models):
        ax = axes[0][j]
        figures._set_panel_title(ax, "abcdefgh"[j], _display_name(m.model))
        for i, h in enumerate(m.hypotheses):
            y = n_hyp - 1 - i
            left = 0.0
            for outcome in _OUTCOMES:
                count = len(h.rows[outcome])
                if count == 0:
                    continue
                style = _OUTCOME_STYLE[outcome]
                ax.barh(
                    y,
                    count,
                    left=left,
                    height=0.46,
                    color=style["color"],
                    edgecolor=figures._SPINE_COLOR,
                    linewidth=0.5,
                )
                dark = outcome in ("matched", "contradicted")
                ax.text(
                    left + count / 2.0,
                    y,
                    str(count),
                    ha="center",
                    va="center",
                    fontsize=6.0,
                    color="white" if dark else figures._INK,
                )
                left += count
            ax.text(
                0.0,
                y + 0.3,
                _count_text(h, m.total_rows),
                ha="left",
                va="bottom",
                fontsize=5.8,
                color=figures._INK,
            )
        ax.set_yticks(range(n_hyp))
        ax.set_yticklabels(
            [
                f"{h.hypothesis}\nall decisive: "
                + ("yes" if h.all_decisive_matched else "no")
                for h in reversed(m.hypotheses)
            ]
        )
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.5, n_hyp - 0.1)
        ax.set_xlim(0.0, max(mm.total_rows for mm in models))
        ax.set_xlabel(f"Dissociation rows ({m.readout} readout)")
        figures._add_subtle_grid(ax, axis="x")
    handles = [
        mpatches.Patch(
            facecolor=_OUTCOME_STYLE[o]["color"],
            edgecolor=figures._SPINE_COLOR,
            linewidth=0.5,
            label=_OUTCOME_STYLE[o]["label"],
        )
        for o in _OUTCOMES
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        bbox_to_anchor=(0.5, 0.0),
    )
    return figures._save_fig(
        fig,
        out_dir,
        FS2_STEM,
        _FS2_HEADERS,
        _fs2_rows(models),
        save_png=png_preview,
    )


def _bench_counts(m: _AModel, kind: str) -> str:
    """Formats the stored random-set sizes for one benchmark kind.

    Args:
        m: Parsed Pillar A model.
        kind: Benchmark kind, such as ``norm_matched``.

    Returns:
        The distinct sizes joined by ``and``, or ``none``.
    """
    sizes = sorted(
        {b.n for t in m.tests.values() for b in t.benches if b.kind == kind}
    )
    return " and ".join(str(s) for s in sizes) if sizes else "none"


def _degradation_sentence(
    arm: str, condition: str, result: DegradationResult, threshold: float
) -> str:
    """Describes a failed degradation check from the stored flags.

    Args:
        arm: Test arm that uses the condition, such as ``A2-``.
        condition: Condition name, such as ``fear_k-4``.
        result: Stored degradation result of the condition.
        threshold: Highest degenerate rate the check allows: the baseline
            rate plus the allowed increase.

    Returns:
        A sentence naming each failed criterion with its stored value.
    """
    details = []
    if not result.degenerate_ok:
        details.append(
            f"degenerate rate {result.degenerate_rate:.4f}, "
            f"{result.degenerate_count} of {result.n_completions}, "
            f"above {threshold:.4g}"
        )
    if not result.ref_ppl_ok:
        details.append("ref_ppl_ok = false")
    if not result.empty_ok:
        details.append("empty_ok = false")
    if not details:
        details.append("passed = false")
    return (
        f"{arm} ({condition}) fails the degradation check on test frames "
        f"({'; '.join(details)})"
    )


def _fs1_model_sentence(
    m: _AModel, degradation: Mapping[str, DegradationResult]
) -> str:
    """Describes one FS1 row from the stored values.

    Args:
        m: Parsed Pillar A model.
        degradation: Stored degradation results of the model, by condition.

    Returns:
        One caption sentence for the model's row.

    Raises:
        ValueError: If a tested condition has no stored degradation result.
    """
    parts = [f"N = {m.n_test_frames} test frames"]
    ks = [
        f"{t.test} at k = {_fmt_k(t.k)}"
        for t in m.tests.values()
        if t.k is not None
    ]
    if ks:
        parts.append("; ".join(ks))
    for t in m.tests.values():
        tested = t.status == "tested"
        outcome = ", ".join(t.gate_notes) if tested else t.not_tested_text
        parts.append(f"{t.test} {outcome}")
    parts.append(
        f"norm-matched random directions (n = "
        f"{_bench_counts(m, 'norm_matched')}), KL-matched random directions "
        f"(n = {_bench_counts(m, 'kl_matched')}), variance-matched random "
        f"ablations (n = {_bench_counts(m, 'variance_matched')})"
    )
    if m.gate_failing:
        parts.append(
            "comprehension gate not measurable (gate_measurable = "
            f"{_flag(m.gate_measurable)}, kmax_gate_measurable = "
            f"{_flag(m.kmax_gate_measurable)})"
        )
    failed = []
    for t in m.tests.values():
        if t.status != "tested":
            continue
        if t.condition not in degradation:
            raise ValueError(
                f"{m.model}: no degradation result for condition "
                f"{t.condition!r}."
            )
        if not degradation[t.condition].passed:
            failed.append(t)
    if failed:
        if "baseline" not in degradation:
            raise ValueError(
                f"{m.model}: no degradation result for the baseline "
                "condition, needed for the degenerate-rate threshold."
            )
        threshold = (
            degradation["baseline"].degenerate_rate + _DEGENERATE_ALLOWANCE
        )
        parts.extend(
            _degradation_sentence(
                t.test, t.condition, degradation[t.condition], threshold
            )
            for t in failed
        )
    a1 = m.tests["A1"]
    if a1.status == "tested":
        verb = "exceeded" if a1.bench_passed else "did not exceed"
        parts.append(
            f"A1: the effect {verb} the pre-specified random-ablation benchmark"
        )
    parts.append(f'registered reading: "{m.reading}"')
    return f"{m.label}: " + "; ".join(parts) + "."


def _fs2_model_sentence(m: _BModel) -> str:
    """Describes one FS2 panel from the stored counts.

    Args:
        m: Parsed Pillar B model.

    Returns:
        One caption sentence for the model's panel.
    """
    parts = [
        f"{h.hypothesis} {_count_text(h, m.total_rows)}, "
        f"all_decisive_matched = {str(h.all_decisive_matched).lower()}"
        for h in m.hypotheses
    ]
    return f"{_display_name(m.model)}: " + "; ".join(parts) + "."


def _captions_text(
    a_models: Sequence[_AModel],
    b_models: Sequence[_BModel],
    degradation: Mapping[str, Mapping[str, DegradationResult]],
) -> str:
    """Builds the factual captions for FS1 and FS2.

    Args:
        a_models: Parsed Pillar A models in FS1 row order.
        b_models: Parsed Pillar B models in FS2 panel order.
        degradation: Stored degradation results by model, then condition.

    Returns:
        The Markdown captions file content.
    """
    tags = "abcdefghijklmnopqrstuvwxyz"
    row_tags = "; ".join(
        f"({', '.join(tags[3 * i : 3 * i + 3])}) {m.label}"
        for i, m in enumerate(a_models)
    )
    readouts = ", ".join(dict.fromkeys(m.readout for m in b_models))
    fs1 = (
        f"- **FS1 ({FS1_STEM}.pdf, 190 mm):** Pillar A interventions on the "
        "fear direction (w_fear), one row per model with the reporting "
        f"status stored in its analysis file: {row_tags}. Columns: A2+ "
        "steer up at +k_max, plotted value = rise in Object log-odds in the "
        "S-P cell (steered minus unsteered); A2- steer down at -k_max, "
        "plotted value = drop in Object log-odds in the S-D cell (unsteered "
        "minus steered); A1 ablate, plotted value = drop in the cell "
        "interaction (SD - SP) - (OD - OP) in Object log-odds (unablated "
        "minus ablated). Each direction's effect is a mean over the test "
        "frames, in the units stored in the analysis file; the random rows "
        "summarize those per-direction means across the random directions. "
        "Filled blue circle with bar: observed fear-direction mean with its "
        "95% CI. Random row: median (short gray tick), 95th percentile (tall "
        "vermilion tick, labelled 95th pct) and maximum (open circle) of the "
        "norm-matched random directions for A2+ and A2-, and of the "
        "variance-matched random ablations for A1; the per-direction values "
        "are not stored in the analysis files, so only these summaries are "
        "drawn. KL row: median (gray tick) and maximum (open vermilion "
        "diamond) of the KL-matched random directions. Labelled rows: mean "
        "effect of each emotion control direction (anger square, sadness "
        "triangle, valence pentagon) at the same intervention, filled for "
        "the raw direction and open for the direction orthogonalized to "
        'w_fear. Dashed line: zero. Panel notes: "vs random (Holm + '
        'benchmark)" is passed only when the Holm-adjusted sign-flip test '
        "and the pre-specified random benchmark both passed "
        "(passed_vs_random); for A2+ and A2- the benchmark requires the "
        "mean effect to exceed both the 95th percentile of the norm-matched "
        "random directions and the maximum of the KL-matched random "
        "directions, and for A1 the 95th percentile of the variance-matched "
        'random ablations; "control comparisons only" is the comparison '
        "against the emotion control directions alone (specificity.passed; "
        '"no test" when the analysis file stores none) and is not the '
        'registered control gate; "vs controls (registered gate)" is the '
        "registered test against controls, passed only when both of those "
        'passed (passed_vs_controls); "comprehension gate not measurable" '
        "marks a model whose comprehension gate (criterion d of the "
        "degradation gate) is not measurable, so criterion (d) is not "
        "applied. "
        + " ".join(
            _fs1_model_sentence(m, degradation[m.model]) for m in a_models
        )
    )
    fs2 = (
        f"- **FS2 ({FS2_STEM}.pdf, 140 mm):** Pillar B dissociation rows for "
        "each hypothesis (H_lex, H_rol, H_estado) and model, from the "
        "stored hypothesis mapping. Bars show the hypothesis mapping of the "
        f"{readouts} readout (s13_hypothesis_mapping, readout = {readouts}); "
        "the secondary band-mean mapping (s13_hypothesis_mapping_band_mean) "
        "is not shown. Each bar splits all dissociation rows into rows whose "
        "observed outcome matched the hypothesis prediction (blue), "
        "contradicted it (vermilion), did not distinguish (gray), or were "
        "not run (white); the numbers inside give the row counts. A row is "
        "decisive when it matched or contradicted. Text above each bar: "
        "matched rows out of decisive rows, with the total number of rows. "
        "The label under each hypothesis gives all_decisive_matched as "
        "stored (yes only when at least one row is decisive and none "
        "contradicts). "
        + " ".join(_fs2_model_sentence(m) for m in b_models)
        + " Pillar B stimuli: Screened, not validated by people."
    )
    return "# Stage 1 figure captions\n\n" + fs1 + "\n\n" + fs2 + "\n"


def generate_stage1_figures(
    pillar_a: Mapping[str, pathlib.Path],
    pillar_b: Mapping[str, pathlib.Path],
    out_dir: pathlib.Path,
    stage1_dir: pathlib.Path,
    *,
    png_preview: bool = False,
) -> list[pathlib.Path]:
    """Draws FS1 and FS2 with companion CSVs and writes their captions.

    Args:
        pillar_a: Model name to Pillar A analysis JSON path, in row order.
        pillar_b: Model name to Pillar B analysis JSON path, in panel order.
            Its models must equal those of ``pillar_a``, in the same order.
        out_dir: Directory for the PDFs, CSVs, and captions file.
        stage1_dir: Stage 1 directory holding ``<model>/summary.json``, read
            for the degradation results of each Pillar A model.
        png_preview: Whether to also write PNG previews of each figure.

    Returns:
        Paths of the FS1 PDF, the FS2 PDF, and the captions file.

    Raises:
        ValueError: If the two model lists differ, an input file is missing
            or not valid JSON, a required JSON key is missing or null, a file
            stores a model other than its key, or a shown condition has no
            stored degradation result.
    """
    if list(pillar_a) != list(pillar_b):
        raise ValueError(
            f"Pillar A models {list(pillar_a)} differ from Pillar B models "
            f"{list(pillar_b)}; both need the same models in the same order."
        )
    a_models = [_parse_a_model(k, pathlib.Path(p)) for k, p in pillar_a.items()]
    b_models = [_parse_b_model(k, pathlib.Path(p)) for k, p in pillar_b.items()]
    degradation = {
        m.model: read_degradation(stage1_dir, m.model) for m in a_models
    }
    # Build the captions before writing anything, so bad inputs leave no
    # partial output set.
    captions_text = _captions_text(a_models, b_models, degradation)
    out_dir.mkdir(parents=True, exist_ok=True)
    fs1 = _plot_fs1(a_models, out_dir, png_preview=png_preview)
    fs2 = _plot_fs2(b_models, out_dir, png_preview=png_preview)
    captions = out_dir / CAPTIONS_NAME
    captions.write_text(captions_text, encoding="utf-8")
    return [fs1, fs2, captions]


def _build_parser() -> argparse.ArgumentParser:
    """Builds the command-line parser.

    Returns:
        The parser for the input directories, output directory, models and
        PNG preview flag.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pillar-a-dir",
        type=pathlib.Path,
        default=DEFAULT_STAGE1_DIR / "analysis",
        help="Directory holding the Pillar A <model>.json analysis files.",
    )
    parser.add_argument(
        "--pillar-b-dir",
        type=pathlib.Path,
        default=pathlib.Path("data/wp15/analysis"),
        help="Directory holding the Pillar B <model>.json analysis files.",
    )
    parser.add_argument(
        "--stage1-dir",
        type=pathlib.Path,
        default=DEFAULT_STAGE1_DIR,
        help="Stage 1 directory holding <model>/summary.json (degradation).",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path("reports/figures/stage1"),
        help="Output directory for the PDFs, CSVs, and captions.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="Models in row order (default: qwen3-8b qwen3-4b).",
    )
    parser.add_argument(
        "--png-preview",
        action="store_true",
        help="Also write PNG previews next to the PDFs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the Stage 1 figures.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Zero after the figures and captions are written.
    """
    args = _build_parser().parse_args(argv)
    produced = generate_stage1_figures(
        {m: args.pillar_a_dir / f"{m}.json" for m in args.models},
        {m: args.pillar_b_dir / f"{m}.json" for m in args.models},
        args.out_dir,
        args.stage1_dir,
        png_preview=args.png_preview,
    )
    print(f"Wrote {len(produced)} files to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
