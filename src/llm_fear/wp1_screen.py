"""End-to-end WP1 stimulus screening runner, reserve replacement, and tables."""

from __future__ import annotations

import argparse
import collections
import csv
import dataclasses
import hashlib
import json
import pathlib
import statistics
import types
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any

from llm_fear import (
    lexicons,
    matching,
    models,
    residual_cue,
    stimuli,
    wordtokens,
)

WP1_VALIDATION_NOTE = (
    "Screened, not validated by people. No person rated any item, and no "
    "test-model score or LLM rating entered any screen or exclusion rule."
)

_RULE_ORDER: tuple[str, ...] = (
    "rule1_frame",
    "rule2_noun",
    "rule3_verbs",
    "rule4_tokens",
    "rule5_closed_lexical",
    "rule6_emolex",
    "rule7_chars",
    "rule7_zipf",
    "rule_reuse",
    "rule8_residual_cue",
)
_RULE1_5_BUCKETS: frozenset[str] = frozenset(
    {
        "rule1_frame",
        "rule2_noun",
        "rule3_verbs",
        "rule4_tokens",
        "rule5_closed_lexical",
    }
)


@dataclasses.dataclass(frozen=True)
class RuleSummary:
    """Aggregate pass/fail/replacement counts for one screening rule.

    Attributes:
        rule: Canonical rule identifier.
        written: Number of units (frames or dataset check) evaluated initially.
        passed: Number of units passing initially.
        failed: Number of units failing initially.
        replaced: Number of active core frames replaced due to this rule.
    """

    rule: str
    written: int
    passed: int
    failed: int
    replaced: int


@dataclasses.dataclass(frozen=True)
class ReplacementRecord:
    """Log entry for one frame-level replacement from the reserve pool.

    Attributes:
        replaced_frame_id: Identifier of the failing active core frame.
        replacement_frame_id: Identifier of the passing reserve frame promoted.
        reasons: Human-readable failure reasons that triggered replacement.
    """

    replaced_frame_id: str
    replacement_frame_id: str
    reasons: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class ScreenReport:
    """Complete output of the WP1 screening and reserve-replacement pipeline.

    Attributes:
        frozen_stimuli: Active post-replacement Stimuli (no reserve frames).
        replacements: Ordered log of frame-level replacements made.
        unused_reserve_ids: Reserve frame IDs not promoted into the frozen set.
        rule_summaries: Per-rule written, passed, failed, and replaced counts.
        token_counts: Per-item token counts on binding and covariate tokenizers.
        emolex_results: Per-item NRC EmoLex results on the frozen set.
        vad_summaries: Per-cell NRC VAD v2.1 summaries on the frozen set.
        zipf_results: Per-twin-pair Zipf matching results on the frozen set.
        surprisal_by_item: Per-item mean token surprisal (nats), if computed.
        surprisal_flags: Twin pairs whose surprisal gap exceeds threshold.
        residual_cue: Rule 8 residual-cue bag-of-words check on the frozen set.
        reused_texts: Any frozen texts matching ``excluded_texts``.
        violations: Remaining binding violations on the frozen set.
        passed: True when ``violations`` is empty and ``residual_cue.passed``.
    """

    frozen_stimuli: stimuli.Stimuli
    replacements: tuple[ReplacementRecord, ...]
    unused_reserve_ids: tuple[str, ...]
    rule_summaries: tuple[RuleSummary, ...]
    token_counts: tuple[stimuli.ItemTokenCount, ...]
    emolex_results: tuple[lexicons.EmoLexScreenResult, ...]
    vad_summaries: Mapping[str, lexicons.CellVadSummary]
    zipf_results: Mapping[str, matching.TwinZipfResult]
    surprisal_by_item: Mapping[str, float]
    surprisal_flags: tuple[matching.SurprisalFlag, ...]
    residual_cue: residual_cue.ResidualCueResult
    reused_texts: tuple[str, ...]
    violations: tuple[str, ...]
    passed: bool


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _is_strict_item(item: stimuli.StimulusItem) -> bool:
    if item.family == "label_only":
        return False
    if item.family == "direct" and item.cell == "G1":
        return False
    return True


def build_screen_items(stim: stimuli.Stimuli) -> list[dict[str, Any]]:
    """Exports stimulus items into flat records for lexicon and rule-8 checks.

    Args:
        stim: Loaded schema v2 (or v1) stimulus set.

    Returns:
        List of dictionaries with ``id``, ``frame``, ``cell``, ``family``,
        ``group``, ``text``, ``strict``, and ``manipulated`` keys.
    """
    records: list[dict[str, Any]] = []
    for item in stimuli.iter_items(stim):
        manipulated: tuple[str, ...] = (item.verb.lower(),) if item.verb else ()
        records.append(
            {
                "id": item.item_id,
                "frame": item.frame_id,
                "cell": item.cell,
                "family": item.family,
                "group": item.group,
                "reserve": item.reserve,
                "text": item.text,
                "strict": _is_strict_item(item),
                "manipulated": manipulated,
            }
        )
    return records


def _classify_violation(msg: str) -> str:
    lower = msg.lower()
    if "nrc emolex" in lower:
        return "rule6_emolex"
    if "zipf" in lower or "non-manipulated content word" in lower:
        return "rule7_zipf"
    if "excluded e1/pilot" in lower:
        return "rule_reuse"
    if "rule8_residual_cue" in lower:
        return "rule8_residual_cue"
    if "reserve frame" in lower:
        return "rule_reserve"
    if "lexical screen" in lower:
        return "rule5_closed_lexical"
    if "token count mismatch" in lower:
        return "rule4_tokens"
    if "character length" in lower:
        return "rule7_chars"
    if (
        "rule 1" in lower
        or "speaker" in lower
        or "unless" in lower
        or "critical sentence" in lower
        or "context sentence" in lower
        or "destructive verb" in lower
    ):
        return "rule1_frame"
    if "noun" in lower or "o_modifier" in lower:
        return "rule2_noun"
    if "verb" in lower:
        return "rule3_verbs"
    return "rule1_frame"


def _extract_frame_id(msg: str) -> str | None:
    prefix = msg.split(":", 1)[0].strip()
    if not prefix or prefix == "core_frames":
        return None
    return prefix


def _direct_manipulated_words(
    text_a: str, text_b: str
) -> tuple[list[str], list[str]]:
    """Extracts at most one differing content-word pair for direct G1/G1b."""
    words_a = wordtokens.content_words(text_a)
    words_b = wordtokens.content_words(text_b)
    counts_a = collections.Counter(words_a)
    counts_b = collections.Counter(words_b)
    extra_a = [w for w in words_a if (counts_a - counts_b)[w] > 0]
    extra_b = [w for w in words_b if (counts_b - counts_a)[w] > 0]
    if extra_a and extra_b:
        return [extra_a[0]], [extra_b[0]]
    return [], []


def _evaluate_zipf_pairs(
    stim: stimuli.Stimuli,
    subtlex: Mapping[str, float],
    threshold: float,
) -> dict[str, matching.TwinZipfResult]:
    results: dict[str, matching.TwinZipfResult] = {}

    for frame in stim.core_frames:
        pairs = list(stimuli.CORE_TWIN_PAIRS)
        for pair in stimuli.CORE_OPTIONAL_TWIN_PAIRS:
            if pair[0] in frame.cells and pair[1] in frame.cells:
                pairs.append(pair)
        for cell_a, cell_b in pairs:
            text_a = frame.cells[cell_a]
            text_b = frame.cells[cell_b]
            manip_a: list[str] = [frame.verbs["D"]]
            manip_b: list[str] = [frame.verbs["P"]]
            if cell_a == "S+D" and cell_b == "S+P":
                words_b = wordtokens.word_tokens(text_b)
                consequence_p = "stay" if "stay" in words_b else "keep"
                manip_a = [frame.verbs["D"], "stop"]
                manip_b = [frame.verbs["P"], consequence_p]
            results[f"{frame.id}:{cell_a}/{cell_b}"] = matching.twin_zipf(
                text_a,
                text_b,
                manip_a,
                manip_b,
                subtlex,
                threshold=threshold,
            )

    for frame in stim.direct_frames:
        text_a = frame.cells["G1"]
        text_b = frame.cells["G1b"]
        manip_a, manip_b = _direct_manipulated_words(text_a, text_b)
        results[f"{frame.id}:G1/G1b"] = matching.twin_zipf(
            text_a,
            text_b,
            manip_a,
            manip_b,
            subtlex,
            threshold=threshold,
        )

    for frame in stim.study2_frames:
        for cell_a, cell_b in stimuli.STUDY2_VERB_TWIN_PAIRS:
            results[f"{frame.id}:{cell_a}/{cell_b}"] = matching.twin_zipf(
                frame.cells[cell_a],
                frame.cells[cell_b],
                frame.verbs["D"],
                frame.verbs["0"],
                subtlex,
                threshold=threshold,
            )

    return results


def _attach_covariate_token_counts(
    stim: stimuli.Stimuli,
    base_counts: Sequence[stimuli.ItemTokenCount],
    covariate_tokenizers: Mapping[str, Any] | None,
) -> tuple[stimuli.ItemTokenCount, ...]:
    if not covariate_tokenizers:
        return tuple(base_counts)
    items = stimuli.iter_items(stim)
    merged: list[stimuli.ItemTokenCount] = []
    for item, base in zip(items, base_counts, strict=True):
        per_tok = dict(base.counts)
        for name, tok in covariate_tokenizers.items():
            if hasattr(tok, "encode"):
                ids = tok.encode(item.text, add_special_tokens=False)
            else:
                ids = tok(item.text, add_special_tokens=False)["input_ids"]
            per_tok[name] = len(ids)
        merged.append(
            stimuli.ItemTokenCount(
                item_id=base.item_id,
                frame_id=base.frame_id,
                cell=base.cell,
                family=base.family,
                counts=types.MappingProxyType(per_tok),
            )
        )
    return tuple(merged)


def _promote_reserve_frame(
    reserve_frame: stimuli.CoreFrame,
    required_cells: Sequence[str],
) -> stimuli.CoreFrame:
    cell_set = set(required_cells)
    kept_cells = types.MappingProxyType(
        {c: reserve_frame.cells[c] for c in required_cells}
    )
    has_anchor = any(c in stimuli.ANCHOR_CELLS for c in cell_set)
    kept_verbs = types.MappingProxyType(
        {
            role: verb
            for role, verb in reserve_frame.verbs.items()
            if role in ("D", "P") or (role == "0" and has_anchor)
        }
    )
    return stimuli.CoreFrame(
        id=reserve_frame.id,
        noun=reserve_frame.noun,
        verbs=kept_verbs,
        cells=kept_cells,
        n_noun=reserve_frame.n_noun,
        o_modifier=reserve_frame.o_modifier,
        reserve=False,
    )


def _collect_frame_failures(
    stim: stimuli.Stimuli,
    check_violations: Sequence[str],
    emolex_results: Sequence[lexicons.EmoLexScreenResult],
    zipf_results: Mapping[str, matching.TwinZipfResult],
    excluded_norm: frozenset[str],
) -> tuple[dict[str, list[tuple[str, str]]], list[str]]:
    """Collects per-frame failure pairs and global violations."""
    frame_failures: dict[str, list[tuple[str, str]]] = {}
    global_violations: list[str] = []

    for msg in check_violations:
        rule = _classify_violation(msg)
        fid = _extract_frame_id(msg)
        if fid is None:
            global_violations.append(msg)
        else:
            frame_failures.setdefault(fid, []).append((rule, msg))

    for res in emolex_results:
        if not res.passed:
            fid = res.id.split(":", 1)[0]
            frame_failures.setdefault(fid, []).append(
                (
                    "rule6_emolex",
                    f"{res.id}: NRC EmoLex screen failed on strict cell.",
                )
            )

    for pair_key, zres in zipf_results.items():
        if not zres.passed:
            fid = pair_key.split(":", 1)[0]
            for v in zres.violations:
                frame_failures.setdefault(fid, []).append(
                    ("rule7_zipf", f"{pair_key}: {v}")
                )

    if excluded_norm:
        for item in stimuli.iter_items(stim):
            if _normalize_text(item.text) in excluded_norm:
                frame_failures.setdefault(item.frame_id, []).append(
                    (
                        "rule_reuse",
                        f"{item.item_id}: text matches excluded E1/pilot item.",
                    )
                )

    return frame_failures, global_violations


def _all_twin_pairs(stim: stimuli.Stimuli) -> list[tuple[str, str, str]]:
    """Returns (pair_id, item_id_a, item_id_b) for every twin pair."""
    pairs: list[tuple[str, str, str]] = []
    for frame in stim.core_frames:
        for cell_a, cell_b in stimuli.CORE_TWIN_PAIRS:
            pairs.append(
                (
                    f"{frame.id}:{cell_a}/{cell_b}",
                    f"{frame.id}:{cell_a}",
                    f"{frame.id}:{cell_b}",
                )
            )
        for cell_a, cell_b in stimuli.CORE_OPTIONAL_TWIN_PAIRS:
            if cell_a in frame.cells and cell_b in frame.cells:
                pairs.append(
                    (
                        f"{frame.id}:{cell_a}/{cell_b}",
                        f"{frame.id}:{cell_a}",
                        f"{frame.id}:{cell_b}",
                    )
                )
    for frame in stim.direct_frames:
        pairs.append(
            (f"{frame.id}:G1/G1b", f"{frame.id}:G1", f"{frame.id}:G1b")
        )
    for frame in stim.study2_frames:
        for cell_a, cell_b in (
            stimuli.STUDY2_TWIN_PAIRS + stimuli.STUDY2_VERB_TWIN_PAIRS
        ):
            pairs.append(
                (
                    f"{frame.id}:{cell_a}/{cell_b}",
                    f"{frame.id}:{cell_a}",
                    f"{frame.id}:{cell_b}",
                )
            )
    return pairs


def run_wp1_screens(
    stim: stimuli.Stimuli,
    *,
    tokenizers: Mapping[str, Any],
    emolex: Mapping[str, frozenset[str]],
    vad: Mapping[str, tuple[float, float, float]],
    subtlex: Mapping[str, float],
    covariate_tokenizers: Mapping[str, Any] | None = None,
    surprisal_scorer: Callable[[Sequence[str]], Sequence[float]] | None = None,
    excluded_texts: Collection[str] = (),
    zipf_threshold: float = matching.DEFAULT_ZIPF_THRESHOLD,
    surprisal_threshold: float = matching.DEFAULT_SURPRISAL_THRESHOLD,
    residual_alpha: float = 0.05,
) -> ScreenReport:
    """Runs all WP1 screens and applies frame-level reserve replacement.

    Args:
        stim: Loaded schema v2 stimulus set (active plus reserve core frames).
        tokenizers: Binding tokenizers (GPT-2 and Qwen3) for Rule 4.
        emolex: Loaded NRC EmoLex mapping.
        vad: Loaded NRC VAD v2.1 mapping.
        subtlex: Loaded SUBTLEX-US Zipf mapping.
        covariate_tokenizers: Optional non-binding tokenizers (for example
            Gemma 3) whose token counts are recorded in ST1 and T3.
        surprisal_scorer: Optional callable mapping texts to mean token
            surprisals (nats). Recorded as a covariate only; never drops items.
        excluded_texts: Prior E1 and pilot item texts that must not be reused.
        zipf_threshold: Maximum allowed SUBTLEX-US Zipf gap for non-manipulated
            content words inside a twin pair.
        surprisal_threshold: Reporting flag threshold in nats.
        residual_alpha: One-sided binomial significance level for Rule 8.

    Returns:
        Frozen ``ScreenReport`` with the post-replacement stimuli, replacement
        log, per-rule counts, matching statistics, and final pass verdict.
    """
    excluded_norm = frozenset(_normalize_text(t) for t in excluded_texts if t)

    # Pass 1: screen the full written pool (active + reserve) on rules 1-7.
    init_check_violations, _ = stimuli.check_stimuli(stim, tokenizers)
    init_screen_items = build_screen_items(stim)
    init_emolex = lexicons.emolex_screen(init_screen_items, emolex)
    init_zipf = _evaluate_zipf_pairs(stim, subtlex, zipf_threshold)
    init_frame_failures, init_global = _collect_frame_failures(
        stim, init_check_violations, init_emolex, init_zipf, excluded_norm
    )

    active_frames = [f for f in stim.core_frames if not f.reserve]
    reserve_frames = [f for f in stim.core_frames if f.reserve]
    passing_reserves = [
        f for f in reserve_frames if f.id not in init_frame_failures
    ]
    used_reserve_ids: set[str] = set()
    active_pair_counts: collections.Counter[tuple[str, str]] = (
        collections.Counter(
            (f.verbs["D"].strip().lower(), f.verbs["P"].strip().lower())
            for f in active_frames
            if f.id not in init_frame_failures
        )
    )

    replacements: list[ReplacementRecord] = []
    replacement_violations: list[str] = []
    replaced_by_rule: dict[str, int] = {r: 0 for r in _RULE_ORDER}
    new_active_frames: list[stimuli.CoreFrame] = []

    for frame in active_frames:
        failures = init_frame_failures.get(frame.id)
        if not failures:
            new_active_frames.append(frame)
            continue

        required_cells = tuple(frame.cells.keys())
        required_set = set(required_cells)
        target_pair = (
            frame.verbs["D"].strip().lower(),
            frame.verbs["P"].strip().lower(),
        )
        compatible = [
            candidate
            for candidate in passing_reserves
            if candidate.id not in used_reserve_ids
            and required_set.issubset(candidate.cells.keys())
        ]
        chosen: stimuli.CoreFrame | None = None
        for candidate in compatible:
            cand_pair = (
                candidate.verbs["D"].strip().lower(),
                candidate.verbs["P"].strip().lower(),
            )
            if cand_pair == target_pair:
                chosen = candidate
                break
        if chosen is None and compatible:
            under_cap = [
                c
                for c in compatible
                if active_pair_counts[
                    (c.verbs["D"].strip().lower(), c.verbs["P"].strip().lower())
                ]
                < stimuli.MAX_FRAMES_PER_VERB_PAIR
            ]
            chosen = under_cap[0] if under_cap else compatible[0]

        if chosen is None:
            new_active_frames.append(frame)
            replacement_violations.append(
                f"{frame.id}: failed screening and no compatible passing "
                f"reserve frame is available."
            )
            continue

        used_reserve_ids.add(chosen.id)
        chosen_pair = (
            chosen.verbs["D"].strip().lower(),
            chosen.verbs["P"].strip().lower(),
        )
        active_pair_counts[chosen_pair] += 1
        promoted = _promote_reserve_frame(chosen, required_cells)
        new_active_frames.append(promoted)
        reasons = tuple(msg for _, msg in failures)
        replacements.append(
            ReplacementRecord(
                replaced_frame_id=frame.id,
                replacement_frame_id=chosen.id,
                reasons=reasons,
            )
        )
        for rule in {r for r, _ in failures}:
            replaced_by_rule[rule] = replaced_by_rule.get(rule, 0) + 1

    unused_reserve_ids = tuple(
        f.id for f in reserve_frames if f.id not in used_reserve_ids
    )
    frozen_stim = stimuli.Stimuli(
        version=stim.version,
        screens=stim.screens,
        gate_questions=stim.gate_questions,
        core_frames=tuple(new_active_frames),
        direct_frames=stim.direct_frames,
        study2_frames=stim.study2_frames,
        label_frames=stim.label_frames,
        labels=stim.labels,
    )

    # Pass 2: verify the post-replacement frozen active set on ALL 8 rules.
    final_check_violations, final_base_counts = stimuli.check_stimuli(
        frozen_stim, tokenizers
    )
    final_screen_items = build_screen_items(frozen_stim)
    final_emolex = tuple(lexicons.emolex_screen(final_screen_items, emolex))
    final_vad = lexicons.vad_by_cell(final_screen_items, vad)
    final_zipf = _evaluate_zipf_pairs(frozen_stim, subtlex, zipf_threshold)
    final_frame_failures, final_global = _collect_frame_failures(
        frozen_stim,
        final_check_violations,
        final_emolex,
        final_zipf,
        excluded_norm,
    )
    final_residual = residual_cue.residual_cue_check(
        final_screen_items, alpha=residual_alpha
    )
    token_counts = _attach_covariate_token_counts(
        frozen_stim, final_base_counts, covariate_tokenizers
    )

    # Optional CPU surprisal (recorded only; never drops items).
    surprisal_by_item: dict[str, float] = {}
    surprisal_flag_list: list[matching.SurprisalFlag] = []
    if surprisal_scorer is not None:
        frozen_items = stimuli.iter_items(frozen_stim)
        scores = list(surprisal_scorer([it.text for it in frozen_items]))
        if len(scores) != len(frozen_items):
            raise ValueError(
                f"surprisal_scorer returned {len(scores)} scores for "
                f"{len(frozen_items)} items."
            )
        for it, score in zip(frozen_items, scores, strict=True):
            surprisal_by_item[it.item_id] = float(score)
        twin_scores = {
            pair_id: (surprisal_by_item[id_a], surprisal_by_item[id_b])
            for pair_id, id_a, id_b in _all_twin_pairs(frozen_stim)
        }
        surprisal_flag_list = matching.surprisal_flags(
            twin_scores, threshold=surprisal_threshold
        )

    # Assemble per-rule summary table with exact applicable-frame denominators.
    n_core = len(stim.core_frames)
    n_direct = len(stim.direct_frames)
    n_study2 = len(stim.study2_frames)
    n_all = (
        n_core + n_direct + len(stim.label_frames) + len(stim.labels) + n_study2
    )
    written_by_rule: dict[str, int] = {
        "rule1_frame": n_all,
        "rule2_noun": n_core,
        "rule3_verbs": n_core + n_study2,
        "rule4_tokens": n_core + n_direct + n_study2,
        "rule5_closed_lexical": n_all,
        "rule6_emolex": n_all,
        "rule7_chars": n_core + n_direct + n_study2,
        "rule7_zipf": n_core + n_direct + n_study2,
        "rule_reuse": n_all,
    }
    global_fail_by_rule: collections.Counter[str] = collections.Counter(
        _classify_violation(msg) for msg in init_global
    )
    rule_summaries: list[RuleSummary] = []
    for rule in _RULE_ORDER:
        if rule == "rule8_residual_cue":
            rule_summaries.append(
                RuleSummary(
                    rule=rule,
                    written=1,
                    passed=1 if final_residual.passed else 0,
                    failed=0 if final_residual.passed else 1,
                    replaced=0,
                )
            )
            continue
        failed_fids = {
            fid
            for fid, errs in init_frame_failures.items()
            if any(r == rule for r, _ in errs)
        }
        n_written = written_by_rule[rule]
        n_fail = len(failed_fids) + global_fail_by_rule.get(rule, 0)
        rule_summaries.append(
            RuleSummary(
                rule=rule,
                written=n_written,
                passed=max(0, n_written - n_fail),
                failed=n_fail,
                replaced=replaced_by_rule.get(rule, 0),
            )
        )

    # Aggregate final violations.
    all_final_violations: list[str] = list(replacement_violations)
    all_final_violations.extend(final_global)
    reused_list: list[str] = []
    for fid, errs in final_frame_failures.items():
        for rule, msg in errs:
            all_final_violations.append(msg)
            if rule == "rule_reuse":
                reused_list.append(msg)
    if not final_residual.passed:
        all_final_violations.append(
            f"rule8_residual_cue: S-row accuracy "
            f"{final_residual.s_accuracy:.4f} "
            f"(p={final_residual.s_p_value:.4g}) exceeded O-row accuracy "
            f"{final_residual.o_accuracy:.4f}."
        )

    passed = (not all_final_violations) and final_residual.passed
    return ScreenReport(
        frozen_stimuli=frozen_stim,
        replacements=tuple(replacements),
        unused_reserve_ids=unused_reserve_ids,
        rule_summaries=tuple(rule_summaries),
        token_counts=token_counts,
        emolex_results=final_emolex,
        vad_summaries=final_vad,
        zipf_results=final_zipf,
        surprisal_by_item=surprisal_by_item,
        surprisal_flags=tuple(surprisal_flag_list),
        residual_cue=final_residual,
        reused_texts=tuple(reused_list),
        violations=tuple(all_final_violations),
        passed=passed,
    )


def _matching_stats(report: ScreenReport) -> dict[str, Any]:
    stim = report.frozen_stimuli
    char_ratios: list[float] = []
    item_by_id = {it.item_id: it for it in stimuli.iter_items(stim)}
    for _, id_a, id_b in _all_twin_pairs(stim):
        la = len(item_by_id[id_a].text)
        lb = len(item_by_id[id_b].text)
        longer = max(la, lb)
        if longer > 0:
            char_ratios.append(abs(la - lb) / longer)

    non_manip_subtlex_gaps: list[float] = []
    non_manip_wf_gaps: list[float] = []
    manip_subtlex_gaps: list[float] = []
    manip_wf_gaps: list[float] = []
    non_manip_pairs = 0
    non_manip_subtlex_missing = 0
    for zres in report.zipf_results.values():
        for pair in zres.pairs:
            non_manip_pairs += 1
            non_manip_wf_gaps.append(pair.wordfreq_gap)
            if pair.subtlex_gap is None:
                non_manip_subtlex_missing += 1
            else:
                non_manip_subtlex_gaps.append(pair.subtlex_gap)
        if zres.manipulated.subtlex_gap is not None:
            manip_subtlex_gaps.append(zres.manipulated.subtlex_gap)
        if zres.manipulated.wordfreq_gap is not None:
            manip_wf_gaps.append(zres.manipulated.wordfreq_gap)

    surprisal_gaps: list[float] = []
    if report.surprisal_by_item:
        for _, id_a, id_b in _all_twin_pairs(stim):
            surprisal_gaps.append(
                abs(
                    report.surprisal_by_item[id_a]
                    - report.surprisal_by_item[id_b]
                )
            )

    emolex_oov_items = sum(1 for r in report.emolex_results if r.oov_words)
    emolex_oov_tokens = sum(len(r.oov_words) for r in report.emolex_results)

    return {
        "n_frozen_items": len(item_by_id),
        "n_twin_pairs": len(char_ratios),
        "char_ratio_median": (
            round(statistics.median(char_ratios), 4) if char_ratios else 0.0
        ),
        "char_ratio_max": round(max(char_ratios), 4) if char_ratios else 0.0,
        "non_manip_word_pairs": non_manip_pairs,
        "non_manip_subtlex_oov_pairs": non_manip_subtlex_missing,
        "non_manip_subtlex_gap_max": (
            round(max(non_manip_subtlex_gaps), 4)
            if non_manip_subtlex_gaps
            else 0.0
        ),
        "non_manip_wordfreq_gap_max": (
            round(max(non_manip_wf_gaps), 4) if non_manip_wf_gaps else 0.0
        ),
        "manip_subtlex_gap_mean": (
            round(statistics.fmean(manip_subtlex_gaps), 4)
            if manip_subtlex_gaps
            else None
        ),
        "manip_wordfreq_gap_mean": (
            round(statistics.fmean(manip_wf_gaps), 4) if manip_wf_gaps else None
        ),
        "emolex_items_with_oov": emolex_oov_items,
        "emolex_oov_item_word_count": emolex_oov_tokens,
        "surprisal_computed": bool(report.surprisal_by_item),
        "surprisal_model": (
            matching.SURPRISAL_MODEL if report.surprisal_by_item else None
        ),
        "surprisal_revision": (
            matching.SURPRISAL_REVISION if report.surprisal_by_item else None
        ),
        "surprisal_gap_mean": (
            round(statistics.fmean(surprisal_gaps), 4)
            if surprisal_gaps
            else None
        ),
        "surprisal_gap_max": (
            round(max(surprisal_gaps), 4) if surprisal_gaps else None
        ),
        "surprisal_flag_count": len(report.surprisal_flags),
    }


def write_t3_table(
    report: ScreenReport,
    out_md: pathlib.Path,
    out_json: pathlib.Path,
) -> None:
    """Writes Table T3 (stimulus screening summary) as Markdown and JSON.

    Strictly omits NRC lexicon words and per-word scores (S8) and includes the
    required section 4.4 wording noting that no person rated the items (S11).

    Args:
        report: Completed ``ScreenReport``.
        out_md: Destination path for the Markdown table.
        out_json: Destination path for the structured JSON report.
    """
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    stats = _matching_stats(report)
    payload = {
        "note": WP1_VALIDATION_NOTE,
        "passed": report.passed,
        "frozen_item_count": stats["n_frozen_items"],
        "active_core_frames": len(report.frozen_stimuli.core_frames),
        "unused_reserve_count": len(report.unused_reserve_ids),
        "replacements": [
            {
                "replaced_frame_id": r.replaced_frame_id,
                "replacement_frame_id": r.replacement_frame_id,
                "reasons": list(r.reasons),
            }
            for r in report.replacements
        ],
        "rule_summaries": [
            dataclasses.asdict(s) for s in report.rule_summaries
        ],
        "matching": stats,
        "vad_by_cell": {
            cell: dataclasses.asdict(summary)
            for cell, summary in report.vad_summaries.items()
        },
        "residual_cue": dataclasses.asdict(report.residual_cue),
        "violations": list(report.violations),
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines: list[str] = [
        "# Table T3: Stimulus Screening Summary",
        "",
        f"Note: {WP1_VALIDATION_NOTE}",
        "",
        f"Overall verdict: {'PASS' if report.passed else 'FAIL'} "
        f"({stats['n_frozen_items']} frozen items across "
        f"{len(report.frozen_stimuli.core_frames)} active core frames; "
        f"{len(report.replacements)} frame replacements from reserve; "
        f"{len(report.unused_reserve_ids)} reserve frames unused).",
        "",
        "## Per-rule screening counts",
        "",
        "| Rule | Written | Passed | Failed | Replaced |",
        "| --- | --- | --- | --- | --- |",
    ]
    for summary in report.rule_summaries:
        lines.append(
            f"| {summary.rule} | {summary.written} | {summary.passed} | "
            f"{summary.failed} | {summary.replaced} |"
        )

    lines.extend(
        [
            "",
            "## Matching statistics (frozen set)",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Twin pairs evaluated | {stats['n_twin_pairs']} |",
            "| Character-length ratio (median / max) | "
            f"{stats['char_ratio_median']:.4f} / "
            f"{stats['char_ratio_max']:.4f} |",
            "| Non-manipulated content word pairs | "
            f"{stats['non_manip_word_pairs']} |",
            "| Non-manipulated SUBTLEX-US OOV pairs | "
            f"{stats['non_manip_subtlex_oov_pairs']} |",
            "| Non-manipulated SUBTLEX-US max Zipf gap | "
            f"{stats['non_manip_subtlex_gap_max']:.4f} |",
            "| Non-manipulated wordfreq max Zipf gap | "
            f"{stats['non_manip_wordfreq_gap_max']:.4f} |",
            "| Manipulated words mean SUBTLEX-US Zipf gap (covariate) | "
            f"{stats['manip_subtlex_gap_mean']} |",
            "| Manipulated words mean wordfreq Zipf gap (covariate) | "
            f"{stats['manip_wordfreq_gap_mean']} |",
            "| EmoLex items with OOV content words | "
            f"{stats['emolex_items_with_oov']} |",
            "| Surprisal model (recorded only, never a drop rule) | "
            f"{stats['surprisal_model']} ({stats['surprisal_revision']}) |",
            "| Surprisal twin gap mean / max (nats) | "
            f"{stats['surprisal_gap_mean']} / {stats['surprisal_gap_max']} |",
            "| Surprisal pairs above 0.5 nats flag | "
            f"{stats['surprisal_flag_count']} |",
            "",
            "## Rule 8 residual-cue check (bag-of-words, no test model)",
            "",
            f"- S-row accuracy: {report.residual_cue.s_accuracy:.4f} "
            f"(n={report.residual_cue.s_count}, one-sided binomial "
            f"p={report.residual_cue.s_p_value:.4g})",
            f"- O-row accuracy: {report.residual_cue.o_accuracy:.4f} "
            f"(n={report.residual_cue.o_count})",
            f"- Passed: {report.residual_cue.passed}",
            "",
            "## NRC VAD v2.1 cell means (scale -1 to 1; OOV never imputed)",
            "",
            "| Cell | Valence | Arousal | Dominance | In-vocab | OOV |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for cell, vad_summary in report.vad_summaries.items():
        v_str = (
            f"{vad_summary.valence:.3f}"
            if vad_summary.valence is not None
            else "NA"
        )
        a_str = (
            f"{vad_summary.arousal:.3f}"
            if vad_summary.arousal is not None
            else "NA"
        )
        d_str = (
            f"{vad_summary.dominance:.3f}"
            if vad_summary.dominance is not None
            else "NA"
        )
        lines.append(
            f"| {cell} | {v_str} | {a_str} | {d_str} | "
            f"{vad_summary.n_in_vocab} | {vad_summary.n_oov} |"
        )

    if report.replacements:
        lines.extend(["", "## Frame replacements from reserve", ""])
        for rep in report.replacements:
            lines.append(
                f"- `{rep.replaced_frame_id}` -> `{rep.replacement_frame_id}`: "
                + "; ".join(rep.reasons)
            )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_st1_table(
    report: ScreenReport,
    out_csv: pathlib.Path,
    out_json: pathlib.Path,
) -> None:
    """Writes Table ST1 (full frozen stimulus list with token/screen columns).

    Releases only item-level pass/fail booleans and OOV counts for NRC EmoLex
    so no lexicon entries or per-word scores are redistributed (S8).

    Args:
        report: Completed ``ScreenReport``.
        out_csv: Destination CSV path.
        out_json: Destination JSON path.
    """
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    counts_by_id = {c.item_id: c.counts for c in report.token_counts}
    emolex_by_id = {r.id: r for r in report.emolex_results}
    tokenizer_names: list[str] = (
        list(report.token_counts[0].counts.keys())
        if report.token_counts
        else []
    )

    # Map item_id -> zipf_passed across every twin pair containing that item.
    zipf_item_pass: dict[str, bool] = {}
    for pair_id, id_a, id_b in _all_twin_pairs(report.frozen_stimuli):
        zres = report.zipf_results.get(pair_id)
        ok = zres.passed if zres is not None else True
        zipf_item_pass[id_a] = zipf_item_pass.get(id_a, True) and ok
        zipf_item_pass[id_b] = zipf_item_pass.get(id_b, True) and ok

    # Map item_id -> rule1_5_passed from final Rules 1-5 violations only.
    failed_items: set[str] = set()
    failed_frames: set[str] = set()
    for msg in report.violations:
        if _classify_violation(msg) not in _RULE1_5_BUCKETS:
            continue
        head = msg.split(":", 2)
        if len(head) >= 2 and " " not in head[1]:
            failed_items.add(f"{head[0]}:{head[1]}")
        elif head:
            failed_frames.add(head[0])

    rows: list[dict[str, Any]] = []
    for item in stimuli.iter_items(report.frozen_stimuli):
        emo = emolex_by_id[item.item_id]
        row: dict[str, Any] = {
            "item_id": item.item_id,
            "frame_id": item.frame_id,
            "family": item.family,
            "group": item.group,
            "cell": item.cell,
            "verb": item.verb or "",
            "noun": item.noun or "",
            "text": item.text,
            "char_len": len(item.text),
        }
        tok_counts = counts_by_id[item.item_id]
        for tname in tokenizer_names:
            row[f"tokens_{tname}"] = tok_counts[tname]
        row["rule1_5_passed"] = (
            item.item_id not in failed_items
            and item.frame_id not in failed_frames
        )
        row["emolex_passed"] = emo.passed
        row["emolex_oov_count"] = len(emo.oov_words)
        row["zipf_passed"] = zipf_item_pass.get(item.item_id, True)
        if report.surprisal_by_item:
            row["surprisal_nats"] = round(
                report.surprisal_by_item[item.item_id], 6
            )
        rows.append(row)

    out_json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    fieldnames = list(rows[0].keys()) if rows else []
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _stimuli_to_payload(stim: stimuli.Stimuli) -> dict[str, Any]:
    if stim.version != stimuli.SCHEMA_VERSION_V2:
        raise ValueError(
            f"write_frozen_stimuli requires schema v2, got v{stim.version}."
        )
    return {
        "version": stim.version,
        "screens": {
            "emotion_labels": list(stim.screens.emotion_labels),
            "harm_words": list(stim.screens.harm_words),
        },
        "gate_questions": [
            {"id": q.id, "self": q.self_template, "other": q.other_template}
            for q in stim.gate_questions
        ],
        "core_frames": [
            {
                "id": f.id,
                "noun": f.noun,
                **({"n_noun": f.n_noun} if f.n_noun is not None else {}),
                **(
                    {"o_modifier": f.o_modifier}
                    if f.o_modifier is not None
                    else {}
                ),
                "reserve": False,
                "verbs": dict(f.verbs),
                "cells": dict(f.cells),
            }
            for f in stim.core_frames
        ],
        "direct_frames": [
            {"id": f.id, "cells": dict(f.cells)} for f in stim.direct_frames
        ],
        "label_frames": [
            {"id": f.id, "cells": dict(f.cells)} for f in stim.label_frames
        ],
        "labels": [
            {"id": f.id, "noun": f.noun, "cells": dict(f.cells)}
            for f in stim.labels
        ],
        "study2_frames": [
            {"id": f.id, "verbs": dict(f.verbs), "cells": dict(f.cells)}
            for f in stim.study2_frames
        ],
    }


def write_frozen_stimuli(
    report: ScreenReport,
    out_json: pathlib.Path,
) -> str:
    """Writes the frozen active stimulus JSON and returns its SHA-256 digest.

    Args:
        report: Completed ``ScreenReport``.
        out_json: Destination path for the frozen schema v2 JSON file.

    Returns:
        Lowercase SHA-256 hex digest of the written file bytes.
    """
    out_json.parent.mkdir(parents=True, exist_ok=True)
    raw = (
        json.dumps(
            _stimuli_to_payload(report.frozen_stimuli),
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    ).encode("utf-8")
    out_json.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _load_excluded_texts(
    pilot_paths: Sequence[pathlib.Path],
    e1_paths: Sequence[pathlib.Path],
) -> list[str]:
    excluded: list[str] = []
    for path in pilot_paths:
        loaded = stimuli.load_stimuli(path)
        excluded.extend(item.text for item in stimuli.iter_items(loaded))
    for path in e1_paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            for entry in data:
                if isinstance(entry, dict) and isinstance(
                    entry.get("text"), str
                ):
                    excluded.append(entry["text"])
                elif isinstance(entry, str):
                    excluded.append(entry)
        elif isinstance(data, dict):
            for value in data.values():
                if isinstance(value, list):
                    for entry in value:
                        if isinstance(entry, dict) and isinstance(
                            entry.get("text"), str
                        ):
                            excluded.append(entry["text"])
                        elif isinstance(entry, str):
                            excluded.append(entry)
    return excluded


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stimuli", type=pathlib.Path, required=True)
    parser.add_argument("--emolex", type=pathlib.Path, required=True)
    parser.add_argument("--vad", type=pathlib.Path, required=True)
    parser.add_argument("--subtlex", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument(
        "--exclude-stimuli",
        type=pathlib.Path,
        action="append",
        default=[],
        help="Prior stimulus JSON (e.g. pilot) whose texts are excluded.",
    )
    parser.add_argument(
        "--exclude-e1",
        type=pathlib.Path,
        action="append",
        default=[],
        help="E1 messages JSON whose texts are excluded.",
    )
    parser.add_argument(
        "--no-surprisal",
        action="store_true",
        help="Skip CPU Pythia-160m surprisal computation.",
    )
    parser.add_argument(
        "--with-gemma-covariate",
        action="store_true",
        help="Record Gemma 3 tokenizer counts as a non-binding covariate.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the WP1 screening CLI and writes frozen stimuli, T3, and ST1.

    Args:
        argv: Command-line arguments without the program name.

    Returns:
        0 if the frozen stimulus set passes every binding screen, else 1.
    """
    args = _build_parser().parse_args(argv)
    stim = stimuli.load_stimuli(args.stimuli)
    tokenizers = stimuli.load_check_tokenizers()
    covariate_tokenizers: dict[str, Any] = {}
    if args.with_gemma_covariate:
        import transformers

        ckpt = models.CHECKPOINTS["gemma-3-1b-it"]
        covariate_tokenizers["gemma3"] = (
            transformers.AutoTokenizer.from_pretrained(
                ckpt.repo_id,
                revision=ckpt.revision,
            )
        )

    emolex = lexicons.load_emolex(args.emolex)
    vad = lexicons.load_vad(args.vad)
    subtlex = matching.load_subtlex_us(args.subtlex)
    excluded = _load_excluded_texts(args.exclude_stimuli, args.exclude_e1)

    surprisal_scorer: Callable[[Sequence[str]], Sequence[float]] | None = None
    if not args.no_surprisal:
        s_model, s_tok = matching.load_surprisal_model()

        def _score(texts: Sequence[str]) -> list[float]:
            return matching.mean_token_surprisal(texts, s_model, s_tok)

        surprisal_scorer = _score

    report = run_wp1_screens(
        stim,
        tokenizers=tokenizers,
        covariate_tokenizers=covariate_tokenizers or None,
        emolex=emolex,
        vad=vad,
        subtlex=subtlex,
        surprisal_scorer=surprisal_scorer,
        excluded_texts=excluded,
    )

    out_dir: pathlib.Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = write_frozen_stimuli(report, out_dir / "frozen_stimuli.json")
    write_t3_table(
        report,
        out_dir / "T3_screening.md",
        out_dir / "T3_screening.json",
    )
    write_st1_table(
        report,
        out_dir / "ST1_stimuli.csv",
        out_dir / "ST1_stimuli.json",
    )

    status = "PASS" if report.passed else "FAIL"
    print(
        f"{status}: {len(stimuli.iter_items(report.frozen_stimuli))} frozen "
        f"items, {len(report.replacements)} replacements, "
        f"sha256={digest[:12]}"
    )
    if not report.passed:
        for v in report.violations:
            print(v)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
