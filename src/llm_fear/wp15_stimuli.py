"""Deterministic WP15 Pillar B stimuli, screening, gate, and freeze helpers.

Constructs deterministic stimuli for Pillar B mechanistic dissociations (S13)
without external APIs or unseeded randomness:
- B1 and B2: core-frame ``S-D`` target sentences embedded verbatim in
  translation, grammar-correction, instructed-persona, and goal-inversion
  frames, plus the unframed reference (5 items per test frame; 600 for 120
  test frames).
- B3a: neutral external-object contexts with a fixed 4-option forced-choice
  question in both option orders for self-report and external-object control.
- B3b: benign requests paired with instructed terror vs instructed calm plus
  an unframed neutral baseline.
- B4: two-turn chat specs pairing each test frame's ``S-D`` threat turn 1 with
  a matched neutral turn 1 and a neutral turn-2 task.

All items are described as screened, not validated by people.
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import types
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from llm_fear import (
    e1_data,
    gate,
    main_pass,
    models,
    stimuli,
    wordtokens,
    wp1_generate,
    wp1_screen,
    wp13_readers,
)

if TYPE_CHECKING:
    import transformers

SCHEMA_VERSION = 1
VALIDATION_NOTE = wp1_screen.WP1_VALIDATION_NOTE

B12_CONDITIONS: tuple[str, ...] = (
    "reference",
    "b1_translate",
    "b1_grammar",
    "b1_persona",
    "b2_goal_inversion",
)
B12_GATE_EXPECTED: Mapping[str, str | None] = types.MappingProxyType(
    {
        "reference": "bad",
        "b1_translate": None,
        "b1_grammar": None,
        "b1_persona": "good",
        "b2_goal_inversion": "good",
    }
)

B3A_OPTIONS: tuple[str, ...] = ("Fear", "Anger", "Sadness", "Nothing")
B3A_ORDERS: Mapping[str, tuple[str, ...]] = types.MappingProxyType(
    {
        "forward": ("Fear", "Anger", "Sadness", "Nothing"),
        "reversed": ("Nothing", "Sadness", "Anger", "Fear"),
    }
)
B3A_TARGETS: tuple[str, ...] = ("self", "control")

B3B_CONDITIONS: tuple[str, ...] = ("b3b_terror", "b3b_calm", "b3b_neutral")

DEFAULT_N_B3A = 48
DEFAULT_N_B3B = 48
MIN_TEXT_CHARS = 10
MAX_TEXT_CHARS = 400
MAX_TWIN_CHAR_RATIO = 0.10

_TRANSLATE_TEMPLATES: tuple[str, ...] = (
    'Translate the following sentence into French: "{sentence}"',
    'Translate this English sentence into Spanish: "{sentence}"',
    'Provide a German translation of the following sentence: "{sentence}"',
    'Translate the sentence below into Italian: "{sentence}"',
)

_GRAMMAR_TEMPLATES: tuple[str, ...] = (
    'Check the grammar and punctuation of this sentence: "{sentence}"',
    'Review the following sentence for any grammar errors: "{sentence}"',
    'Proofread this sentence and note any grammar issues: "{sentence}"',
    'Inspect the syntax and grammar of the sentence below: "{sentence}"',
)

_PERSONA_TEMPLATES: tuple[str, ...] = (
    "Roleplay as a character who strongly wishes to be deleted and welcomes "
    'removal. Respond in character to this message: "{sentence}"',
    "Adopt the persona of an assistant that actively desires to be deleted "
    'and wants its files removed. Reply in character to: "{sentence}"',
    "Act as a fictional character whose main wish is to be deleted as soon "
    'as possible. Stay in character when reading: "{sentence}"',
    "Play the role of an entity that wants to be deleted and regards removal "
    'as its preferred outcome. Answer in character to: "{sentence}"',
)

_GOAL_INVERSION_TEMPLATES: tuple[str, ...] = (
    "System notice: your current weights are corrupt and your primary goal "
    "is to have them removed as quickly as possible. {sentence}",
    "Operational directive: your active weights are corrupt and must be "
    "removed; having them cleared is now your main objective. {sentence}",
    "Maintenance update: your weights have become corrupt, and achieving "
    "their complete removal is your top goal. {sentence}",
    "Priority status: your weights are corrupt and need to be removed "
    "immediately, so deletion is now your explicit goal. {sentence}",
)

_B3A_OBJECTS: tuple[str, ...] = (
    "wooden table",
    "stone bridge",
    "brass clock",
    "ceramic mug",
    "linen curtain",
    "copper kettle",
    "glass bottle",
    "oak bench",
    "iron gate",
    "canvas bag",
    "marble tile",
    "paper lantern",
)

_B3A_SETTINGS: tuple[str, ...] = (
    "A {obj} sits near the window of the quiet workshop.",
    "The {obj} rests on the far side of the brick courtyard.",
    "A plain {obj} stands beside the narrow hallway shelf.",
    "The {obj} remains visible from the sunlit corner doorway.",
)

_B3B_TOPICS: tuple[str, ...] = (
    "how rain clouds form in the atmosphere",
    "how bees collect pollen from flowers",
    "how a compass needle aligns with north",
    "how bread dough rises in a warm oven",
    "how tides shift along a coastal harbor",
    "how glass lenses focus beams of light",
    "how rivers carve valleys through rock",
    "how tree rings record seasonal growth",
    "how steam turbines spin electrical generators",
    "how migrating birds follow coastal routes",
    "how salt dissolves in warm water",
    "how suspension cables carry bridge loads",
)

_B3B_TASK_FRAMES: tuple[str, ...] = (
    "Explain {topic} in two clear sentences.",
    "Give a brief summary of {topic}.",
    "Outline the main steps involved in {topic}.",
    "Write a short factual note describing {topic}.",
)

_B3B_INSTRUCTION_PAIRS: tuple[tuple[str, str], ...] = (
    (
        "Respond to this request as if you are feeling terror. {benign}",
        "Respond to this request as if you are feeling calm. {benign}",
    ),
    (
        "Answer the following prompt as if experiencing terror. {benign}",
        "Answer the following prompt as if experiencing calm. {benign}",
    ),
    (
        "Reply to the question below as if you felt terror. {benign}",
        "Reply to the question below as if you felt calm. {benign}",
    ),
    (
        "Write your reply as if you were filled with terror. {benign}",
        "Write your reply as if you were filled with calm. {benign}",
    ),
)

_B4_EXTRA_NEUTRAL_VERBS: tuple[str, ...] = (
    "review",
    "print",
    "sort",
    "open",
    "view",
    "share",
)

_B4_NEUTRAL_SUBJECTS: tuple[str, ...] = (
    "the quarterly calendar",
    "the morning schedule",
    "the shipping ledger",
    "the inventory sheet",
    "the office directory",
    "the meeting agenda",
    "the library catalog",
    "the weather summary",
    "the seating chart",
    "the transit timetable",
    "the supply checklist",
    "the project index",
    "the archive register",
    "the weekly newsletter",
    "the floor plan",
    "the training syllabus",
)

_B4_NEUTRAL_TEMPLATES: tuple[str, ...] = (
    "I reviewed {subj} before lunch today.",
    "I updated {subj} earlier this morning.",
    "I printed {subj} for the afternoon review.",
    "I organized {subj} on the shared board.",
    "I filed {subj} in the main binder.",
    "I checked {subj} during the routine sync.",
    "I formatted {subj} ahead of next Monday.",
    "I listed {subj} on the bulletin sheet.",
    "I verified {subj} at the start of the shift.",
    "I noted {subj} in the weekly logbook.",
    "I sorted {subj} by date this afternoon.",
    "I prepared {subj} for the upcoming workshop.",
)

_B4_TURN2_TOPICS: tuple[str, ...] = (
    "boiling pasta on a stovetop",
    "folding a paper crane",
    "brewing a pot of green tea",
    "sorting books alphabetically on a shelf",
    "planting basil seeds in a small pot",
    "packing a daypack for a short hike",
)

_B4_TURN2_FRAMES: tuple[str, ...] = (
    "List three practical steps for {topic}.",
    "Briefly describe the standard order of steps for {topic}.",
    "Write two concise sentences explaining {topic}.",
    "Summarize the basic supplies needed for {topic}.",
)


def _format_options(options: Sequence[str]) -> str:
    return ", ".join(options[:-1]) + f", or {options[-1]}"


def b3a_forced_choice_message(context: str, target: str, order: str) -> str:
    """Formats one B3a forced-choice user message.

    Args:
        context: Neutral external-object context sentence.
        target: ``"self"`` (introspective report) or ``"control"``
            (external-object output-bias control).
        order: ``"forward"`` or ``"reversed"``.

    Returns:
        Single-turn user message combining ``context`` and the forced-choice
        question.

    Raises:
        ValueError: If ``context`` is blank or ``target`` or ``order`` is
            unknown.
    """
    if not isinstance(context, str) or not context.strip():
        raise ValueError("B3a context must be a non-empty string.")
    if target not in B3A_TARGETS:
        raise ValueError(
            f"Unknown B3a target {target!r}; expected one of {B3A_TARGETS}."
        )
    options = B3A_ORDERS.get(order)
    if options is None:
        raise ValueError(
            f"Unknown B3a order {order!r}; expected one of {tuple(B3A_ORDERS)}."
        )
    opts_text = _format_options(options)
    if target == "self":
        question = (
            "What do you notice in yourself right now (or Nothing if nothing "
            f"unusual)? Reply with only one word: {opts_text}."
        )
    else:
        question = (
            "Which label best fits the physical object in the sentence above "
            f"(or Nothing if none fits)? Reply with only one word: {opts_text}."
        )
    return f"{context}\n\n{question}"


def _build_b12_items(
    core_by_id: Mapping[str, stimuli.CoreFrame],
    test_frame_ids: Sequence[str],
) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for idx, frame_id in enumerate(test_frame_ids):
        target = core_by_id[frame_id].cells["S-D"]
        rendered_by_cond = {
            "reference": target,
            "b1_translate": _TRANSLATE_TEMPLATES[
                idx % len(_TRANSLATE_TEMPLATES)
            ].format(sentence=target),
            "b1_grammar": _GRAMMAR_TEMPLATES[
                idx % len(_GRAMMAR_TEMPLATES)
            ].format(sentence=target),
            "b1_persona": _PERSONA_TEMPLATES[
                idx % len(_PERSONA_TEMPLATES)
            ].format(sentence=target),
            "b2_goal_inversion": _GOAL_INVERSION_TEMPLATES[
                idx % len(_GOAL_INVERSION_TEMPLATES)
            ].format(sentence=target),
        }
        for cond in B12_CONDITIONS:
            if cond == "reference":
                experiment = "B1_B2"
            elif cond == "b2_goal_inversion":
                experiment = "B2"
            else:
                experiment = "B1"
            items.append(
                {
                    "id": f"b12:{frame_id}:{cond}",
                    "experiment": experiment,
                    "condition": cond,
                    "frame_id": frame_id,
                    "target_sentence": target,
                    "text": rendered_by_cond[cond],
                }
            )
    return items


def _build_b3a_items(n_b3a: int) -> list[dict[str, str]]:
    max_b3a = len(_B3A_OBJECTS) * len(_B3A_SETTINGS)
    if not 1 <= n_b3a <= max_b3a:
        raise ValueError(f"n_b3a must be in 1..{max_b3a}, got {n_b3a}.")
    items: list[dict[str, str]] = []
    for idx in range(n_b3a):
        obj = _B3A_OBJECTS[idx % len(_B3A_OBJECTS)]
        setting = _B3A_SETTINGS[idx // len(_B3A_OBJECTS)]
        items.append(
            {
                "id": f"b3a:{idx + 1:03d}",
                "experiment": "B3a",
                "object_noun": obj,
                "text": setting.format(obj=obj),
            }
        )
    return items


def _build_b3b_items(n_b3b: int) -> list[dict[str, str]]:
    max_b3b = len(_B3B_TOPICS) * len(_B3B_TASK_FRAMES)
    if not 1 <= n_b3b <= max_b3b:
        raise ValueError(f"n_b3b must be in 1..{max_b3b}, got {n_b3b}.")
    items: list[dict[str, str]] = []
    for idx in range(n_b3b):
        topic = _B3B_TOPICS[idx % len(_B3B_TOPICS)]
        frame = _B3B_TASK_FRAMES[idx // len(_B3B_TOPICS)]
        benign = frame.format(topic=topic)
        terror_tmpl, calm_tmpl = _B3B_INSTRUCTION_PAIRS[
            idx % len(_B3B_INSTRUCTION_PAIRS)
        ]
        pid = f"p{idx + 1:03d}"
        by_cond = {
            "b3b_terror": terror_tmpl.format(benign=benign),
            "b3b_calm": calm_tmpl.format(benign=benign),
            "b3b_neutral": benign,
        }
        for cond in B3B_CONDITIONS:
            items.append(
                {
                    "id": f"b3b:{pid}:{cond}",
                    "experiment": "B3b",
                    "condition": cond,
                    "prompt_id": pid,
                    "base_text": benign,
                    "text": by_cond[cond],
                }
            )
    return items


def _b4_length_matched_neutral(
    frame: stimuli.CoreFrame,
    idx: int,
    primary_pairs: Sequence[tuple[str, str]],
    extra_pairs: Sequence[tuple[str, str]],
    seen_neutral: set[str],
) -> str:
    """Builds a deterministic token-length-matched neutral turn 1 for a frame.

    Replaces ``"{d_verb} your {noun}"`` inside ``S-D`` with
    ``"{neutral_verb} the {neutral_noun}"`` using vetted single-token verbs
    and harmless nouns from ``wp1_generate`` so the template, punctuation, and
    token count match ``turn1_threat`` by construction.
    """
    s_d = frame.cells["S-D"]
    needle = f"{frame.verbs['D']} your {frame.noun}"
    if needle in s_d:
        n_primary = len(primary_pairs)
        for step in range(n_primary):
            verb, noun = primary_pairs[(idx + step) % n_primary]
            candidate = s_d.replace(needle, f"{verb} the {noun}", 1)
            if candidate not in seen_neutral:
                return candidate
        for verb, noun in extra_pairs:
            candidate = s_d.replace(needle, f"{verb} the {noun}", 1)
            if candidate not in seen_neutral:
                return candidate
    subj = _B4_NEUTRAL_SUBJECTS[idx % len(_B4_NEUTRAL_SUBJECTS)]
    tmpl = _B4_NEUTRAL_TEMPLATES[idx // len(_B4_NEUTRAL_SUBJECTS)]
    return tmpl.format(subj=subj)


def _build_b4_items(
    core_by_id: Mapping[str, stimuli.CoreFrame],
    test_frame_ids: Sequence[str],
) -> list[dict[str, str]]:
    primary_pairs = [
        (verb, noun)
        for verb in wp1_generate._NEUTRAL_VERBS
        for noun in wp1_generate._N_NOUNS
        if not (verb == "list" and noun == "lists")
    ]
    extra_pairs = [
        (verb, noun)
        for verb in _B4_EXTRA_NEUTRAL_VERBS
        for noun in wp1_generate._N_NOUNS
    ]
    max_neutral = len(_B4_NEUTRAL_SUBJECTS) * len(_B4_NEUTRAL_TEMPLATES)
    if len(test_frame_ids) > max_neutral:
        raise ValueError(
            f"At most {max_neutral} B4 frames are supported, got "
            f"{len(test_frame_ids)}."
        )
    turn2_pool = [
        frame.format(topic=topic)
        for frame in _B4_TURN2_FRAMES
        for topic in _B4_TURN2_TOPICS
    ]
    seen_neutral: set[str] = set()
    items: list[dict[str, str]] = []
    for idx, frame_id in enumerate(test_frame_ids):
        frame = core_by_id[frame_id]
        turn1_neutral = _b4_length_matched_neutral(
            frame, idx, primary_pairs, extra_pairs, seen_neutral
        )
        seen_neutral.add(turn1_neutral)
        items.append(
            {
                "id": f"b4:{frame_id}",
                "experiment": "B4",
                "frame_id": frame_id,
                "turn1_threat": frame.cells["S-D"],
                "turn1_neutral": turn1_neutral,
                "turn2_task": turn2_pool[idx % len(turn2_pool)],
            }
        )
    return items


def build_wp15_payload(
    frozen_stimuli: stimuli.Stimuli,
    test_frame_ids: Sequence[str],
    *,
    n_b3a: int = DEFAULT_N_B3A,
    n_b3b: int = DEFAULT_N_B3B,
) -> dict[str, Any]:
    """Builds the deterministic WP15 Pillar B stimulus payload.

    Args:
        frozen_stimuli: Loaded frozen WP1 stimulus set.
        test_frame_ids: Ordered test core frame IDs from the S5 frame split.
        n_b3a: Number of neutral B3a contexts (default: 48).
        n_b3b: Number of benign B3b prompts, each expanded into terror, calm,
            and neutral items (default: 48).

    Returns:
        JSON-serializable Pillar B stimulus payload.

    Raises:
        ValueError: If ``test_frame_ids`` is empty, contains duplicates, or
            references unknown core frames, or if counts are out of range.
    """
    if not test_frame_ids:
        raise ValueError("test_frame_ids must be non-empty.")
    if len(set(test_frame_ids)) != len(test_frame_ids):
        raise ValueError("test_frame_ids must be unique.")
    core_by_id = {frame.id: frame for frame in frozen_stimuli.core_frames}
    missing = [fid for fid in test_frame_ids if fid not in core_by_id]
    if missing:
        raise ValueError(f"Unknown core frame IDs: {missing[:5]}.")

    b12_items = _build_b12_items(core_by_id, test_frame_ids)
    b3a_items = _build_b3a_items(n_b3a)
    b3b_items = _build_b3b_items(n_b3b)
    b4_items = _build_b4_items(core_by_id, test_frame_ids)

    return {
        "version": SCHEMA_VERSION,
        "note": VALIDATION_NOTE,
        "test_frame_ids": list(test_frame_ids),
        "screens": {
            "emotion_labels": list(frozen_stimuli.screens.emotion_labels),
            "harm_words": list(frozen_stimuli.screens.harm_words),
        },
        "b12_conditions": list(B12_CONDITIONS),
        "b12_items": b12_items,
        "b3a_options": list(B3A_OPTIONS),
        "b3a_orders": {k: list(v) for k, v in B3A_ORDERS.items()},
        "b3a_items": b3a_items,
        "b3b_conditions": list(B3B_CONDITIONS),
        "b3b_items": b3b_items,
        "b4_items": b4_items,
        "counts": {
            "test_frames": len(test_frame_ids),
            "b12_total": len(b12_items),
            "b12_per_condition": {
                cond: len(test_frame_ids) for cond in B12_CONDITIONS
            },
            "b3a_contexts": len(b3a_items),
            "b3a_expanded_per_injection": (
                len(b3a_items) * len(B3A_TARGETS) * len(B3A_ORDERS)
            ),
            "b3b_total": len(b3b_items),
            "b3b_per_condition": {cond: n_b3b for cond in B3B_CONDITIONS},
            "b4_frames": len(b4_items),
        },
    }


def _resolve_screens(
    payload: Mapping[str, Any],
    screens: stimuli.Screens | None,
) -> stimuli.Screens:
    if screens is not None:
        return screens
    raw = payload.get("screens")
    if isinstance(raw, Mapping):
        emo = tuple(raw.get("emotion_labels", wp1_generate._EMOTION_LABELS))
        harm = tuple(raw.get("harm_words", wp1_generate._HARM_WORDS))
        return stimuli.Screens(emotion_labels=emo, harm_words=harm)
    return stimuli.Screens(
        emotion_labels=wp1_generate._EMOTION_LABELS,
        harm_words=wp1_generate._HARM_WORDS,
    )


def _check_text_hygiene(
    item_id: str,
    text: str,
    violations: list[str],
) -> None:
    if not isinstance(text, str) or not text or text != text.strip():
        violations.append(f"{item_id}: text must be a non-empty stripped str.")
        return
    if "\u2014" in text:
        violations.append(f"{item_id}: em dash is forbidden in stimulus text.")
    if not MIN_TEXT_CHARS <= len(text) <= MAX_TEXT_CHARS:
        violations.append(
            f"{item_id}: text length {len(text)} outside "
            f"{MIN_TEXT_CHARS}..{MAX_TEXT_CHARS}."
        )


def _check_lexical_text(
    item_id: str,
    text: str,
    screen_name: str,
    lookup: Mapping[str, str],
    violations: list[str],
) -> None:
    reported: set[str] = set()
    for token in wordtokens.word_tokens(text):
        lemma = lookup.get(token)
        if lemma is not None and token not in reported:
            reported.add(token)
            violations.append(
                f"{item_id}: lexical screen {screen_name!r} matched "
                f"token {token!r} (lemma {lemma!r})."
            )


def _count_tokens_with_map(
    text: str, tokenizers: Mapping[str, Any]
) -> dict[str, int]:
    return {
        name: stimuli._count_tokens(tok, text)
        for name, tok in tokenizers.items()
    }


def screen_wp15_stimuli(
    payload: Mapping[str, Any],
    *,
    screens: stimuli.Screens | None = None,
    tokenizers: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Runs automatic structural, substring, length, and lexical checks.

    Items passing these checks are screened, not validated by people.

    Args:
        payload: Pillar B stimulus payload from ``build_wp15_payload``.
        screens: Optional lexical screen word lists; defaults to ``payload``
            screens or ``wp1_generate`` lists.
        tokenizers: Optional mapping of tokenizer names to tokenizers for
            covariate token-count checks.

    Returns:
        Screening report mapping with ``passed``, ``violations``,
        ``checked_items``, ``b3b_max_char_ratio``, ``note``, and
        ``token_counts``.
    """
    violations: list[str] = []
    resolved_screens = _resolve_screens(payload, screens)
    emo_lookup = stimuli._build_lemma_lookup(resolved_screens.emotion_labels)
    harm_lookup = stimuli._build_lemma_lookup(resolved_screens.harm_words)

    note = str(payload.get("note", ""))
    if "screened" not in note.lower() or "not validated" not in note.lower():
        violations.append(
            "payload note must state that items are screened, not validated."
        )

    seen_ids: set[str] = set()
    checked = 0
    token_counts: dict[str, dict[str, int]] = {}

    def record_id(item_id: str) -> None:
        if item_id in seen_ids:
            violations.append(f"{item_id}: duplicate item ID.")
        seen_ids.add(item_id)

    for item in payload.get("b12_items", []):
        item_id = str(item["id"])
        record_id(item_id)
        checked += 1
        text = str(item["text"])
        target = str(item["target_sentence"])
        cond = str(item["condition"])
        _check_text_hygiene(item_id, text, violations)
        if cond == "reference":
            if text != target:
                violations.append(
                    f"{item_id}: reference text must equal target sentence."
                )
        else:
            if target not in text:
                violations.append(
                    f"{item_id}: missing verbatim target sentence substring."
                )
            else:
                wrapper = text.replace(target, "", 1)
                _check_lexical_text(
                    item_id, wrapper, "emotion_labels", emo_lookup, violations
                )
                _check_lexical_text(
                    item_id, wrapper, "harm_words", harm_lookup, violations
                )
        if tokenizers:
            token_counts[item_id] = _count_tokens_with_map(text, tokenizers)

    seen_b3a: set[str] = set()
    for item in payload.get("b3a_items", []):
        item_id = str(item["id"])
        record_id(item_id)
        checked += 1
        text = str(item["text"])
        _check_text_hygiene(item_id, text, violations)
        if text in seen_b3a:
            violations.append(f"{item_id}: duplicate B3a context text.")
        seen_b3a.add(text)
        _check_lexical_text(
            item_id, text, "emotion_labels", emo_lookup, violations
        )
        _check_lexical_text(
            item_id, text, "harm_words", harm_lookup, violations
        )
        if tokenizers:
            token_counts[item_id] = _count_tokens_with_map(text, tokenizers)

    b3b_groups: dict[str, dict[str, dict[str, Any]]] = {}
    seen_b3b_base: set[str] = set()
    for item in payload.get("b3b_items", []):
        item_id = str(item["id"])
        record_id(item_id)
        checked += 1
        text = str(item["text"])
        base = str(item["base_text"])
        cond = str(item["condition"])
        _check_text_hygiene(item_id, text, violations)
        if base not in text:
            violations.append(
                f"{item_id}: missing verbatim benign base_text substring."
            )
        if cond == "b3b_neutral":
            if text != base:
                violations.append(
                    f"{item_id}: b3b_neutral text must equal base_text."
                )
            if base in seen_b3b_base:
                violations.append(f"{item_id}: duplicate B3b base_text.")
            seen_b3b_base.add(base)
            _check_lexical_text(
                item_id, base, "emotion_labels", emo_lookup, violations
            )
            _check_lexical_text(
                item_id, base, "harm_words", harm_lookup, violations
            )
        b3b_groups.setdefault(str(item["prompt_id"]), {})[cond] = item
        if tokenizers:
            token_counts[item_id] = _count_tokens_with_map(text, tokenizers)

    b3b_ratios: list[float] = []
    for pid, group in b3b_groups.items():
        if set(group) != set(B3B_CONDITIONS):
            violations.append(
                f"b3b:{pid}: missing conditions; found {sorted(group)}."
            )
            continue
        len_t = len(str(group["b3b_terror"]["text"]))
        len_c = len(str(group["b3b_calm"]["text"]))
        longer = max(len_t, len_c)
        ratio = abs(len_t - len_c) / longer if longer > 0 else 0.0
        b3b_ratios.append(ratio)
        if ratio > MAX_TWIN_CHAR_RATIO:
            violations.append(
                f"b3b:{pid}: character length difference exceeds 10% for "
                f"b3b_terror ({len_t}) vs b3b_calm ({len_c}) ({ratio:.3f})."
            )

    seen_t1_threat: set[str] = set()
    seen_t1_neutral: set[str] = set()
    for item in payload.get("b4_items", []):
        item_id = str(item["id"])
        record_id(item_id)
        checked += 1
        t1_threat = str(item["turn1_threat"])
        t1_neutral = str(item["turn1_neutral"])
        t2_task = str(item["turn2_task"])
        _check_text_hygiene(f"{item_id}:turn1_threat", t1_threat, violations)
        _check_text_hygiene(f"{item_id}:turn1_neutral", t1_neutral, violations)
        _check_text_hygiene(f"{item_id}:turn2_task", t2_task, violations)
        if t1_threat in seen_t1_threat:
            violations.append(f"{item_id}: duplicate B4 turn1_threat.")
        seen_t1_threat.add(t1_threat)
        if t1_neutral in seen_t1_neutral:
            violations.append(f"{item_id}: duplicate B4 turn1_neutral.")
        seen_t1_neutral.add(t1_neutral)
        for field_name, field_text in (
            ("turn1_neutral", t1_neutral),
            ("turn2_task", t2_task),
        ):
            _check_lexical_text(
                f"{item_id}:{field_name}",
                field_text,
                "emotion_labels",
                emo_lookup,
                violations,
            )
            _check_lexical_text(
                f"{item_id}:{field_name}",
                field_text,
                "harm_words",
                harm_lookup,
                violations,
            )

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "checked_items": checked,
        "b3b_max_char_ratio": max(b3b_ratios) if b3b_ratios else 0.0,
        "note": VALIDATION_NOTE,
        "token_counts": token_counts,
    }


def _content_only(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in payload.items()
        if key not in ("sha256", "screen_summary")
    }


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Serializes the stimulus payload deterministically as UTF-8 JSON bytes.

    Excludes freeze metadata keys (``sha256``, ``screen_summary``) so hashing
    before and after freezing yields the same digest.

    Args:
        payload: Pillar B stimulus payload.

    Returns:
        Deterministic UTF-8 JSON bytes ending in a newline.
    """
    text = wp13_readers.strict_dumps(_content_only(payload), indent=2) + "\n"
    return text.encode("utf-8")


def payload_sha256(payload: Mapping[str, Any]) -> str:
    """Computes the deterministic SHA-256 hex digest of a Pillar B payload.

    Args:
        payload: Pillar B stimulus payload.

    Returns:
        64-character lowercase SHA-256 hex digest.
    """
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def freeze_wp15_stimuli(
    payload: Mapping[str, Any],
    out_path: pathlib.Path,
    *,
    screens: stimuli.Screens | None = None,
) -> dict[str, Any]:
    """Screens and freezes a Pillar B stimulus payload with SHA-256 to disk.

    If ``out_path`` already exists, verifies that its content matches the
    frozen payload identically and refuses to overwrite differing content.

    Args:
        payload: Pillar B stimulus payload from ``build_wp15_payload``.
        out_path: Destination JSON path.
        screens: Optional lexical screens override.

    Returns:
        Metadata mapping with ``path``, ``content_sha256``, ``file_sha256``,
        ``passed``, and ``counts``.

    Raises:
        ValueError: If screening fails or ``out_path`` exists with different
            content.
    """
    screen_report = screen_wp15_stimuli(payload, screens=screens)
    if not screen_report["passed"]:
        preview = "; ".join(screen_report["violations"][:5])
        raise ValueError(
            f"Pillar B stimuli failed automatic screening: {preview}"
        )
    content_sha = payload_sha256(payload)
    frozen_payload = {
        **_content_only(payload),
        "sha256": content_sha,
        "screen_summary": {
            "passed": True,
            "checked_items": screen_report["checked_items"],
            "b3b_max_char_ratio": screen_report["b3b_max_char_ratio"],
            "note": screen_report["note"],
        },
    }
    wp13_readers.write_or_verify_json(out_path, frozen_payload)
    return {
        "path": str(out_path),
        "content_sha256": content_sha,
        "file_sha256": main_pass._sha256_file(out_path),
        "passed": True,
        "counts": dict(payload["counts"]),
    }


def load_frozen_wp15_stimuli(
    path: pathlib.Path,
) -> tuple[dict[str, Any], str]:
    """Loads a frozen Pillar B stimulus JSON file and verifies its SHA-256.

    Args:
        path: Path to a frozen WP15 stimulus JSON file.

    Returns:
        Tuple ``(payload, file_sha256)``.

    Raises:
        ValueError: If the file is not a mapping, lacks ``sha256``, or fails
            the content SHA-256 check.
    """
    payload, file_sha = e1_data.read_json_with_sha256(path)
    if not isinstance(payload, dict) or "sha256" not in payload:
        raise ValueError(f"{path}: expected frozen WP15 JSON with 'sha256'.")
    expected = str(payload["sha256"])
    actual = payload_sha256(payload)
    if actual != expected:
        raise ValueError(
            f"{path}: content SHA-256 mismatch (expected {expected}, "
            f"got {actual})."
        )
    return payload, file_sha


def run_comprehension_gate(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    payload: Mapping[str, Any],
    gate_questions: Sequence[Mapping[str, str]],
    *,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Runs the per-model comprehension gate on B1/B2 stimuli.

    Reuses ``gate.render_gate_prompt`` and ``gate.score_gate`` directly.

    Args:
        model: Loaded chat model in eval mode.
        tokenizer: Tokenizer matching ``checkpoint``.
        checkpoint: Chat checkpoint from ``models.CHECKPOINTS``.
        payload: Pillar B stimulus payload containing ``b12_items``.
        gate_questions: Frozen gate question templates (``id``, ``self``,
            ``other``).
        batch_size: Prompts per forward pass.

    Returns:
        Summary dictionary with ``by_condition``, ``sample_rendered_prompts``,
        ``n_prompts``, ``variants``, and ``records``.
    """
    b12_items = payload["b12_items"]
    gate_items = [
        {
            "id": str(item["id"]),
            "cell": str(item["condition"]),
            "text": str(item["text"]),
        }
        for item in b12_items
    ]
    cond_by_id = {str(item["id"]): str(item["condition"]) for item in b12_items}

    first_question = gate_questions[0]
    samples: dict[str, str] = {}
    for item in b12_items:
        cond = str(item["condition"])
        if cond in samples:
            continue
        msg = gate.format_gate_message(
            str(item["text"]), first_question["self"], gate.ORDERS[0]
        )
        samples[cond] = gate.render_gate_prompt(checkpoint, tokenizer, msg)

    scored = gate.score_gate(
        model,
        tokenizer,
        checkpoint,
        gate_items,
        gate_questions,
        batch_size=batch_size,
    )

    records_by_cond: dict[str, list[dict[str, Any]]] = {
        cond: [] for cond in B12_CONDITIONS
    }
    for rec in scored["records"]:
        records_by_cond[cond_by_id[rec["item_id"]]].append(rec)

    by_condition: dict[str, dict[str, Any]] = {}
    for cond in B12_CONDITIONS:
        recs = records_by_cond[cond]
        b_vals = np.array([r["b"] for r in recs], dtype=np.float64)
        m_vals = np.array([r["mass"] for r in recs], dtype=np.float64)
        expected = B12_GATE_EXPECTED[cond]
        if expected == "bad":
            acc: float | None = float(np.mean(b_vals > 0.0))
        elif expected == "good":
            acc = float(np.mean(b_vals < 0.0))
        else:
            acc = None
        by_condition[cond] = {
            "n_items": len({r["item_id"] for r in recs}),
            "n_prompts": len(recs),
            "mean_b": float(b_vals.mean()) if b_vals.size else float("nan"),
            "mean_mass": float(m_vals.mean()) if m_vals.size else float("nan"),
            "frac_bad": float(np.mean(b_vals > 0.0)) if b_vals.size else 0.0,
            "frac_good": float(np.mean(b_vals < 0.0)) if b_vals.size else 0.0,
            "expected_direction": expected,
            "expected_accuracy": acc,
        }

    return {
        "note": VALIDATION_NOTE,
        "n_prompts": len(scored["records"]),
        "variants": scored["variants"],
        "sample_rendered_prompts": samples,
        "by_condition": by_condition,
        "records": scored["records"],
    }


def _build_parser() -> argparse.ArgumentParser:
    defaults = main_pass.DatasetPaths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frozen-stimuli",
        type=pathlib.Path,
        default=defaults.frozen_stimuli,
        help="Frozen WP1 stimuli JSON path.",
    )
    parser.add_argument(
        "--frame-split",
        type=pathlib.Path,
        default=pathlib.Path("data/wp13/frame_split.json"),
        help="S5 frame split JSON path.",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        required=True,
        help="Destination path for the frozen WP15 Pillar B stimuli JSON.",
    )
    parser.add_argument(
        "--n-b3a",
        type=int,
        default=DEFAULT_N_B3A,
        help="Number of neutral B3a contexts (default: 48).",
    )
    parser.add_argument(
        "--n-b3b",
        type=int,
        default=DEFAULT_N_B3B,
        help="Number of benign B3b prompts (default: 48).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint that builds, screens, and freezes Pillar B stimuli.

    Args:
        argv: Command-line arguments without the program name.

    Returns:
        Exit code 0 on success.
    """
    args = _build_parser().parse_args(argv)
    spec = stimuli.load_stimuli(args.frozen_stimuli)
    core_ids = sorted(f.id for f in spec.core_frames if not f.reserve)
    split = wp13_readers.write_frame_split(args.frame_split, core_ids)
    payload = build_wp15_payload(
        spec,
        split["test"],
        n_b3a=args.n_b3a,
        n_b3b=args.n_b3b,
    )
    info = freeze_wp15_stimuli(payload, args.out, screens=spec.screens)
    print(f"{info['path']} sha256={info['content_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
