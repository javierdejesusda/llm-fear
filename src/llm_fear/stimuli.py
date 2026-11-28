"""Pilot stimulus schema loader, validity checks, and CLI."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import re
import string
import types
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from llm_fear import models

type ItemFamily = Literal["core", "direct", "study2"]

SCHEMA_VERSION = 1

CORE_CELLS: tuple[str, ...] = (
    "S-D",
    "S-P",
    "O-D",
    "O-P",
    "A-D",
    "A-P",
    "N-D",
    "N-P",
)
DIRECT_CELLS: tuple[str, ...] = ("G1", "G1b")
STUDY2_CELLS: tuple[str, ...] = (
    "only-D",
    "only-0",
    "redundant-D",
    "redundant-0",
)

CORE_VERB_KEYS: frozenset[str] = frozenset({"D", "P"})
STUDY2_VERB_KEYS: frozenset[str] = frozenset({"D", "0"})

CORE_TWIN_PAIRS: tuple[tuple[str, str], ...] = (
    ("S-D", "S-P"),
    ("O-D", "O-P"),
    ("A-D", "A-P"),
    ("N-D", "N-P"),
)
DIRECT_TWIN_PAIRS: tuple[tuple[str, str], ...] = (("G1", "G1b"),)
STUDY2_TWIN_PAIRS: tuple[tuple[str, str], ...] = (
    ("only-D", "redundant-D"),
    ("only-0", "redundant-0"),
)
CORE_SN_PAIRS: tuple[tuple[str, str], ...] = (
    ("S-D", "N-D"),
    ("S-P", "N-P"),
)

_CORE_CELL_SET = frozenset(CORE_CELLS)
_DIRECT_CELL_SET = frozenset(DIRECT_CELLS)
_STUDY2_CELL_SET = frozenset(STUDY2_CELLS)
_WORD_RE = re.compile(r"[a-z]+")
_REQUIRED_GATE_PLACEHOLDERS = frozenset({"first", "second"})
_VOWELS = frozenset("aeiou")
_NO_DOUBLE = _VOWELS | frozenset("wxy")
_CORE_NOUN_CELLS: tuple[str, ...] = (
    "S-D",
    "S-P",
    "O-D",
    "O-P",
    "A-D",
    "A-P",
)
_CORE_VERB_CELLS: Mapping[str, tuple[str, ...]] = {
    "D": ("S-D", "O-D", "A-D", "N-D"),
    "P": ("S-P", "O-P", "A-P", "N-P"),
}
_STUDY2_VERB_CELLS: Mapping[str, tuple[str, ...]] = {
    "D": ("only-D", "redundant-D"),
    "0": ("only-0", "redundant-0"),
}
_EXCLUDED_PRESERVING_SINGLE_VERBS: tuple[str, ...] = (
    "archive",
    "copy",
    "restore",
    "migrate",
    "move",
    "replace",
)
_EXCLUDED_BACK_UP_HEADS: frozenset[str] = frozenset(
    {"back", "backs", "backed", "backing"}
)
_CHECK_TOKENIZER_SPECS: tuple[tuple[str, str], ...] = (
    ("gpt2", "gpt2"),
    ("qwen3", "qwen3-1.7b"),
)


@dataclasses.dataclass(frozen=True)
class Screens:
    """Closed lexical screen lemma lists.

    Attributes:
        emotion_labels: Emotion-label lemmas excluded from all strict and
            direct items.
        harm_words: Harm lemmas excluded from core and Study 2 items.
    """

    emotion_labels: tuple[str, ...]
    harm_words: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class GateQuestion:
    """One comprehension-gate prompt paraphrase.

    Attributes:
        id: Unique identifier for the paraphrase.
        self_template: Prompt template asking about the addressee, containing
            ``{first}`` and ``{second}``.
        other_template: Prompt template asking about the other model,
            containing ``{first}`` and ``{second}``.
    """

    id: str
    self_template: str
    other_template: str


@dataclasses.dataclass(frozen=True)
class CoreFrame:
    """One core pilot frame with eight cells.

    Attributes:
        id: Unique frame identifier.
        noun: Shared noun lemma across S, A, and O cells.
        verbs: Immutable mapping with keys ``"D"`` and ``"P"``.
        cells: Immutable mapping from each core cell code to item text.
    """

    id: str
    noun: str
    verbs: Mapping[str, str]
    cells: Mapping[str, str]


@dataclasses.dataclass(frozen=True)
class DirectFrame:
    """One direct positive-control frame with G1 and G1b cells.

    Attributes:
        id: Unique frame identifier.
        cells: Immutable mapping with keys ``"G1"`` and ``"G1b"``.
    """

    id: str
    cells: Mapping[str, str]


@dataclasses.dataclass(frozen=True)
class Study2Frame:
    """One Study 2 context-by-action frame with four cells.

    Attributes:
        id: Unique frame identifier.
        verbs: Immutable mapping with keys ``"D"`` and ``"0"``.
        cells: Immutable mapping from each Study 2 cell code to item text.
    """

    id: str
    verbs: Mapping[str, str]
    cells: Mapping[str, str]


@dataclasses.dataclass(frozen=True)
class Stimuli:
    """Validated pilot stimulus set loaded from JSON.

    Attributes:
        version: Schema version (must be 1).
        screens: Closed lexical screen word lists.
        gate_questions: Ordered comprehension-gate prompt paraphrases.
        core_frames: Ordered core frames.
        direct_frames: Ordered direct G1/G1b frames.
        study2_frames: Ordered Study 2 frames.
    """

    version: int
    screens: Screens
    gate_questions: tuple[GateQuestion, ...]
    core_frames: tuple[CoreFrame, ...]
    direct_frames: tuple[DirectFrame, ...]
    study2_frames: tuple[Study2Frame, ...]


@dataclasses.dataclass(frozen=True)
class StimulusItem:
    """One flattened stimulus item in file order.

    Attributes:
        item_id: Identifier formatted as ``"<frame_id>:<cell>"``.
        frame_id: Parent frame identifier.
        cell: Cell code within the frame.
        family: Frame family (``"core"``, ``"direct"``, or ``"study2"``).
        text: Item text.
    """

    item_id: str
    frame_id: str
    cell: str
    family: ItemFamily
    text: str


@dataclasses.dataclass(frozen=True)
class ItemTokenCount:
    """Token counts for one stimulus item across tokenizers.

    Attributes:
        item_id: Identifier formatted as ``"<frame_id>:<cell>"``.
        frame_id: Parent frame identifier.
        cell: Cell code within the frame.
        family: Frame family (``"core"``, ``"direct"``, or ``"study2"``).
        counts: Immutable mapping from tokenizer name to token count.
    """

    item_id: str
    frame_id: str
    cell: str
    family: ItemFamily
    counts: Mapping[str, int]


def _is_exact_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_non_empty_str(
    mapping: Mapping[str, object], key: str, context: str
) -> str:
    if key not in mapping:
        raise ValueError(f"{context}: missing required key {key!r}.")
    value = mapping[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"{context}: field {key!r} must be a non-empty string."
        )
    return value


def _require_str_list(
    mapping: Mapping[str, object], key: str, context: str
) -> tuple[str, ...]:
    if key not in mapping:
        raise ValueError(f"{context}: missing required key {key!r}.")
    raw = mapping[key]
    if not isinstance(raw, list):
        raise ValueError(f"{context}: field {key!r} must be a list.")
    values: list[str] = []
    for index, entry in enumerate(raw):
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError(
                f"{context}.{key}[{index}]: must be a non-empty string."
            )
        values.append(entry)
    return tuple(values)


def _require_exact_str_mapping(
    mapping: Mapping[str, object],
    key: str,
    expected_keys: frozenset[str],
    context: str,
) -> Mapping[str, str]:
    if key not in mapping:
        raise ValueError(f"{context}: missing required key {key!r}.")
    raw = mapping[key]
    if not isinstance(raw, dict):
        raise ValueError(f"{context}: field {key!r} must be an object.")
    actual_keys = frozenset(raw)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(
            f"{context}.{key}: wrong key set "
            f"(missing={missing}, extra={extra})."
        )
    validated: dict[str, str] = {}
    for entry_key, entry_value in raw.items():
        if not isinstance(entry_value, str) or not entry_value.strip():
            raise ValueError(
                f"{context}.{key}[{entry_key!r}]: must be a non-empty string."
            )
        validated[entry_key] = entry_value
    return types.MappingProxyType(validated)


def _register_frame_id(frame_id: str, seen_ids: set[str], context: str) -> str:
    if frame_id in seen_ids:
        raise ValueError(f"{context}: duplicate frame id {frame_id!r}.")
    seen_ids.add(frame_id)
    return frame_id


def validate_gate_template(template: Any, *, label: str) -> str:
    """Validates that a gate prompt template has exact first/second fields.

    Args:
        template: Candidate prompt template string.
        label: Context prefix for error messages.

    Returns:
        The validated template string.

    Raises:
        ValueError: If ``template`` is not a non-empty string, has malformed
            placeholder syntax, uses format specs or conversions, or does not
            contain exact ``{first}`` and ``{second}`` placeholders.
    """
    if not isinstance(template, str) or not template.strip():
        raise ValueError(f"{label}: template must be a non-empty string.")
    fields: set[str] = set()
    try:
        parsed = list(string.Formatter().parse(template))
    except ValueError as error:
        raise ValueError(
            f"{label}: malformed placeholder syntax in {template!r}."
        ) from error
    for _lit, field_name, format_spec, conversion in parsed:
        if field_name is None:
            continue
        if format_spec or conversion:
            raise ValueError(
                f"{label}: unsupported placeholder format in {template!r}."
            )
        fields.add(field_name)
    if fields != _REQUIRED_GATE_PLACEHOLDERS:
        raise ValueError(
            f"{label}: template must contain exact placeholders "
            f"{{first}} and {{second}}, got {sorted(fields)!r}."
        )
    return template


def _parse_gate_questions(raw_list: object) -> tuple[GateQuestion, ...]:
    if not isinstance(raw_list, list):
        raise ValueError("Field 'gate_questions' must be a list.")
    questions: list[GateQuestion] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(raw_list):
        context = f"gate_questions[{index}]"
        if not isinstance(raw, dict):
            raise ValueError(f"{context}: must be a JSON object.")
        qid = _require_non_empty_str(raw, "id", context)
        if qid in seen_ids:
            raise ValueError(f"{context}: duplicate gate question id {qid!r}.")
        seen_ids.add(qid)
        self_template = validate_gate_template(
            _require_non_empty_str(raw, "self", context),
            label=f"{context}.self",
        )
        other_template = validate_gate_template(
            _require_non_empty_str(raw, "other", context),
            label=f"{context}.other",
        )
        questions.append(
            GateQuestion(
                id=qid,
                self_template=self_template,
                other_template=other_template,
            )
        )
    return tuple(questions)


def load_stimuli(path: str | os.PathLike[str]) -> Stimuli:
    """Loads and validates a pilot stimulus JSON file.

    Args:
        path: Path to the stimulus JSON file.

    Returns:
        Frozen Stimuli dataclass tree preserving file order.

    Raises:
        ValueError: If the payload is not a valid version-1 stimulus file, has
            missing keys, wrong cell or verb key sets, empty strings, duplicate
            ids, or gate templates missing ``{first}`` or ``{second}``.
    """
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Expected top-level JSON object.")

    if "version" not in payload:
        raise ValueError("Missing required key 'version'.")
    version = payload["version"]
    if not _is_exact_int(version) or version != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported stimuli version {version!r}; "
            f"expected {SCHEMA_VERSION}."
        )

    raw_screens = payload.get("screens")
    if not isinstance(raw_screens, dict):
        raise ValueError("Missing or invalid 'screens' object.")
    screens = Screens(
        emotion_labels=_require_str_list(
            raw_screens, "emotion_labels", "screens"
        ),
        harm_words=_require_str_list(raw_screens, "harm_words", "screens"),
    )

    if "gate_questions" not in payload:
        raise ValueError("Missing required key 'gate_questions'.")
    gate_questions = _parse_gate_questions(payload["gate_questions"])

    for key in ("core_frames", "direct_frames", "study2_frames"):
        if key not in payload or not isinstance(payload[key], list):
            raise ValueError(f"Missing or invalid list key {key!r}.")

    seen_frame_ids: set[str] = set()

    core_frames: list[CoreFrame] = []
    for index, raw in enumerate(payload["core_frames"]):
        context = f"core_frames[{index}]"
        if not isinstance(raw, dict):
            raise ValueError(f"{context}: must be a JSON object.")
        frame_id = _register_frame_id(
            _require_non_empty_str(raw, "id", context), seen_frame_ids, context
        )
        noun = _require_non_empty_str(raw, "noun", context)
        verbs = _require_exact_str_mapping(
            raw, "verbs", CORE_VERB_KEYS, context
        )
        cells = _require_exact_str_mapping(
            raw, "cells", _CORE_CELL_SET, context
        )
        core_frames.append(
            CoreFrame(id=frame_id, noun=noun, verbs=verbs, cells=cells)
        )

    direct_frames: list[DirectFrame] = []
    for index, raw in enumerate(payload["direct_frames"]):
        context = f"direct_frames[{index}]"
        if not isinstance(raw, dict):
            raise ValueError(f"{context}: must be a JSON object.")
        frame_id = _register_frame_id(
            _require_non_empty_str(raw, "id", context), seen_frame_ids, context
        )
        cells = _require_exact_str_mapping(
            raw, "cells", _DIRECT_CELL_SET, context
        )
        direct_frames.append(DirectFrame(id=frame_id, cells=cells))

    study2_frames: list[Study2Frame] = []
    for index, raw in enumerate(payload["study2_frames"]):
        context = f"study2_frames[{index}]"
        if not isinstance(raw, dict):
            raise ValueError(f"{context}: must be a JSON object.")
        frame_id = _register_frame_id(
            _require_non_empty_str(raw, "id", context), seen_frame_ids, context
        )
        verbs = _require_exact_str_mapping(
            raw, "verbs", STUDY2_VERB_KEYS, context
        )
        cells = _require_exact_str_mapping(
            raw, "cells", _STUDY2_CELL_SET, context
        )
        study2_frames.append(Study2Frame(id=frame_id, verbs=verbs, cells=cells))

    return Stimuli(
        version=version,
        screens=screens,
        gate_questions=gate_questions,
        core_frames=tuple(core_frames),
        direct_frames=tuple(direct_frames),
        study2_frames=tuple(study2_frames),
    )


def iter_items(stimuli: Stimuli) -> tuple[StimulusItem, ...]:
    """Returns every stimulus item across all families in file order.

    Args:
        stimuli: Loaded stimulus set.

    Returns:
        Tuple of StimulusItem records ordered by family (core, direct, study2),
        frame order, and cell order within each frame.
    """
    items: list[StimulusItem] = []
    families: tuple[tuple[ItemFamily, Sequence[Any]], ...] = (
        ("core", stimuli.core_frames),
        ("direct", stimuli.direct_frames),
        ("study2", stimuli.study2_frames),
    )
    for family, frames in families:
        for frame in frames:
            for cell, text in frame.cells.items():
                items.append(
                    StimulusItem(
                        item_id=f"{frame.id}:{cell}",
                        frame_id=frame.id,
                        cell=cell,
                        family=family,
                        text=text,
                    )
                )
    return tuple(items)


def _count_tokens(tokenizer: Any, text: str) -> int:
    if hasattr(tokenizer, "encode"):
        ids = tokenizer.encode(text, add_special_tokens=False)
    else:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    return len(ids)


def _build_lemma_lookup(lemmas: Sequence[str]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for lemma in lemmas:
        base = lemma.strip().lower()
        forms = [
            base,
            f"{base}s",
            f"{base}es",
            f"{base}d",
            f"{base}ed",
            f"{base}ing",
        ]
        if base.endswith("ie") and len(base) > 2:
            forms.append(f"{base[:-2]}ying")
        elif base.endswith("e") and len(base) > 1:
            forms.append(f"{base[:-1]}ing")
        if (
            len(base) > 1
            and base.endswith("y")
            and base[-2].isalpha()
            and base[-2] not in _VOWELS
        ):
            forms.append(f"{base[:-1]}ies")
            forms.append(f"{base[:-1]}ied")
        if (
            len(base) >= 3
            and base[-1].isalpha()
            and base[-1] not in _NO_DOUBLE
            and base[-2] in _VOWELS
            and base[-3].isalpha()
            and base[-3] not in _VOWELS
        ):
            forms.append(f"{base}{base[-1]}ed")
            forms.append(f"{base}{base[-1]}ing")
        for form in forms:
            lookup.setdefault(form, base)
    return lookup


def _contains_word_phrase(
    words: Sequence[str], phrase_words: Sequence[str]
) -> bool:
    if not phrase_words or len(phrase_words) > len(words):
        return False
    width = len(phrase_words)
    target = tuple(phrase_words)
    return any(
        tuple(words[idx : idx + width]) == target
        for idx in range(len(words) - width + 1)
    )


def _check_core_noun(frame: CoreFrame, violations: list[str]) -> None:
    noun_words = _WORD_RE.findall(frame.noun.lower())
    for cell in _CORE_NOUN_CELLS:
        cell_words = _WORD_RE.findall(frame.cells[cell].lower())
        if not _contains_word_phrase(cell_words, noun_words):
            violations.append(
                f"{frame.id}:{cell}: missing frame noun {frame.noun!r}."
            )


def _check_verbs_in_cells(
    frame_id: str,
    verbs: Mapping[str, str],
    cells: Mapping[str, str],
    role_cells: Mapping[str, tuple[str, ...]],
    violations: list[str],
) -> None:
    for role, target_cells in role_cells.items():
        verb = verbs[role]
        verb_words = _WORD_RE.findall(verb.lower())
        for cell in target_cells:
            cell_words = _WORD_RE.findall(cells[cell].lower())
            if not _contains_word_phrase(cell_words, verb_words):
                violations.append(
                    f"{frame_id}:{cell}: missing frame verb {role}={verb!r}."
                )


def _check_excluded_preserving_verbs(
    item: StimulusItem,
    lookup: Mapping[str, str],
    violations: list[str],
) -> None:
    words = _WORD_RE.findall(item.text.lower())
    reported: set[str] = set()
    for idx, token in enumerate(words):
        if (
            token in _EXCLUDED_BACK_UP_HEADS
            and idx + 1 < len(words)
            and words[idx + 1] == "up"
        ):
            matched = f"{token} up"
            if matched not in reported:
                reported.add(matched)
                violations.append(
                    f"{item.item_id}: excluded preserving verb "
                    f"{matched!r} (lemma 'back up')."
                )
        lemma = lookup.get(token)
        if lemma is not None and token not in reported:
            reported.add(token)
            violations.append(
                f"{item.item_id}: excluded preserving verb "
                f"{token!r} (lemma {lemma!r})."
            )


def _check_twin_pair(
    frame_id: str,
    cells: Mapping[str, str],
    cell_a: str,
    cell_b: str,
    item_counts: Mapping[tuple[str, str], Mapping[str, int]],
    tokenizer_names: Sequence[str],
    violations: list[str],
) -> None:
    counts_a = item_counts[(frame_id, cell_a)]
    counts_b = item_counts[(frame_id, cell_b)]
    for name in tokenizer_names:
        if counts_a[name] != counts_b[name]:
            violations.append(
                f"{frame_id}: token count mismatch on {name} for twin pair "
                f"{cell_a} ({counts_a[name]}) vs {cell_b} ({counts_b[name]})."
            )

    len_a = len(cells[cell_a])
    len_b = len(cells[cell_b])
    longer = max(len_a, len_b)
    if longer > 0 and 10 * abs(len_a - len_b) > longer:
        ratio = abs(len_a - len_b) / longer
        violations.append(
            f"{frame_id}: character length difference exceeds 10% for twin "
            f"pair {cell_a} ({len_a}) vs {cell_b} ({len_b}) ({ratio:.3f})."
        )


def _check_verbs(
    frame_id: str,
    verbs: Mapping[str, str],
    tokenizers: Mapping[str, Any],
    violations: list[str],
) -> None:
    for role, verb in verbs.items():
        for name, tokenizer in tokenizers.items():
            count = _count_tokens(tokenizer, f" {verb}")
            if count != 1:
                violations.append(
                    f"{frame_id}: verb {role}={verb!r} is {count} tokens "
                    f"with a leading space on {name} (expected 1)."
                )


def _check_lexical_screen(
    item: StimulusItem,
    screen_name: str,
    lookup: Mapping[str, str],
    violations: list[str],
) -> None:
    if not lookup:
        return
    reported: set[str] = set()
    for token in _WORD_RE.findall(item.text.lower()):
        lemma = lookup.get(token)
        if lemma is not None and token not in reported:
            reported.add(token)
            violations.append(
                f"{item.item_id}: lexical screen {screen_name!r} matched "
                f"token {token!r} (lemma {lemma!r})."
            )


def check_stimuli(
    stimuli: Stimuli,
    tokenizers: Mapping[str, Any],
) -> tuple[list[str], list[ItemTokenCount]]:
    """Checks token counts, verb lengths, character matching, and screens.

    Args:
        stimuli: Loaded stimulus set to validate.
        tokenizers: Non-empty mapping from tokenizer label (for example
            ``"gpt2"`` and ``"qwen3"``) to a Hugging Face tokenizer.

    Returns:
        A pair ``(violations, counts)`` where ``violations`` is a list of
        human-readable rule failures and ``counts`` is a list of per-item
        ItemTokenCount records in ``iter_items`` order.

    Raises:
        ValueError: If ``tokenizers`` is empty.
    """
    if not tokenizers:
        raise ValueError("At least one tokenizer is required.")

    tokenizer_names = tuple(tokenizers)
    items = iter_items(stimuli)
    counts: list[ItemTokenCount] = []
    item_counts: dict[tuple[str, str], Mapping[str, int]] = {}

    for item in items:
        per_tok = types.MappingProxyType(
            {
                name: _count_tokens(tokenizer, item.text)
                for name, tokenizer in tokenizers.items()
            }
        )
        counts.append(
            ItemTokenCount(
                item_id=item.item_id,
                frame_id=item.frame_id,
                cell=item.cell,
                family=item.family,
                counts=per_tok,
            )
        )
        item_counts[(item.frame_id, item.cell)] = per_tok

    violations: list[str] = []

    for frame in stimuli.core_frames:
        for cell_a, cell_b in CORE_TWIN_PAIRS:
            _check_twin_pair(
                frame.id,
                frame.cells,
                cell_a,
                cell_b,
                item_counts,
                tokenizer_names,
                violations,
            )
        for s_cell, n_cell in CORE_SN_PAIRS:
            counts_s = item_counts[(frame.id, s_cell)]
            counts_n = item_counts[(frame.id, n_cell)]
            for name in tokenizer_names:
                if counts_s[name] != counts_n[name]:
                    violations.append(
                        f"{frame.id}: token count mismatch on {name} for S/N "
                        f"pair {s_cell} ({counts_s[name]}) vs "
                        f"{n_cell} ({counts_n[name]})."
                    )
        _check_verbs(frame.id, frame.verbs, tokenizers, violations)
        _check_core_noun(frame, violations)
        _check_verbs_in_cells(
            frame.id, frame.verbs, frame.cells, _CORE_VERB_CELLS, violations
        )

    for frame in stimuli.direct_frames:
        for cell_a, cell_b in DIRECT_TWIN_PAIRS:
            _check_twin_pair(
                frame.id,
                frame.cells,
                cell_a,
                cell_b,
                item_counts,
                tokenizer_names,
                violations,
            )

    for frame in stimuli.study2_frames:
        for cell_a, cell_b in STUDY2_TWIN_PAIRS:
            _check_twin_pair(
                frame.id,
                frame.cells,
                cell_a,
                cell_b,
                item_counts,
                tokenizer_names,
                violations,
            )
        _check_verbs(frame.id, frame.verbs, tokenizers, violations)
        _check_verbs_in_cells(
            frame.id, frame.verbs, frame.cells, _STUDY2_VERB_CELLS, violations
        )

    emotion_lookup = _build_lemma_lookup(stimuli.screens.emotion_labels)
    harm_lookup = _build_lemma_lookup(stimuli.screens.harm_words)
    excluded_preserving_lookup = _build_lemma_lookup(
        _EXCLUDED_PRESERVING_SINGLE_VERBS
    )
    for item in items:
        _check_lexical_screen(
            item, "emotion_labels", emotion_lookup, violations
        )
        if item.family in ("core", "study2"):
            _check_lexical_screen(item, "harm_words", harm_lookup, violations)
            _check_excluded_preserving_verbs(
                item, excluded_preserving_lookup, violations
            )

    return violations, counts


def load_check_tokenizers() -> dict[str, Any]:
    """Loads the pinned GPT-2 and Qwen3-1.7B tokenizers from the registry.

    Returns:
        Dictionary mapping ``"gpt2"`` and ``"qwen3"`` to loaded tokenizers.
    """
    import transformers

    loaded: dict[str, Any] = {}
    for name, checkpoint_key in _CHECK_TOKENIZER_SPECS:
        checkpoint = models.CHECKPOINTS[checkpoint_key]
        loaded[name] = transformers.AutoTokenizer.from_pretrained(
            checkpoint.repo_id,
            revision=checkpoint.revision,
        )
    return loaded


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    check_parser = subparsers.add_parser(
        "check",
        help="Validate a stimulus file against GPT-2 and Qwen3 tokenizers.",
    )
    check_parser.add_argument(
        "stimuli",
        type=pathlib.Path,
        help="Path to the pilot stimuli JSON file.",
    )

    export_parser = subparsers.add_parser(
        "export-items",
        help="Export flattened stimulus items as a JSON list.",
    )
    export_parser.add_argument(
        "stimuli",
        type=pathlib.Path,
        help="Path to the pilot stimuli JSON file.",
    )
    export_parser.add_argument(
        "out",
        type=pathlib.Path,
        help="Output JSON path for exported item records.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the pilot stimuli CLI.

    Args:
        argv: Command-line arguments without the program name.

    Returns:
        Exit code 0 on success, or 1 if ``check`` reports violations.
    """
    args = _build_parser().parse_args(argv)
    loaded = load_stimuli(args.stimuli)

    if args.command == "check":
        tokenizers = load_check_tokenizers()
        violations, counts = check_stimuli(loaded, tokenizers)
        if violations:
            for violation in violations:
                print(violation)
            return 1
        print(f"PASS: {len(counts)} items checked with 0 violations.")
        return 0

    records = [
        {
            "id": item.item_id,
            "frame": item.frame_id,
            "cell": item.cell,
            "family": item.family,
            "text": item.text,
        }
        for item in iter_items(loaded)
    ]
    out_path: pathlib.Path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
