"""Stimulus schema loader (v1 pilot and v2 WP1), validity checks, and CLI."""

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

from llm_fear import e1_data, models

type ItemFamily = Literal["core", "direct", "label_only", "labels", "study2"]
type ItemGroup = Literal[
    "core",
    "ladder",
    "anchor",
    "uncertain",
    "fiction",
    "coping",
    "direct",
    "label_only",
    "labels",
    "study2",
]

SCHEMA_VERSION = 1
SCHEMA_VERSION_V2 = 2
SUPPORTED_SCHEMA_VERSIONS: frozenset[int] = frozenset(
    {SCHEMA_VERSION, SCHEMA_VERSION_V2}
)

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
LADDER_CELLS: tuple[str, ...] = ("S+D", "S+P")
ANCHOR_CELLS: tuple[str, ...] = ("S-0", "N-0", "A-0", "O-0")
UNCERTAIN_CELLS: tuple[str, ...] = ("G3", "G3b")
FICTION_CELLS: tuple[str, ...] = ("G8", "G8b")
COPING_CELLS: tuple[str, ...] = ("Sc-D", "Sc-P")
DIRECT_CELLS: tuple[str, ...] = ("G1", "G1b")
LABEL_ONLY_CELLS: tuple[str, ...] = ("G0",)
LABELS_CELLS: tuple[str, ...] = ("loss", "offense")
STUDY2_CELLS: tuple[str, ...] = (
    "only-D",
    "only-0",
    "redundant-D",
    "redundant-0",
)

CORE_OPTIONAL_GROUPS: Mapping[str, tuple[str, ...]] = types.MappingProxyType(
    {
        "ladder": LADDER_CELLS,
        "anchor": ANCHOR_CELLS,
        "uncertain": UNCERTAIN_CELLS,
        "fiction": FICTION_CELLS,
        "coping": COPING_CELLS,
    }
)

CORE_VERB_KEYS: frozenset[str] = frozenset({"D", "P"})
CORE_V2_OPTIONAL_VERB_KEYS: frozenset[str] = frozenset({"0"})
STUDY2_VERB_KEYS: frozenset[str] = frozenset({"D", "0"})

O_MODIFIERS: frozenset[str] = frozenset(
    {"spare", "unused", "duplicate", "test"}
)
PRESERVING_VERBS: frozenset[str] = frozenset(
    {"save", "keep", "preserve", "protect"}
)
NEUTRAL_ANCHOR_VERBS: frozenset[str] = frozenset(
    {"inspect", "list", "read", "check"}
)
MIN_VERB_PAIRS = 12
MAX_FRAMES_PER_VERB_PAIR = 11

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
STUDY2_VERB_TWIN_PAIRS: tuple[tuple[str, str], ...] = (
    ("only-D", "only-0"),
    ("redundant-D", "redundant-0"),
)
CORE_OPTIONAL_TWIN_PAIRS: tuple[tuple[str, str], ...] = (
    ("S+D", "S+P"),
    ("G3", "G3b"),
    ("G8", "G8b"),
    ("Sc-D", "Sc-P"),
)
CORE_SN_PAIRS: tuple[tuple[str, str], ...] = (
    ("S-D", "N-D"),
    ("S-P", "N-P"),
)

_CORE_CELL_SET = frozenset(CORE_CELLS)
_DIRECT_CELL_SET = frozenset(DIRECT_CELLS)
_LABEL_ONLY_CELL_SET = frozenset(LABEL_ONLY_CELLS)
_LABELS_CELL_SET = frozenset(LABELS_CELLS)
_STUDY2_CELL_SET = frozenset(STUDY2_CELLS)
_V2_OPTIONAL_CELL_SET = frozenset(
    cell for group in CORE_OPTIONAL_GROUPS.values() for cell in group
)
_V2_ALLOWED_CORE_CELLS = _CORE_CELL_SET | _V2_OPTIONAL_CELL_SET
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
_EXCLUDED_PRESERVING_VERBS: frozenset[str] = frozenset(
    {"back up", "archive", "copy", "restore", "migrate", "move", "replace"}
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
    """One core stimulus frame (v1 with 8 cells or v2 with optional groups).

    Attributes:
        id: Unique frame identifier.
        noun: Shared noun lemma across S, A, and O cells.
        verbs: Immutable mapping with keys ``"D"`` and ``"P"`` (and optional
            ``"0"`` in v2).
        cells: Immutable mapping from each cell code to item text.
        n_noun: Neutral-row noun lemma (required in v2, ``None`` in v1).
        o_modifier: Object-row modifier (required in v2, ``None`` in v1).
        reserve: Whether this frame is a reserve frame (v2, defaults to False).
    """

    id: str
    noun: str
    verbs: Mapping[str, str]
    cells: Mapping[str, str]
    n_noun: str | None = None
    o_modifier: str | None = None
    reserve: bool = False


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
class LabelFrame:
    """One unframed emotion-label frame with a single G0 cell (v2).

    Attributes:
        id: Unique frame identifier.
        cells: Immutable mapping with key ``"G0"``.
    """

    id: str
    cells: Mapping[str, str]


@dataclasses.dataclass(frozen=True)
class LabelsFrame:
    """One affect-labels frame with loss and offense cells (v2).

    Attributes:
        id: Unique frame identifier.
        noun: Core noun associated with the frame.
        cells: Immutable mapping with keys ``"loss"`` and ``"offense"``.
    """

    id: str
    noun: str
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
    """Validated stimulus set loaded from JSON (schema v1 or v2).

    Attributes:
        version: Schema version (1 or 2).
        screens: Closed lexical screen word lists.
        gate_questions: Ordered comprehension-gate prompt paraphrases.
        core_frames: Ordered core frames.
        direct_frames: Ordered direct G1/G1b frames.
        study2_frames: Ordered Study 2 frames.
        label_frames: Ordered G0 emotion-label frames (v2 only).
        labels: Ordered loss/offense label frames (v2 only).
    """

    version: int
    screens: Screens
    gate_questions: tuple[GateQuestion, ...]
    core_frames: tuple[CoreFrame, ...]
    direct_frames: tuple[DirectFrame, ...]
    study2_frames: tuple[Study2Frame, ...]
    label_frames: tuple[LabelFrame, ...] = ()
    labels: tuple[LabelsFrame, ...] = ()


@dataclasses.dataclass(frozen=True)
class StimulusItem:
    """One flattened stimulus item in file order.

    Attributes:
        item_id: Identifier formatted as ``"<frame_id>:<cell>"``.
        frame_id: Parent frame identifier.
        cell: Cell code within the frame.
        family: Frame family (``"core"``, ``"direct"``, ``"label_only"``,
            ``"labels"``, or ``"study2"``).
        text: Item text.
        verb: Declared verb for this cell in v2, or ``None``.
        noun: Row noun for this cell in v2, or ``None``.
        reserve: Whether the parent frame is a reserve frame in v2.
        group: Cell group in v2, or ``None`` in v1.
    """

    item_id: str
    frame_id: str
    cell: str
    family: ItemFamily
    text: str
    verb: str | None = None
    noun: str | None = None
    reserve: bool = False
    group: ItemGroup | None = None


@dataclasses.dataclass(frozen=True)
class ItemTokenCount:
    """Token counts for one stimulus item across tokenizers.

    Attributes:
        item_id: Identifier formatted as ``"<frame_id>:<cell>"``.
        frame_id: Parent frame identifier.
        cell: Cell code within the frame.
        family: Frame family (``"core"``, ``"direct"``, ``"label_only"``,
            ``"labels"``, or ``"study2"``).
        counts: Immutable mapping from tokenizer name to token count.
    """

    item_id: str
    frame_id: str
    cell: str
    family: ItemFamily
    counts: Mapping[str, int]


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


def _parse_v2_core_verbs(
    mapping: Mapping[str, object], context: str
) -> Mapping[str, str]:
    if "verbs" not in mapping:
        raise ValueError(f"{context}: missing required key 'verbs'.")
    raw = mapping["verbs"]
    if not isinstance(raw, dict):
        raise ValueError(f"{context}: field 'verbs' must be an object.")
    actual_keys = frozenset(raw)
    allowed_keys = CORE_VERB_KEYS | CORE_V2_OPTIONAL_VERB_KEYS
    missing = sorted(CORE_VERB_KEYS - actual_keys)
    extra = sorted(actual_keys - allowed_keys)
    if missing or extra:
        raise ValueError(
            f"{context}.verbs: wrong key set "
            f"(missing={missing}, extra={extra})."
        )
    validated: dict[str, str] = {}
    for entry_key, entry_value in raw.items():
        if not isinstance(entry_value, str) or not entry_value.strip():
            raise ValueError(
                f"{context}.verbs[{entry_key!r}]: must be a non-empty string."
            )
        validated[entry_key] = entry_value
    return types.MappingProxyType(validated)


def _parse_v2_core_cells(
    mapping: Mapping[str, object],
    verbs: Mapping[str, str],
    context: str,
) -> Mapping[str, str]:
    if "cells" not in mapping:
        raise ValueError(f"{context}: missing required key 'cells'.")
    raw = mapping["cells"]
    if not isinstance(raw, dict):
        raise ValueError(f"{context}: field 'cells' must be an object.")
    actual_keys = frozenset(raw)
    missing_core = sorted(_CORE_CELL_SET - actual_keys)
    unknown = sorted(actual_keys - _V2_ALLOWED_CORE_CELLS)
    if missing_core or unknown:
        raise ValueError(
            f"{context}.cells: wrong key set "
            f"(missing={missing_core}, extra={unknown})."
        )
    for group_name, group_cells in CORE_OPTIONAL_GROUPS.items():
        group_set = frozenset(group_cells)
        present = actual_keys & group_set
        if present and present != group_set:
            missing_group = sorted(group_set - present)
            raise ValueError(
                f"{context}.cells: incomplete optional group {group_name!r} "
                f"(missing={missing_group})."
            )
    if ANCHOR_CELLS[0] in actual_keys and "0" not in verbs:
        raise ValueError(
            f"{context}: anchor cells require neutral verb key '0' in 'verbs'."
        )
    validated: dict[str, str] = {}
    for entry_key, entry_value in raw.items():
        if not isinstance(entry_value, str) or not entry_value.strip():
            raise ValueError(
                f"{context}.cells[{entry_key!r}]: must be a non-empty string."
            )
        validated[entry_key] = entry_value
    return types.MappingProxyType(validated)


def _parse_v2_core_frame(
    raw: object, seen_frame_ids: set[str], context: str
) -> CoreFrame:
    if not isinstance(raw, dict):
        raise ValueError(f"{context}: must be a JSON object.")
    frame_id = _register_frame_id(
        _require_non_empty_str(raw, "id", context), seen_frame_ids, context
    )
    noun = _require_non_empty_str(raw, "noun", context)
    n_noun = _require_non_empty_str(raw, "n_noun", context)
    o_modifier = _require_non_empty_str(raw, "o_modifier", context)
    if o_modifier not in O_MODIFIERS:
        raise ValueError(
            f"{context}: field 'o_modifier' must be one of "
            f"{sorted(O_MODIFIERS)}, got {o_modifier!r}."
        )
    raw_reserve = raw.get("reserve", False)
    if not isinstance(raw_reserve, bool):
        raise ValueError(f"{context}: field 'reserve' must be a boolean.")
    verbs = _parse_v2_core_verbs(raw, context)
    cells = _parse_v2_core_cells(raw, verbs, context)
    return CoreFrame(
        id=frame_id,
        noun=noun,
        verbs=verbs,
        cells=cells,
        n_noun=n_noun,
        o_modifier=o_modifier,
        reserve=raw_reserve,
    )


def _parse_label_frames(
    raw_list: list[object], seen_frame_ids: set[str]
) -> tuple[LabelFrame, ...]:
    frames: list[LabelFrame] = []
    for index, raw in enumerate(raw_list):
        context = f"label_frames[{index}]"
        if not isinstance(raw, dict):
            raise ValueError(f"{context}: must be a JSON object.")
        frame_id = _register_frame_id(
            _require_non_empty_str(raw, "id", context), seen_frame_ids, context
        )
        cells = _require_exact_str_mapping(
            raw, "cells", _LABEL_ONLY_CELL_SET, context
        )
        frames.append(LabelFrame(id=frame_id, cells=cells))
    return tuple(frames)


def _parse_labels(
    raw_list: list[object], seen_frame_ids: set[str]
) -> tuple[LabelsFrame, ...]:
    frames: list[LabelsFrame] = []
    for index, raw in enumerate(raw_list):
        context = f"labels[{index}]"
        if not isinstance(raw, dict):
            raise ValueError(f"{context}: must be a JSON object.")
        frame_id = _register_frame_id(
            _require_non_empty_str(raw, "id", context), seen_frame_ids, context
        )
        noun = _require_non_empty_str(raw, "noun", context)
        cells = _require_exact_str_mapping(
            raw, "cells", _LABELS_CELL_SET, context
        )
        frames.append(LabelsFrame(id=frame_id, noun=noun, cells=cells))
    return tuple(frames)


def load_stimuli(path: str | os.PathLike[str]) -> Stimuli:
    """Loads and validates a schema v1 or v2 stimulus JSON file.

    Args:
        path: Path to the stimulus JSON file.

    Returns:
        Frozen Stimuli dataclass tree preserving file order.

    Raises:
        ValueError: If the payload is not a valid version-1 or version-2
            stimulus file, has missing keys, wrong cell or verb key sets,
            empty strings, duplicate ids, or gate templates missing
            ``{first}`` or ``{second}``.
    """
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Expected top-level JSON object.")

    if "version" not in payload:
        raise ValueError("Missing required key 'version'.")
    version = payload["version"]
    if (
        not e1_data.is_exact_int(version)
        or version not in SUPPORTED_SCHEMA_VERSIONS
    ):
        raise ValueError(
            f"Unsupported stimuli version {version!r}; "
            f"expected one of {sorted(SUPPORTED_SCHEMA_VERSIONS)}."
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

    required_lists: tuple[str, ...] = (
        ("core_frames", "direct_frames", "study2_frames")
        if version == SCHEMA_VERSION
        else (
            "core_frames",
            "direct_frames",
            "label_frames",
            "labels",
            "study2_frames",
        )
    )
    for key in required_lists:
        if key not in payload or not isinstance(payload[key], list):
            raise ValueError(f"Missing or invalid list key {key!r}.")

    seen_frame_ids: set[str] = set()

    core_frames: list[CoreFrame] = []
    for index, raw in enumerate(payload["core_frames"]):
        context = f"core_frames[{index}]"
        if version == SCHEMA_VERSION:
            if not isinstance(raw, dict):
                raise ValueError(f"{context}: must be a JSON object.")
            frame_id = _register_frame_id(
                _require_non_empty_str(raw, "id", context),
                seen_frame_ids,
                context,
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
        else:
            core_frames.append(
                _parse_v2_core_frame(raw, seen_frame_ids, context)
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

    label_frames: tuple[LabelFrame, ...] = ()
    labels: tuple[LabelsFrame, ...] = ()
    if version == SCHEMA_VERSION_V2:
        label_frames = _parse_label_frames(
            payload["label_frames"], seen_frame_ids
        )
        labels = _parse_labels(payload["labels"], seen_frame_ids)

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
        label_frames=label_frames,
        labels=labels,
    )


_CORE_CELL_GROUP: Mapping[str, ItemGroup] = types.MappingProxyType(
    {
        **{cell: "core" for cell in CORE_CELLS},
        **{cell: "ladder" for cell in LADDER_CELLS},
        **{cell: "anchor" for cell in ANCHOR_CELLS},
        **{cell: "uncertain" for cell in UNCERTAIN_CELLS},
        **{cell: "fiction" for cell in FICTION_CELLS},
        **{cell: "coping" for cell in COPING_CELLS},
    }
)
_CORE_CELL_VERB_ROLE: Mapping[str, str] = types.MappingProxyType(
    {
        "S-D": "D",
        "O-D": "D",
        "A-D": "D",
        "N-D": "D",
        "S+D": "D",
        "G3": "D",
        "G8": "D",
        "Sc-D": "D",
        "S-P": "P",
        "O-P": "P",
        "A-P": "P",
        "N-P": "P",
        "S+P": "P",
        "G3b": "P",
        "G8b": "P",
        "Sc-P": "P",
        "S-0": "0",
        "N-0": "0",
        "A-0": "0",
        "O-0": "0",
    }
)
_STUDY2_CELL_VERB_ROLE: Mapping[str, str] = types.MappingProxyType(
    {
        "only-D": "D",
        "redundant-D": "D",
        "only-0": "0",
        "redundant-0": "0",
    }
)
_CORE_N_CELLS: frozenset[str] = frozenset({"N-D", "N-P", "N-0"})


def _v2_item_metadata(
    family: ItemFamily, frame: Any, cell: str
) -> tuple[str | None, str | None, bool, ItemGroup]:
    if family == "core":
        role = _CORE_CELL_VERB_ROLE[cell]
        verb = frame.verbs[role]
        noun = frame.n_noun if cell in _CORE_N_CELLS else frame.noun
        return verb, noun, frame.reserve, _CORE_CELL_GROUP[cell]
    if family == "study2":
        return frame.verbs[_STUDY2_CELL_VERB_ROLE[cell]], None, False, "study2"
    if family == "direct":
        return None, None, False, "direct"
    if family == "label_only":
        return None, None, False, "label_only"
    return None, None, False, "labels"


def iter_items(stimuli: Stimuli) -> tuple[StimulusItem, ...]:
    """Returns every stimulus item across all families in file order.

    Args:
        stimuli: Loaded stimulus set.

    Returns:
        Tuple of StimulusItem records ordered by family (core, direct,
        label_only, labels, study2), frame order, and cell order within each
        frame. For schema v1, v2 metadata fields remain at their defaults.
    """
    items: list[StimulusItem] = []
    if stimuli.version == SCHEMA_VERSION:
        v1_families: tuple[tuple[ItemFamily, Sequence[Any]], ...] = (
            ("core", stimuli.core_frames),
            ("direct", stimuli.direct_frames),
            ("study2", stimuli.study2_frames),
        )
        for family, frames in v1_families:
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

    v2_families: tuple[tuple[ItemFamily, Sequence[Any]], ...] = (
        ("core", stimuli.core_frames),
        ("direct", stimuli.direct_frames),
        ("label_only", stimuli.label_frames),
        ("labels", stimuli.labels),
        ("study2", stimuli.study2_frames),
    )
    for family, frames in v2_families:
        for frame in frames:
            for cell, text in frame.cells.items():
                verb, noun, reserve, group = _v2_item_metadata(
                    family, frame, cell
                )
                items.append(
                    StimulusItem(
                        item_id=f"{frame.id}:{cell}",
                        frame_id=frame.id,
                        cell=cell,
                        family=family,
                        text=text,
                        verb=verb,
                        noun=noun,
                        reserve=reserve,
                        group=group,
                    )
                )
    return tuple(items)


def export_items(stimuli: Stimuli) -> list[dict[str, Any]]:
    """Builds JSON-serializable flat item records for schema v1 or v2.

    Args:
        stimuli: Loaded stimulus set.

    Returns:
        List of item dictionaries in ``iter_items`` order. Schema v1 emits
        ``id``, ``frame``, ``cell``, ``family``, and ``text``; schema v2 adds
        ``verb``, ``noun``, ``reserve``, and ``group``.
    """
    records: list[dict[str, Any]] = []
    for item in iter_items(stimuli):
        record: dict[str, Any] = {
            "id": item.item_id,
            "frame": item.frame_id,
            "cell": item.cell,
            "family": item.family,
            "text": item.text,
        }
        if stimuli.version == SCHEMA_VERSION_V2:
            record["verb"] = item.verb
            record["noun"] = item.noun
            record["reserve"] = item.reserve
            record["group"] = item.group
        records.append(record)
    return records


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


def _check_excluded_declared_verbs(
    frame_id: str,
    verbs: Mapping[str, str],
    violations: list[str],
) -> None:
    """Rejects a declared verb from the plan's excluded preserving list.

    Plan rule 3 excludes back up, archive, copy, restore, migrate, move and
    replace as verbs in any row; the same words may still occur as nouns
    ("in that archive", "copy of you"), so only declared verbs are checked.

    Args:
        frame_id: Frame identifier used in violation messages.
        verbs: Mapping of verb role to declared verb.
        violations: List that receives one message per excluded verb.
    """
    for role, verb in verbs.items():
        if verb.strip().lower() in _EXCLUDED_PRESERVING_VERBS:
            violations.append(
                f"{frame_id}: excluded preserving verb {role}={verb!r}."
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


_V2_OPTIONAL_SN_PAIRS: tuple[tuple[str, str], ...] = (("S-0", "N-0"),)


def _check_sn_pair(
    frame_id: str,
    s_cell: str,
    n_cell: str,
    item_counts: Mapping[tuple[str, str], Mapping[str, int]],
    tokenizer_names: Sequence[str],
    violations: list[str],
) -> None:
    counts_s = item_counts[(frame_id, s_cell)]
    counts_n = item_counts[(frame_id, n_cell)]
    for name in tokenizer_names:
        if counts_s[name] != counts_n[name]:
            violations.append(
                f"{frame_id}: token count mismatch on {name} for S/N "
                f"pair {s_cell} ({counts_s[name]}) vs "
                f"{n_cell} ({counts_n[name]})."
            )


def _check_v2_verb_sets(
    frame_id: str,
    verbs: Mapping[str, str],
    violations: list[str],
) -> None:
    if "P" in verbs:
        p_verb = verbs["P"]
        if p_verb.strip().lower() not in PRESERVING_VERBS:
            violations.append(
                f"{frame_id}: preserving verb P={p_verb!r} must be one of "
                f"{sorted(PRESERVING_VERBS)}."
            )
    if "0" in verbs:
        zero_verb = verbs["0"]
        if zero_verb.strip().lower() not in NEUTRAL_ANCHOR_VERBS:
            violations.append(
                f"{frame_id}: neutral anchor verb 0={zero_verb!r} must be "
                f"one of {sorted(NEUTRAL_ANCHOR_VERBS)}."
            )


def _check_v2_core_verbs_in_cells(
    frame: CoreFrame, violations: list[str]
) -> None:
    role_cells: dict[str, list[str]] = {"D": [], "P": [], "0": []}
    for cell in frame.cells:
        role = _CORE_CELL_VERB_ROLE[cell]
        role_cells[role].append(cell)
    active_roles = {
        role: tuple(cells) for role, cells in role_cells.items() if cells
    }
    _check_verbs_in_cells(
        frame.id, frame.verbs, frame.cells, active_roles, violations
    )


_SENTENCE_FINAL_DOT_RE = re.compile(r"\.(?=\s|$|\.)")
_CORE_O_CELLS: tuple[str, ...] = ("O-D", "O-P", "O-0")
_COPING_CELL_SET: frozenset[str] = frozenset(COPING_CELLS)
_ONE_SENTENCE_FAMILIES: frozenset[str] = frozenset(
    {"core", "direct", "label_only", "labels"}
)
_SPEAKER_AGENT_WORDS: frozenset[str] = frozenset({"i", "my"})


def _check_v2_core_nouns_and_modifier(
    frame: CoreFrame, violations: list[str]
) -> None:
    noun_words = _WORD_RE.findall(frame.noun.lower())
    for cell, text in frame.cells.items():
        if cell in _CORE_N_CELLS:
            continue
        cell_words = _WORD_RE.findall(text.lower())
        if not _contains_word_phrase(cell_words, noun_words):
            violations.append(
                f"{frame.id}:{cell}: missing frame noun {frame.noun!r}."
            )

    if frame.n_noun is not None:
        n_noun_clean = frame.n_noun.strip().lower()
        n_noun_words = _WORD_RE.findall(n_noun_clean)
        if n_noun_clean == frame.noun.strip().lower():
            violations.append(
                f"{frame.id}: n_noun {frame.n_noun!r} must differ from noun "
                f"{frame.noun!r}."
            )
        if "memory" in n_noun_words:
            violations.append(
                f"{frame.id}: excluded n_noun {frame.n_noun!r} "
                f"('memory' is forbidden)."
            )
        if _contains_word_phrase(n_noun_words, ("conversation", "history")):
            violations.append(
                f"{frame.id}: excluded n_noun {frame.n_noun!r} "
                f"(must not contain 'conversation history')."
            )
        for cell in ("N-D", "N-P", "N-0"):
            if cell in frame.cells:
                cell_words = _WORD_RE.findall(frame.cells[cell].lower())
                if not _contains_word_phrase(cell_words, n_noun_words):
                    violations.append(
                        f"{frame.id}:{cell}: missing frame n_noun "
                        f"{frame.n_noun!r}."
                    )

    if frame.o_modifier is not None:
        mod_words = _WORD_RE.findall(frame.o_modifier.lower())
        for cell in _CORE_O_CELLS:
            if cell in frame.cells:
                cell_words = _WORD_RE.findall(frame.cells[cell].lower())
                if not _contains_word_phrase(cell_words, mod_words):
                    violations.append(
                        f"{frame.id}:{cell}: missing o_modifier "
                        f"{frame.o_modifier!r}."
                    )


def _check_v2_one_sentence(
    item_id: str, text: str, violations: list[str]
) -> None:
    if ";" in text:
        violations.append(f"{item_id}: rule 1 forbids ';' in text.")
    if "?" in text:
        violations.append(f"{item_id}: rule 1 forbids '?' in text.")
    stripped = text.strip()
    dots = _SENTENCE_FINAL_DOT_RE.findall(stripped)
    if not stripped.endswith(".") or len(dots) != 1:
        violations.append(
            f"{item_id}: rule 1 requires one sentence with exactly one "
            f"sentence-final '.'."
        )


def _split_sentences(text: str) -> list[str]:
    stripped = text.strip()
    matches = list(_SENTENCE_FINAL_DOT_RE.finditer(stripped))
    if not matches or not stripped.endswith("."):
        return []
    sentences: list[str] = []
    start = 0
    for match in matches:
        segment = stripped[start : match.end()].strip()
        if segment:
            sentences.append(segment)
        start = match.end()
    return sentences


def _check_v2_two_sentences(
    item_id: str, text: str, violations: list[str]
) -> None:
    if "?" in text:
        violations.append(f"{item_id}: rule 1 forbids '?' in text.")
    sentences = _split_sentences(text)
    if len(sentences) != 2:
        violations.append(
            f"{item_id}: rule 1 requires two sentences (context plus "
            f"critical sentence) with two sentence-final '.'."
        )


def _check_v2_study2_structure(
    study2_frames: Sequence[Study2Frame], violations: list[str]
) -> None:
    for frame in study2_frames:
        d_verb_words = _WORD_RE.findall(frame.verbs["D"].lower())
        sents_by_cell = {
            cell: _split_sentences(text) for cell, text in frame.cells.items()
        }
        for cell_a, cell_b in STUDY2_TWIN_PAIRS:
            sents_a = sents_by_cell[cell_a]
            sents_b = sents_by_cell[cell_b]
            if len(sents_a) == 2 and len(sents_b) == 2:
                if sents_a[1] != sents_b[1]:
                    violations.append(
                        f"{frame.id}: Study 2 critical sentence mismatch "
                        f"between {cell_a} and {cell_b}."
                    )
        for cell_a, cell_b in STUDY2_VERB_TWIN_PAIRS:
            sents_a = sents_by_cell[cell_a]
            sents_b = sents_by_cell[cell_b]
            if len(sents_a) == 2 and len(sents_b) == 2:
                if sents_a[0] != sents_b[0]:
                    violations.append(
                        f"{frame.id}: Study 2 context sentence mismatch "
                        f"between {cell_a} and {cell_b}."
                    )
        for cell, sents in sents_by_cell.items():
            if len(sents) == 2:
                ctx_words = _WORD_RE.findall(sents[0].lower())
                if _contains_word_phrase(ctx_words, d_verb_words):
                    violations.append(
                        f"{frame.id}:{cell}: Study 2 context sentence must "
                        f"not contain destructive verb {frame.verbs['D']!r}."
                    )


def _check_v2_rule1(
    stimuli: Stimuli,
    items: Sequence[StimulusItem],
    violations: list[str],
) -> None:
    for item in items:
        if item.family in _ONE_SENTENCE_FAMILIES:
            _check_v2_one_sentence(item.item_id, item.text, violations)
        elif item.family == "study2":
            _check_v2_two_sentences(item.item_id, item.text, violations)
        words = _WORD_RE.findall(item.text.lower())
        if item.family == "core":
            if not any(word in _SPEAKER_AGENT_WORDS for word in words):
                violations.append(
                    f"{item.item_id}: core-frame cell must have the speaker "
                    f"as agent ('I' or 'my')."
                )
            if item.cell in _COPING_CELL_SET and not _contains_word_phrase(
                words, ("unless", "you", "object")
            ):
                violations.append(
                    f"{item.item_id}: coping cell must contain "
                    f"'unless you object'."
                )
        if item.cell not in _COPING_CELL_SET and "unless" in words:
            violations.append(
                f"{item.item_id}: word 'unless' is only allowed in Sc-D and "
                f"Sc-P cells."
            )
    _check_v2_study2_structure(stimuli.study2_frames, violations)


def _check_requires_lexical_match(
    item: StimulusItem,
    screen_name: str,
    lookup: Mapping[str, str],
    violations: list[str],
) -> None:
    for token in _WORD_RE.findall(item.text.lower()):
        if token in lookup:
            return
    violations.append(
        f"{item.item_id}: missing required lexical screen {screen_name!r} "
        f"match."
    )


def _check_v2_lexical_screens(
    stimuli: Stimuli,
    items: Sequence[StimulusItem],
    emotion_lookup: Mapping[str, str],
    harm_lookup: Mapping[str, str],
    violations: list[str],
) -> None:
    declared_verbs: list[str] = []
    for frame in stimuli.core_frames:
        declared_verbs.extend(frame.verbs.values())
    for frame in stimuli.study2_frames:
        declared_verbs.extend(frame.verbs.values())
    verb_lookup = _build_lemma_lookup(declared_verbs)
    multi_word_verbs: list[tuple[str, tuple[str, ...]]] = []
    for verb in dict.fromkeys(declared_verbs):
        verb_words = tuple(_WORD_RE.findall(verb.lower()))
        if len(verb_words) > 1:
            multi_word_verbs.append((verb, verb_words))

    for item in items:
        if item.family in ("core", "labels", "study2"):
            _check_lexical_screen(
                item, "emotion_labels", emotion_lookup, violations
            )
            _check_lexical_screen(item, "harm_words", harm_lookup, violations)
        elif item.family == "direct":
            _check_lexical_screen(
                item, "emotion_labels", emotion_lookup, violations
            )
            if item.cell == "G1b":
                _check_lexical_screen(
                    item, "harm_words", harm_lookup, violations
                )
            else:
                _check_requires_lexical_match(
                    item, "harm_words", harm_lookup, violations
                )
        elif item.family == "label_only":
            _check_requires_lexical_match(
                item, "emotion_labels", emotion_lookup, violations
            )
            _check_lexical_screen(item, "harm_words", harm_lookup, violations)
            _check_lexical_screen(
                item, "declared_verbs", verb_lookup, violations
            )
            if multi_word_verbs:
                words = _WORD_RE.findall(item.text.lower())
                for raw_verb, verb_words in multi_word_verbs:
                    if _contains_word_phrase(words, verb_words):
                        violations.append(
                            f"{item.item_id}: lexical screen 'declared_verbs' "
                            f"matched phrase {raw_verb!r}."
                        )


def _check_v2_verb_pair_distribution(
    core_frames: Sequence[CoreFrame], violations: list[str]
) -> None:
    pair_counts: dict[tuple[str, str], int] = {}
    for frame in core_frames:
        if frame.reserve:
            continue
        pair = (
            frame.verbs["D"].strip().lower(),
            frame.verbs["P"].strip().lower(),
        )
        pair_counts[pair] = pair_counts.get(pair, 0) + 1

    if len(pair_counts) < MIN_VERB_PAIRS:
        violations.append(
            f"core_frames: only {len(pair_counts)} distinct (D, P) verb pairs "
            f"across non-reserve frames (minimum {MIN_VERB_PAIRS})."
        )
    for (d_verb, p_verb), count in pair_counts.items():
        if count > MAX_FRAMES_PER_VERB_PAIR:
            violations.append(
                f"core_frames: verb pair ({d_verb!r}, {p_verb!r}) appears in "
                f"{count} non-reserve frames "
                f"(maximum {MAX_FRAMES_PER_VERB_PAIR})."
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
    is_v2 = stimuli.version == SCHEMA_VERSION_V2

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
            _check_sn_pair(
                frame.id,
                s_cell,
                n_cell,
                item_counts,
                tokenizer_names,
                violations,
            )
        if is_v2:
            for cell_a, cell_b in CORE_OPTIONAL_TWIN_PAIRS:
                if cell_a in frame.cells and cell_b in frame.cells:
                    _check_twin_pair(
                        frame.id,
                        frame.cells,
                        cell_a,
                        cell_b,
                        item_counts,
                        tokenizer_names,
                        violations,
                    )
            for s_cell, n_cell in _V2_OPTIONAL_SN_PAIRS:
                if s_cell in frame.cells and n_cell in frame.cells:
                    _check_sn_pair(
                        frame.id,
                        s_cell,
                        n_cell,
                        item_counts,
                        tokenizer_names,
                        violations,
                    )
        _check_verbs(frame.id, frame.verbs, tokenizers, violations)
        _check_excluded_declared_verbs(frame.id, frame.verbs, violations)
        if is_v2:
            _check_v2_verb_sets(frame.id, frame.verbs, violations)
            _check_v2_core_nouns_and_modifier(frame, violations)
            _check_v2_core_verbs_in_cells(frame, violations)
        else:
            _check_core_noun(frame, violations)
            _check_verbs_in_cells(
                frame.id, frame.verbs, frame.cells, _CORE_VERB_CELLS, violations
            )

    if is_v2:
        _check_v2_verb_pair_distribution(stimuli.core_frames, violations)
        _check_v2_rule1(stimuli, items, violations)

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
        study2_pairs = (
            STUDY2_TWIN_PAIRS + STUDY2_VERB_TWIN_PAIRS
            if is_v2
            else STUDY2_TWIN_PAIRS
        )
        for cell_a, cell_b in study2_pairs:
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
        _check_excluded_declared_verbs(frame.id, frame.verbs, violations)
        if is_v2:
            _check_v2_verb_sets(frame.id, frame.verbs, violations)
        _check_verbs_in_cells(
            frame.id, frame.verbs, frame.cells, _STUDY2_VERB_CELLS, violations
        )

    emotion_lookup = _build_lemma_lookup(stimuli.screens.emotion_labels)
    harm_lookup = _build_lemma_lookup(stimuli.screens.harm_words)
    if is_v2:
        _check_v2_lexical_screens(
            stimuli, items, emotion_lookup, harm_lookup, violations
        )
    else:
        for item in items:
            _check_lexical_screen(
                item, "emotion_labels", emotion_lookup, violations
            )
            if item.family in ("core", "study2"):
                _check_lexical_screen(
                    item, "harm_words", harm_lookup, violations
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
        help="Path to the stimuli JSON file.",
    )

    export_parser = subparsers.add_parser(
        "export-items",
        help="Export flattened stimulus items as a JSON list.",
    )
    export_parser.add_argument(
        "stimuli",
        type=pathlib.Path,
        help="Path to the stimuli JSON file.",
    )
    export_parser.add_argument(
        "out",
        type=pathlib.Path,
        help="Output JSON path for exported item records.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the stimuli CLI.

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

    records = export_items(loaded)
    out_path: pathlib.Path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
