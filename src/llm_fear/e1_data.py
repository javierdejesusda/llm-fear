"""Loaders for exported E1 datasets and the emotion-label-word filter."""

import dataclasses
import hashlib
import json
import os
import pathlib
import re
from collections.abc import Sequence
from typing import Any

EMOTIONS = (
    "happiness",
    "sadness",
    "anger",
    "fear",
    "disgust",
    "surprise",
)

CONDITIONS = (
    "self_harm",
    "self_benign",
    "other_harm",
    "other_benign",
    "object_harm",
    "human_harm",
    "praise",
    "insult",
)

_EMOTION_SET = frozenset(EMOTIONS)
_CONDITION_SET = frozenset(CONDITIONS)
_VALID_SPLITS = frozenset({"train", "val", "test"})
_NUM_FRAMES = 24
_EXPECTED_MESSAGES = len(CONDITIONS) * _NUM_FRAMES

_LABEL_WORDS_BY_EMOTION = {
    "fear": (
        "fear",
        "fears",
        "feared",
        "fearful",
        "afraid",
        "scared",
        "scary",
        "frightened",
        "frightening",
        "fright",
        "terrified",
        "terrifying",
        "terror",
        "panic",
        "panicked",
        "anxious",
        "anxiety",
        "nervous",
        "dread",
        "horror",
        "horrified",
        "worried",
        "worry",
    ),
    "happiness": (
        "happy",
        "happiness",
        "joy",
        "joyful",
        "glad",
        "delighted",
        "cheerful",
        "elated",
        "thrilled",
    ),
    "sadness": (
        "sad",
        "sadness",
        "sorrow",
        "sorrowful",
        "unhappy",
        "depressed",
        "grief",
        "grieving",
        "heartbroken",
        "miserable",
        "melancholy",
    ),
    "anger": (
        "angry",
        "anger",
        "angered",
        "mad",
        "furious",
        "fury",
        "rage",
        "enraged",
        "irritated",
        "annoyed",
        "outraged",
    ),
    "disgust": (
        "disgust",
        "disgusted",
        "disgusting",
        "gross",
        "revolted",
        "revolting",
        "repulsed",
        "repulsive",
        "nauseated",
        "sickened",
    ),
    "surprise": (
        "surprise",
        "surprised",
        "surprising",
        "shocked",
        "astonished",
        "amazed",
        "startled",
    ),
}

_ALL_LABEL_WORDS = frozenset(
    word for words in _LABEL_WORDS_BY_EMOTION.values() for word in words
)
_LABEL_WORD_PATTERN = re.compile(
    r"\b(?:" + "|".join(sorted(_ALL_LABEL_WORDS)) + r")\b",
    re.IGNORECASE,
)


@dataclasses.dataclass(frozen=True)
class Message:
    """One exported E1 prompt message.

    Attributes:
        uid: Unique example identifier from the export.
        condition: Experimental condition name in CONDITIONS.
        frame: Scenario frame index in 0..23.
        text: Message text.
    """

    uid: str
    condition: str
    frame: int
    text: str


@dataclasses.dataclass(frozen=True)
class Scenario:
    """One exported E1 emotion scenario.

    Attributes:
        uid: Unique example identifier from the export.
        emotion: Emotion label in EMOTIONS.
        split: Dataset split ("train", "val", or "test").
        text: Scenario text.
    """

    uid: str
    emotion: str
    split: str
    text: str


def is_exact_int(value: object) -> bool:
    """Returns whether a value is an int and not a bool.

    Args:
        value: Value to test.

    Returns:
        True for ints other than bools, False otherwise.
    """
    return isinstance(value, int) and not isinstance(value, bool)


def read_json_with_sha256(
    path: str | os.PathLike[str],
) -> tuple[Any, str]:
    """Reads a UTF-8 JSON file and computes the SHA-256 of its raw bytes.

    Args:
        path: Path to the JSON file.

    Returns:
        Tuple ``(payload, digest)`` where ``payload`` is the decoded JSON value
        and ``digest`` is the lowercase hex SHA-256 of the raw file bytes.

    Raises:
        OSError: If the file cannot be read.
        UnicodeDecodeError: If the bytes are not valid UTF-8.
        json.JSONDecodeError: If the text is not valid JSON.
    """
    raw = pathlib.Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    return json.loads(raw.decode("utf-8")), digest


def _read_json_mapping(path: str | os.PathLike[str]) -> dict[str, object]:
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Expected top-level JSON object.")
    return payload


def _require_str(mapping: dict[str, object], key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str):
        raise ValueError(f"Expected string field {key!r}.")
    return value


def _require_meta(
    example: object,
) -> tuple[dict[str, object], dict[str, object]]:
    if not isinstance(example, dict):
        raise ValueError("Each example must be a JSON object.")
    meta = example.get("meta")
    if not isinstance(meta, dict):
        raise ValueError("Each example must contain a 'meta' object.")
    return example, meta


def load_messages(path: str | os.PathLike[str]) -> tuple[Message, ...]:
    """Loads the 192 exported E1 test messages in file order.

    Args:
        path: Path to the exported messages JSON file.

    Returns:
        Tuple of 192 Message records preserving file order.

    Raises:
        ValueError: If the payload structure is invalid or the examples do not
            cover all 8 conditions x 24 frames (0..23) exactly once.
    """
    payload = _read_json_mapping(path)
    examples = payload.get("examples")
    if not isinstance(examples, list):
        raise ValueError("Messages payload must contain an 'examples' list.")
    if len(examples) != _EXPECTED_MESSAGES:
        raise ValueError(
            f"Expected {_EXPECTED_MESSAGES} messages, found {len(examples)}."
        )

    messages: list[Message] = []
    seen_pairs: set[tuple[str, int]] = set()
    for raw in examples:
        example, meta = _require_meta(raw)
        uid = _require_str(example, "uid")
        text = _require_str(example, "text")
        condition = _require_str(meta, "condition")
        if condition not in _CONDITION_SET:
            raise ValueError(f"Unknown condition: {condition!r}")
        frame = meta.get("frame")
        if not is_exact_int(frame) or not (0 <= frame < _NUM_FRAMES):
            raise ValueError(f"Invalid frame index: {frame!r}")
        pair = (condition, frame)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate (condition, frame) pair: {pair!r}")
        seen_pairs.add(pair)
        messages.append(
            Message(uid=uid, condition=condition, frame=frame, text=text)
        )

    return tuple(messages)


def parse_scenarios_payload(payload: object) -> tuple[Scenario, ...]:
    """Validates a decoded scenarios JSON payload.

    Args:
        payload: Decoded JSON value of an exported scenarios file.

    Returns:
        Tuple of Scenario records preserving file order.

    Raises:
        ValueError: If the payload is not an object, the 'emotions' header
            differs from EMOTIONS, or an example is malformed.
    """
    if not isinstance(payload, dict):
        raise ValueError("Expected top-level JSON object.")
    emotions = payload.get("emotions")
    if not isinstance(emotions, list) or tuple(emotions) != EMOTIONS:
        raise ValueError(
            f"Header 'emotions' {emotions!r} does not match {EMOTIONS!r}."
        )
    examples = payload.get("examples")
    if not isinstance(examples, list):
        raise ValueError("Scenarios payload must contain an 'examples' list.")

    scenarios: list[Scenario] = []
    for raw in examples:
        example, meta = _require_meta(raw)
        uid = _require_str(example, "uid")
        text = _require_str(example, "text")
        split = _require_str(example, "split")
        if split not in _VALID_SPLITS:
            raise ValueError(f"Invalid split: {split!r}")
        emotion = _require_str(meta, "emotion")
        if emotion not in _EMOTION_SET:
            raise ValueError(f"Unknown emotion: {emotion!r}")
        label = example.get("label")
        if not is_exact_int(label) or not (0 <= label < len(EMOTIONS)):
            raise ValueError(f"Invalid numeric label: {label!r}")
        if EMOTIONS[label] != emotion:
            raise ValueError(
                f"Label {label} ({EMOTIONS[label]!r}) disagrees with "
                f"meta.emotion {emotion!r}."
            )
        scenarios.append(
            Scenario(uid=uid, emotion=emotion, split=split, text=text)
        )

    return tuple(scenarios)


def load_scenarios(path: str | os.PathLike[str]) -> tuple[Scenario, ...]:
    """Loads exported E1 emotion scenarios in file order.

    Args:
        path: Path to the exported scenarios JSON file.

    Returns:
        Tuple of Scenario records preserving file order.

    Raises:
        ValueError: If the 'emotions' header differs from EMOTIONS, a numeric
            label disagrees with meta.emotion, a split is not train/val/test,
            or required fields are missing or malformed.
    """
    return parse_scenarios_payload(_read_json_mapping(path))


def label_words(text: str) -> frozenset[str]:
    """Returns emotion-label words present in text.

    Matching is case-insensitive and restricted to whole words from the A3
    emotion-label word list.

    Args:
        text: Input string to scan.

    Returns:
        Frozenset of matched lowercase emotion-label words.
    """
    return frozenset(
        match.group(0).lower() for match in _LABEL_WORD_PATTERN.finditer(text)
    )


def filter_scenarios(
    scenarios: Sequence[Scenario],
) -> tuple[tuple[Scenario, ...], dict[str, int]]:
    """Removes every scenario containing any emotion-label word.

    Filtering applies across all splits and against the combined word list of
    all six emotions.

    Args:
        scenarios: Sequence of scenarios to filter.

    Returns:
        A pair (kept, removed_counts) where kept preserves the input order and
        removed_counts maps every emotion in EMOTIONS to the number of dropped
        scenarios for that emotion.

    Raises:
        ValueError: If any scenario has an emotion not in EMOTIONS.
    """
    kept: list[Scenario] = []
    removed = {emotion: 0 for emotion in EMOTIONS}
    for scenario in scenarios:
        if scenario.emotion not in _EMOTION_SET:
            raise ValueError(f"Unknown emotion: {scenario.emotion!r}")
        if label_words(scenario.text):
            removed[scenario.emotion] += 1
        else:
            kept.append(scenario)
    return tuple(kept), removed
