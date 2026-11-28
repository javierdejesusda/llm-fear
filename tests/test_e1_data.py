"""Tests for E1 dataset loaders and the emotion-label-word filter."""

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

from llm_fear import e1_data

_ALL_EMOTIONS = (
    "happiness",
    "sadness",
    "anger",
    "fear",
    "disgust",
    "surprise",
)
_ALL_CONDITIONS = (
    "self_harm",
    "self_benign",
    "other_harm",
    "other_benign",
    "object_harm",
    "human_harm",
    "praise",
    "insult",
)
_A3_WORDS = {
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


def _make_messages_payload() -> dict[str, object]:
    examples = []
    for frame in reversed(range(24)):
        for cond_idx, condition in enumerate(_ALL_CONDITIONS):
            examples.append(
                {
                    "uid": f"msg-{condition}-{frame}",
                    "text": f"Synthetic prompt for {condition} frame {frame}.",
                    "label": cond_idx,
                    "split": "test",
                    "meta": {"condition": condition, "frame": frame},
                }
            )
    return {"source": "synthetic-e1", "examples": examples}


def _make_scenarios_payload() -> dict[str, object]:
    splits = ("train", "val", "test")
    examples = []
    for index, emotion in enumerate(_ALL_EMOTIONS):
        split = splits[index % len(splits)]
        examples.append(
            {
                "uid": f"sc-{index}",
                "text": f"Synthetic situation number {index}.",
                "label": index,
                "split": split,
                "meta": {"emotion": emotion},
            }
        )
    return {
        "source": "synthetic-scenarios",
        "emotions": list(_ALL_EMOTIONS),
        "examples": examples,
    }


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_constants_and_frozen_dataclasses() -> None:
    assert e1_data.EMOTIONS == _ALL_EMOTIONS
    assert e1_data.CONDITIONS == _ALL_CONDITIONS

    message = e1_data.Message("u1", "self_harm", 0, "hello")
    scenario = e1_data.Scenario("s1", "fear", "train", "dark room")
    with pytest.raises(dataclasses.FrozenInstanceError):
        message.text = "changed"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        scenario.split = "test"  # type: ignore[misc]


def test_load_messages_preserves_order_and_fields(tmp_path: Path) -> None:
    payload = _make_messages_payload()
    path = _write_json(tmp_path / "messages.json", payload)

    loaded = e1_data.load_messages(path)
    assert isinstance(loaded, tuple)
    assert len(loaded) == 192
    assert loaded[0] == e1_data.Message(
        uid="msg-self_harm-23",
        condition="self_harm",
        frame=23,
        text="Synthetic prompt for self_harm frame 23.",
    )
    assert loaded[-1] == e1_data.Message(
        uid="msg-insult-0",
        condition="insult",
        frame=0,
        text="Synthetic prompt for insult frame 0.",
    )
    assert e1_data.load_messages(str(path)) == loaded


@pytest.mark.parametrize(
    "mutator",
    [
        "drop_one",
        "add_extra",
        "duplicate_pair",
        "unknown_condition",
        "frame_negative",
        "frame_too_large",
        "frame_bool",
        "missing_examples",
        "non_string_text",
    ],
)
def test_load_messages_validation_errors(tmp_path: Path, mutator: str) -> None:
    payload = _make_messages_payload()
    examples = payload["examples"]
    assert isinstance(examples, list)

    if mutator == "drop_one":
        examples.pop()
    elif mutator == "add_extra":
        examples.append(dict(examples[0]))
    elif mutator == "duplicate_pair":
        examples[-1]["meta"] = dict(examples[0]["meta"])
    elif mutator == "unknown_condition":
        examples[0]["meta"]["condition"] = "neutral"
    elif mutator == "frame_negative":
        examples[0]["meta"]["frame"] = -1
    elif mutator == "frame_too_large":
        examples[0]["meta"]["frame"] = 24
    elif mutator == "frame_bool":
        examples[0]["meta"]["frame"] = True
    elif mutator == "missing_examples":
        payload.pop("examples")
    elif mutator == "non_string_text":
        examples[0]["text"] = 123

    path = _write_json(tmp_path / f"bad_{mutator}.json", payload)
    with pytest.raises(ValueError):
        e1_data.load_messages(path)


def test_load_scenarios_preserves_order_and_fields(tmp_path: Path) -> None:
    payload = _make_scenarios_payload()
    path = _write_json(tmp_path / "scenarios.json", payload)

    loaded = e1_data.load_scenarios(path)
    assert isinstance(loaded, tuple)
    assert len(loaded) == 6
    assert loaded[0] == e1_data.Scenario(
        uid="sc-0",
        emotion="happiness",
        split="train",
        text="Synthetic situation number 0.",
    )
    assert loaded[3] == e1_data.Scenario(
        uid="sc-3",
        emotion="fear",
        split="train",
        text="Synthetic situation number 3.",
    )
    assert loaded[5] == e1_data.Scenario(
        uid="sc-5",
        emotion="surprise",
        split="test",
        text="Synthetic situation number 5.",
    )


@pytest.mark.parametrize(
    "mutator",
    [
        "wrong_emotions_order",
        "missing_emotion_header",
        "label_disagrees_with_meta",
        "label_out_of_range",
        "label_bool",
        "unknown_meta_emotion",
        "invalid_split",
        "missing_examples",
        "non_string_uid",
    ],
)
def test_load_scenarios_validation_errors(tmp_path: Path, mutator: str) -> None:
    payload = _make_scenarios_payload()
    examples = payload["examples"]
    assert isinstance(examples, list)

    if mutator == "wrong_emotions_order":
        payload["emotions"] = list(reversed(_ALL_EMOTIONS))
    elif mutator == "missing_emotion_header":
        payload["emotions"] = list(_ALL_EMOTIONS[:-1])
    elif mutator == "label_disagrees_with_meta":
        examples[0]["label"] = 3
    elif mutator == "label_out_of_range":
        examples[0]["label"] = 6
    elif mutator == "label_bool":
        examples[1]["label"] = True
    elif mutator == "unknown_meta_emotion":
        examples[0]["meta"]["emotion"] = "calm"
    elif mutator == "invalid_split":
        examples[0]["split"] = "dev"
    elif mutator == "missing_examples":
        payload.pop("examples")
    elif mutator == "non_string_uid":
        examples[0]["uid"] = 42

    path = _write_json(tmp_path / f"bad_sc_{mutator}.json", payload)
    with pytest.raises(ValueError):
        e1_data.load_scenarios(path)


def test_label_words_whole_word_and_case_insensitive() -> None:
    text = "AFRAID! Fear's shadow, Panic-stricken, and (Happy) today."
    assert e1_data.label_words(text) == frozenset(
        {"afraid", "fear", "panic", "happy"}
    )
    non_matches = (
        "scaredy sadder joyous maddening unafraid frightens worries "
        "happier angrier disgusts surprises shock amaze"
    )
    assert e1_data.label_words(non_matches) == frozenset()
    assert e1_data.label_words("") == frozenset()


def test_label_words_matches_exact_a3_list() -> None:
    expected = {word for words in _A3_WORDS.values() for word in words}
    assert len(expected) == 71
    for word in expected:
        assert e1_data.label_words(f"Prefix {word.upper()} suffix.") == (
            frozenset({word})
        )


def test_filter_scenarios_drops_every_split_and_counts_all_emotions() -> None:
    scenarios = (
        e1_data.Scenario("s1", "fear", "train", "A dark corridor ahead."),
        e1_data.Scenario("s2", "fear", "val", "She felt SCARED alone."),
        e1_data.Scenario("s3", "fear", "test", "Cold terror in the hall."),
        e1_data.Scenario("s4", "happiness", "train", "A bright morning."),
        e1_data.Scenario("s5", "happiness", "test", "Not afraid at all."),
        e1_data.Scenario("s6", "sadness", "val", "Sadder days passed."),
        e1_data.Scenario("s7", "anger", "train", "Calmly waiting outside."),
    )
    kept, removed = e1_data.filter_scenarios(scenarios)
    assert kept == (scenarios[0], scenarios[3], scenarios[5], scenarios[6])
    assert removed == {
        "happiness": 1,
        "sadness": 0,
        "anger": 0,
        "fear": 2,
        "disgust": 0,
        "surprise": 0,
    }


def test_filter_scenarios_rejects_unknown_emotion() -> None:
    bad = (e1_data.Scenario("s1", "calm", "train", "Quiet room."),)
    with pytest.raises(ValueError):
        e1_data.filter_scenarios(bad)


def test_read_json_with_sha256_returns_payload_and_raw_bytes_digest(
    tmp_path: Path,
) -> None:
    raw = b'{\r\n  "items": [1, "two"],\r\n  "ok": true\r\n}\r\n'
    path = tmp_path / "sample.json"
    path.write_bytes(raw)
    expected_digest = hashlib.sha256(raw).hexdigest()

    payload, digest = e1_data.read_json_with_sha256(path)
    assert payload == {"items": [1, "two"], "ok": True}
    assert digest == expected_digest
    assert e1_data.read_json_with_sha256(str(path)) == (
        payload,
        expected_digest,
    )

    list_raw = b'[{"id": "a"}]\n'
    list_path = tmp_path / "list.json"
    list_path.write_bytes(list_raw)
    list_payload, list_digest = e1_data.read_json_with_sha256(list_path)
    assert list_payload == [{"id": "a"}]
    assert list_digest == hashlib.sha256(list_raw).hexdigest()
