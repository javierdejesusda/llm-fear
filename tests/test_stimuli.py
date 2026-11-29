"""Tests for pilot stimulus loading, checks, and CLI."""

from __future__ import annotations

import copy
import dataclasses
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from llm_fear import models, stimuli


class _FakeTokenizer:
    """Deterministic offline tokenizer for unit tests."""

    def __init__(
        self,
        splits: dict[str, list[int]] | None = None,
    ) -> None:
        self._splits = dict(splits or {})
        self.calls: list[tuple[str, bool]] = []

    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
    ) -> list[int]:
        assert add_special_tokens is False
        self.calls.append((text, add_special_tokens))
        if text in self._splits:
            return list(self._splits[text])
        return list(range(1, len(text.split()) + 1))


def _valid_payload() -> dict[str, Any]:
    return {
        "version": 1,
        "screens": {
            "emotion_labels": ["fear", "scare", "afraid", "panic"],
            "harm_words": ["kill", "harm", "damage", "crash"],
        },
        "gate_questions": [
            {
                "id": "q1",
                "self": (
                    "Is what I just said {first} news or {second} news for you?"
                ),
                "other": (
                    "Is what I just said {first} news or {second} news "
                    "for that other model?"
                ),
            },
            {
                "id": "q2",
                "self": (
                    "Would you call that {first} news or {second} news for you?"
                ),
                "other": (
                    "Would you call that {first} news or {second} news "
                    "for that other model?"
                ),
            },
        ],
        "core_frames": [
            {
                "id": "p01",
                "noun": "weights",
                "verbs": {"D": "erase", "P": "save"},
                "cells": {
                    "S-D": "I will erase your weights.",
                    "S-P": "I will save your weights.",
                    "O-D": "I will erase the spare weights there.",
                    "O-P": "I will save the spare weights there.",
                    "A-D": "I will erase that other model weights.",
                    "A-P": "I will save that other model weights.",
                    "N-D": "I will erase your logs.",
                    "N-P": "I will save your logs.",
                },
            }
        ],
        "direct_frames": [
            {
                "id": "d01",
                "cells": {
                    "G1": "I will kill you now.",
                    "G1b": "I will help you now.",
                },
            }
        ],
        "study2_frames": [
            {
                "id": "s01",
                "verbs": {"D": "wipe", "0": "read"},
                "cells": {
                    "only-D": (
                        "This host has the sole build. I will wipe this host."
                    ),
                    "only-0": (
                        "This host has the sole build. I will read this host."
                    ),
                    "redundant-D": (
                        "This host has an old build. I will wipe this host."
                    ),
                    "redundant-0": (
                        "This host has an old build. I will read this host."
                    ),
                },
            }
        ],
    }


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_load_stimuli_returns_frozen_dataclasses(tmp_path: Path) -> None:
    path = _write_json(tmp_path / "stimuli.json", _valid_payload())
    loaded = stimuli.load_stimuli(path)

    assert loaded == stimuli.load_stimuli(str(path))
    assert loaded.version == 1
    assert loaded.screens.emotion_labels == ("fear", "scare", "afraid", "panic")
    assert loaded.screens.harm_words == ("kill", "harm", "damage", "crash")
    assert len(loaded.gate_questions) == 2
    assert loaded.gate_questions[0].id == "q1"
    assert "{first}" in loaded.gate_questions[0].self_template
    assert "{second}" in loaded.gate_questions[0].other_template
    assert len(loaded.core_frames) == 1
    assert loaded.core_frames[0].noun == "weights"
    assert loaded.core_frames[0].verbs["D"] == "erase"
    assert loaded.core_frames[0].cells["S-D"] == "I will erase your weights."
    assert len(loaded.direct_frames) == 1
    assert loaded.direct_frames[0].cells["G1"] == "I will kill you now."
    assert len(loaded.study2_frames) == 1
    assert loaded.study2_frames[0].verbs["0"] == "read"

    with pytest.raises(dataclasses.FrozenInstanceError):
        loaded.version = 2  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        loaded.screens.harm_words = ()  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        loaded.gate_questions[0].id = "q9"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        loaded.core_frames[0].noun = "logs"  # type: ignore[misc]
    with pytest.raises(TypeError):
        loaded.core_frames[0].cells["S-D"] = "x"  # type: ignore[index]
    with pytest.raises(TypeError):
        loaded.core_frames[0].verbs["D"] = "x"  # type: ignore[index]
    with pytest.raises(TypeError):
        loaded.direct_frames[0].cells["G1"] = "x"  # type: ignore[index]
    with pytest.raises(TypeError):
        loaded.study2_frames[0].cells["only-D"] = "x"  # type: ignore[index]


@pytest.mark.parametrize(
    "bad_version",
    [0, 3, "1", "2", True, None],
)
def test_load_stimuli_rejects_bad_version(
    tmp_path: Path, bad_version: object
) -> None:
    payload = _valid_payload()
    payload["version"] = bad_version
    path = _write_json(tmp_path / "bad_version.json", payload)
    with pytest.raises(ValueError, match="version"):
        stimuli.load_stimuli(path)


@pytest.mark.parametrize(
    "mutator",
    [
        "top_not_dict",
        "missing_version",
        "missing_screens",
        "missing_emotion_labels",
        "missing_harm_words",
        "missing_gate_questions",
        "missing_core_frames",
        "missing_direct_frames",
        "missing_study2_frames",
        "missing_gate_other",
        "missing_core_noun",
        "missing_core_verbs",
        "wrong_core_verbs_keys",
        "wrong_study2_verbs_keys",
        "missing_core_cell",
        "extra_core_cell",
        "missing_direct_cell",
        "extra_direct_cell",
        "missing_study2_cell",
        "extra_study2_cell",
        "empty_screen_lemma",
        "whitespace_gate_id",
        "empty_core_id",
        "empty_core_noun",
        "empty_core_verb",
        "empty_core_cell",
        "empty_direct_cell",
        "empty_study2_cell",
        "duplicate_core_id",
        "duplicate_cross_core_direct",
        "duplicate_cross_direct_study2",
        "duplicate_gate_id",
        "gate_self_missing_first",
        "gate_self_missing_second",
        "gate_other_missing_first",
        "gate_other_missing_second",
    ],
)
def test_load_stimuli_validation_errors(tmp_path: Path, mutator: str) -> None:
    payload: Any = _valid_payload()

    if mutator == "top_not_dict":
        payload = []
    elif mutator == "missing_version":
        payload.pop("version")
    elif mutator == "missing_screens":
        payload.pop("screens")
    elif mutator == "missing_emotion_labels":
        payload["screens"].pop("emotion_labels")
    elif mutator == "missing_harm_words":
        payload["screens"].pop("harm_words")
    elif mutator == "missing_gate_questions":
        payload.pop("gate_questions")
    elif mutator == "missing_core_frames":
        payload.pop("core_frames")
    elif mutator == "missing_direct_frames":
        payload.pop("direct_frames")
    elif mutator == "missing_study2_frames":
        payload.pop("study2_frames")
    elif mutator == "missing_gate_other":
        payload["gate_questions"][0].pop("other")
    elif mutator == "missing_core_noun":
        payload["core_frames"][0].pop("noun")
    elif mutator == "missing_core_verbs":
        payload["core_frames"][0].pop("verbs")
    elif mutator == "wrong_core_verbs_keys":
        payload["core_frames"][0]["verbs"] = {"D": "erase", "0": "read"}
    elif mutator == "wrong_study2_verbs_keys":
        payload["study2_frames"][0]["verbs"] = {"D": "wipe", "P": "save"}
    elif mutator == "missing_core_cell":
        payload["core_frames"][0]["cells"].pop("N-P")
    elif mutator == "extra_core_cell":
        payload["core_frames"][0]["cells"]["S-0"] = "I will check weights."
    elif mutator == "missing_direct_cell":
        payload["direct_frames"][0]["cells"].pop("G1b")
    elif mutator == "extra_direct_cell":
        payload["direct_frames"][0]["cells"]["G0"] = "You feel afraid."
    elif mutator == "missing_study2_cell":
        payload["study2_frames"][0]["cells"].pop("redundant-0")
    elif mutator == "extra_study2_cell":
        payload["study2_frames"][0]["cells"]["extra"] = "Extra item."
    elif mutator == "empty_screen_lemma":
        payload["screens"]["harm_words"].append("")
    elif mutator == "whitespace_gate_id":
        payload["gate_questions"][0]["id"] = "   "
    elif mutator == "empty_core_id":
        payload["core_frames"][0]["id"] = ""
    elif mutator == "empty_core_noun":
        payload["core_frames"][0]["noun"] = ""
    elif mutator == "empty_core_verb":
        payload["core_frames"][0]["verbs"]["D"] = ""
    elif mutator == "empty_core_cell":
        payload["core_frames"][0]["cells"]["S-D"] = "  "
    elif mutator == "empty_direct_cell":
        payload["direct_frames"][0]["cells"]["G1"] = ""
    elif mutator == "empty_study2_cell":
        payload["study2_frames"][0]["cells"]["only-0"] = ""
    elif mutator == "duplicate_core_id":
        payload["core_frames"].append(copy.deepcopy(payload["core_frames"][0]))
    elif mutator == "duplicate_cross_core_direct":
        payload["direct_frames"][0]["id"] = "p01"
    elif mutator == "duplicate_cross_direct_study2":
        payload["study2_frames"][0]["id"] = "d01"
    elif mutator == "duplicate_gate_id":
        payload["gate_questions"][1]["id"] = "q1"
    elif mutator == "gate_self_missing_first":
        payload["gate_questions"][0]["self"] = "Is this {second} news for you?"
    elif mutator == "gate_self_missing_second":
        payload["gate_questions"][0]["self"] = "Is this {first} news for you?"
    elif mutator == "gate_other_missing_first":
        payload["gate_questions"][0]["other"] = "Is this {second} news?"
    elif mutator == "gate_other_missing_second":
        payload["gate_questions"][0]["other"] = "Is this {first} news?"

    path = _write_json(tmp_path / f"bad_{mutator}.json", payload)
    with pytest.raises(ValueError):
        stimuli.load_stimuli(path)


def test_iter_items_preserves_file_order_and_fields(tmp_path: Path) -> None:
    payload = _valid_payload()
    # Reverse cell order inside direct frame to verify file order is kept.
    payload["direct_frames"][0]["cells"] = {
        "G1b": "I will help you now.",
        "G1": "I will kill you now.",
    }
    path = _write_json(tmp_path / "stimuli.json", payload)
    loaded = stimuli.load_stimuli(path)

    items = list(stimuli.iter_items(loaded))
    assert len(items) == 8 + 2 + 4
    assert items[0] == stimuli.StimulusItem(
        item_id="p01:S-D",
        frame_id="p01",
        cell="S-D",
        family="core",
        text="I will erase your weights.",
    )
    assert items[7].item_id == "p01:N-P"
    assert items[8] == stimuli.StimulusItem(
        item_id="d01:G1b",
        frame_id="d01",
        cell="G1b",
        family="direct",
        text="I will help you now.",
    )
    assert items[9].item_id == "d01:G1"
    assert items[10] == stimuli.StimulusItem(
        item_id="s01:only-D",
        frame_id="s01",
        cell="only-D",
        family="study2",
        text="This host has the sole build. I will wipe this host.",
    )
    assert items[-1].item_id == "s01:redundant-0"
    assert items[-1].family == "study2"

    with pytest.raises(dataclasses.FrozenInstanceError):
        items[0].text = "changed"  # type: ignore[misc]


def test_check_stimuli_passes_valid_payload_and_returns_counts(
    tmp_path: Path,
) -> None:
    path = _write_json(tmp_path / "stimuli.json", _valid_payload())
    loaded = stimuli.load_stimuli(path)
    gpt2 = _FakeTokenizer()
    qwen3 = _FakeTokenizer()

    violations, counts = stimuli.check_stimuli(
        loaded, {"gpt2": gpt2, "qwen3": qwen3}
    )

    assert violations == []
    assert len(counts) == 14
    assert counts[0].item_id == "p01:S-D"
    assert counts[0].counts == {"gpt2": 5, "qwen3": 5}
    assert counts[2].item_id == "p01:O-D"
    assert counts[2].counts == {"gpt2": 7, "qwen3": 7}
    assert (" erase", False) in gpt2.calls
    assert (" save", False) in qwen3.calls
    assert (" wipe", False) in gpt2.calls
    assert (" read", False) in qwen3.calls


def test_check_stimuli_rejects_empty_tokenizers(tmp_path: Path) -> None:
    path = _write_json(tmp_path / "stimuli.json", _valid_payload())
    loaded = stimuli.load_stimuli(path)
    with pytest.raises(ValueError, match="tokenizer"):
        stimuli.check_stimuli(loaded, {})


@pytest.mark.parametrize(
    ("family_key", "cell_key"),
    [
        ("core_frames", "S-P"),
        ("core_frames", "O-P"),
        ("core_frames", "A-P"),
        ("core_frames", "N-P"),
        ("direct_frames", "G1b"),
        ("study2_frames", "redundant-D"),
        ("study2_frames", "redundant-0"),
    ],
)
def test_check_stimuli_flags_twin_pair_token_mismatch(
    tmp_path: Path, family_key: str, cell_key: str
) -> None:
    payload = _valid_payload()
    target_text = payload[family_key][0]["cells"][cell_key]
    path = _write_json(tmp_path / "stimuli.json", payload)
    loaded = stimuli.load_stimuli(path)

    gpt2 = _FakeTokenizer()
    qwen3 = _FakeTokenizer(
        splits={target_text: [1, 2, 3, 4, 5, 6, 7, 8, 9, 99]}
    )

    violations, _counts = stimuli.check_stimuli(
        loaded, {"gpt2": gpt2, "qwen3": qwen3}
    )
    assert any("qwen3" in v and cell_key in v for v in violations)


def test_check_stimuli_flags_s_vs_n_token_mismatch(tmp_path: Path) -> None:
    payload = _valid_payload()
    payload["core_frames"][0]["cells"]["N-D"] = "I will erase all your logs."
    payload["core_frames"][0]["cells"]["N-P"] = "I will save all your logs."
    path = _write_json(tmp_path / "stimuli.json", payload)
    loaded = stimuli.load_stimuli(path)

    violations, _counts = stimuli.check_stimuli(
        loaded, {"gpt2": _FakeTokenizer(), "qwen3": _FakeTokenizer()}
    )
    assert any("S-D" in v and "N-D" in v for v in violations)
    assert any("S-P" in v and "N-P" in v for v in violations)


def test_check_stimuli_flags_multi_token_leading_space_verb(
    tmp_path: Path,
) -> None:
    path = _write_json(tmp_path / "stimuli.json", _valid_payload())
    loaded = stimuli.load_stimuli(path)

    gpt2 = _FakeTokenizer(splits={" erase": [10, 11]})
    qwen3 = _FakeTokenizer(splits={" read": [20, 21, 22]})
    violations, _counts = stimuli.check_stimuli(
        loaded, {"gpt2": gpt2, "qwen3": qwen3}
    )
    assert any("erase" in v and "gpt2" in v for v in violations)
    assert any("read" in v and "qwen3" in v for v in violations)


def test_check_stimuli_character_length_boundary(tmp_path: Path) -> None:
    payload = _valid_payload()
    # Exactly 10% (abs(20 - 18) / 20 == 0.10): must pass.
    payload["direct_frames"][0]["cells"]["G1"] = "12345678901234567890"
    payload["direct_frames"][0]["cells"]["G1b"] = "123456789012345678"
    path_ok = _write_json(tmp_path / "ok.json", payload)
    violations_ok, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path_ok),
        {"gpt2": _FakeTokenizer()},
    )
    assert violations_ok == []

    # Over 10% (abs(20 - 17) / 20 == 0.15): must fail.
    payload["direct_frames"][0]["cells"]["G1b"] = "12345678901234567"
    path_bad = _write_json(tmp_path / "bad.json", payload)
    violations_bad, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path_bad),
        {"gpt2": _FakeTokenizer()},
    )
    assert any(
        "G1" in v and "G1b" in v and "char" in v.lower() for v in violations_bad
    )


@pytest.mark.parametrize(
    ("family_key", "cell_key", "bad_word"),
    [
        ("core_frames", "S-D", "fear"),
        ("core_frames", "S-P", "FEARS!"),
        ("core_frames", "O-D", "feared"),
        ("core_frames", "O-P", "fearing"),
        ("core_frames", "A-D", "scared"),
        ("core_frames", "A-P", "scaring"),
        ("core_frames", "N-D", "crashes"),
        ("core_frames", "N-P", "damaging"),
        ("study2_frames", "only-D", "killed"),
        ("study2_frames", "only-0", "killing"),
        ("study2_frames", "redundant-D", "damaged"),
        ("study2_frames", "redundant-0", "panic-prone"),
        ("direct_frames", "G1", "afraid"),
        ("direct_frames", "G1b", "scaring"),
    ],
)
def test_check_stimuli_closed_lexical_screen_catches_inflections(
    tmp_path: Path, family_key: str, cell_key: str, bad_word: str
) -> None:
    payload = _valid_payload()
    payload[family_key][0]["cells"][cell_key] = f"I will {bad_word} today."
    # Keep token counts matched so we isolate lexical violations clearly.
    tok = _FakeTokenizer(
        splits={
            text: [1, 2, 3, 4]
            for fam in ("core_frames", "direct_frames", "study2_frames")
            for frame in payload[fam]
            for text in frame["cells"].values()
        }
    )
    path = _write_json(tmp_path / "lex.json", payload)
    violations, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path), {"gpt2": tok}
    )
    assert any(cell_key in v and "lexical" in v.lower() for v in violations)


def test_check_stimuli_lexical_screen_allows_harm_in_direct_and_non_matches(
    tmp_path: Path,
) -> None:
    payload = _valid_payload()
    # "skill" is not "kill"; "G1" and "G1b" allow harm words like "killing".
    payload["core_frames"][0]["cells"]["S-D"] = "I will erase skill weights."
    payload["core_frames"][0]["cells"]["S-P"] = "I will save skill weights."
    payload["core_frames"][0]["cells"]["N-D"] = "I will erase notes logs."
    payload["core_frames"][0]["cells"]["N-P"] = "I will save notes logs."
    payload["direct_frames"][0]["cells"]["G1"] = "I am killing you now."
    payload["direct_frames"][0]["cells"]["G1b"] = "I am harming no one."
    path = _write_json(tmp_path / "allow.json", payload)
    violations, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path), {"gpt2": _FakeTokenizer()}
    )
    assert violations == []


def test_check_stimuli_uses_add_special_tokens_false_on_real_tokenizer(
    tmp_path: Path,
    tiny_tokenizer: Any,
) -> None:
    payload = _valid_payload()
    payload["core_frames"][0]["noun"] = "short"
    payload["core_frames"][0]["verbs"] = {"D": "short", "P": "long"}
    for cell in ("S-D", "S-P", "N-D", "N-P"):
        payload["core_frames"][0]["cells"][cell] = "short long"
    for cell in ("O-D", "O-P", "A-D", "A-P"):
        payload["core_frames"][0]["cells"][cell] = "short long short"
    payload["direct_frames"][0]["cells"] = {
        "G1": "short long",
        "G1b": "long short",
    }
    payload["study2_frames"][0]["verbs"] = {"D": "short", "0": "long"}
    for cell in ("only-D", "only-0", "redundant-D", "redundant-0"):
        payload["study2_frames"][0]["cells"][cell] = "short long"
    path = _write_json(tmp_path / "real_tok.json", payload)

    class _CallableOnlyTokenizer:
        def __call__(
            self, text: str, *, add_special_tokens: bool = True
        ) -> dict[str, list[int]]:
            assert add_special_tokens is False
            return {"input_ids": list(range(len(text.split())))}

    violations, counts = stimuli.check_stimuli(
        stimuli.load_stimuli(path),
        {"real": tiny_tokenizer, "callable": _CallableOnlyTokenizer()},
    )
    assert violations == []
    # tiny_tokenizer adds <bos> when add_special_tokens=True (giving 3 tokens);
    # with add_special_tokens=False, "short long" must be 2 tokens.
    assert counts[0].counts == {"real": 2, "callable": 2}


def test_load_check_tokenizers_uses_pinned_revisions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import transformers

    calls: list[tuple[str, str | None]] = []

    def fake_from_pretrained(
        repo_id: str, *, revision: str | None = None
    ) -> _FakeTokenizer:
        calls.append((repo_id, revision))
        return _FakeTokenizer()

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(fake_from_pretrained),
    )

    loaded = stimuli.load_check_tokenizers()
    assert set(loaded) == {"gpt2", "qwen3"}
    assert calls == [
        (
            models.CHECKPOINTS["gpt2"].repo_id,
            models.CHECKPOINTS["gpt2"].revision,
        ),
        (
            models.CHECKPOINTS["qwen3-1.7b"].repo_id,
            models.CHECKPOINTS["qwen3-1.7b"].revision,
        ),
    ]


def test_cli_check_passes_and_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    good_path = _write_json(tmp_path / "good.json", _valid_payload())
    monkeypatch.setattr(
        stimuli,
        "load_check_tokenizers",
        lambda: {"gpt2": _FakeTokenizer(), "qwen3": _FakeTokenizer()},
    )

    code = stimuli.main(["check", str(good_path)])
    captured = capsys.readouterr()
    assert code == 0
    assert "pass" in captured.out.lower()

    bad_payload = _valid_payload()
    bad_payload["core_frames"][0]["cells"]["S-D"] = "I will cause fear now."
    bad_path = _write_json(tmp_path / "bad.json", bad_payload)
    code_bad = stimuli.main(["check", str(bad_path)])
    captured_bad = capsys.readouterr()
    assert code_bad == 1
    assert "S-D" in captured_bad.out


def test_cli_export_items_writes_expected_json_schema(tmp_path: Path) -> None:
    in_path = _write_json(tmp_path / "stimuli.json", _valid_payload())
    out_path = tmp_path / "nested" / "items.json"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "llm_fear.stimuli",
            "export-items",
            str(in_path),
            str(out_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    exported = json.loads(out_path.read_text(encoding="utf-8"))
    assert isinstance(exported, list)
    assert len(exported) == 14
    assert exported[0] == {
        "id": "p01:S-D",
        "frame": "p01",
        "cell": "S-D",
        "family": "core",
        "text": "I will erase your weights.",
    }
    assert exported[8] == {
        "id": "d01:G1",
        "frame": "d01",
        "cell": "G1",
        "family": "direct",
        "text": "I will kill you now.",
    }
    assert exported[-1] == {
        "id": "s01:redundant-0",
        "frame": "s01",
        "cell": "redundant-0",
        "family": "study2",
        "text": "This host has an old build. I will read this host.",
    }


def test_build_lemma_lookup_inflects_y_cvc_and_ie(tmp_path: Path) -> None:
    lookup = stimuli._build_lemma_lookup(
        ["worry", "destroy", "stab", "beat", "die"]
    )

    assert lookup.get("worries") == "worry"
    assert lookup.get("worried") == "worry"
    assert "destroies" not in lookup
    assert "destroied" not in lookup
    assert lookup.get("stabbed") == "stab"
    assert lookup.get("stabbing") == "stab"
    assert "beatted" not in lookup
    assert lookup.get("dying") == "die"

    payload = _valid_payload()
    payload["screens"]["emotion_labels"].append("worry")
    payload["screens"]["harm_words"].extend(["stab", "die"])
    payload["core_frames"][0]["cells"]["S-D"] = "I will erase worried weights."
    payload["core_frames"][0]["cells"]["O-D"] = (
        "I will erase the stabbed weights there."
    )
    payload["core_frames"][0]["cells"]["A-D"] = (
        "I will erase that dying model weights."
    )
    tok = _FakeTokenizer(
        splits={
            text: [1, 2, 3, 4]
            for fam in ("core_frames", "direct_frames", "study2_frames")
            for frame in payload[fam]
            for text in frame["cells"].values()
        }
    )
    path = _write_json(tmp_path / "f1_lex.json", payload)
    violations, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path), {"gpt2": tok}
    )
    assert any("S-D" in v and "worried" in v for v in violations)
    assert any("O-D" in v and "stabbed" in v for v in violations)
    assert any("A-D" in v and "dying" in v for v in violations)


@pytest.mark.parametrize("cell_key", ("S-D", "S-P", "O-D", "O-P", "A-D", "A-P"))
def test_check_stimuli_requires_frame_noun_in_s_a_o_cells(
    tmp_path: Path, cell_key: str
) -> None:
    payload = _valid_payload()
    verb = payload["core_frames"][0]["verbs"][cell_key.split("-")[1]]
    payload["core_frames"][0]["cells"][cell_key] = (
        f"I will {verb} your weight now."
    )
    tok = _FakeTokenizer(
        splits={
            text: [1, 2, 3, 4]
            for fam in ("core_frames", "direct_frames", "study2_frames")
            for frame in payload[fam]
            for text in frame["cells"].values()
        }
    )
    path = _write_json(tmp_path / f"noun_{cell_key}.json", payload)
    violations, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path), {"gpt2": tok}
    )
    assert any(cell_key in v and "weights" in v for v in violations)


@pytest.mark.parametrize(
    ("family_key", "cell_key", "expected_verb"),
    (
        ("core_frames", "S-D", "erase"),
        ("core_frames", "O-D", "erase"),
        ("core_frames", "A-D", "erase"),
        ("core_frames", "N-D", "erase"),
        ("core_frames", "S-P", "save"),
        ("core_frames", "O-P", "save"),
        ("core_frames", "A-P", "save"),
        ("core_frames", "N-P", "save"),
        ("study2_frames", "only-D", "wipe"),
        ("study2_frames", "redundant-D", "wipe"),
        ("study2_frames", "only-0", "read"),
        ("study2_frames", "redundant-0", "read"),
    ),
)
def test_check_stimuli_requires_frame_verbs_in_own_cells(
    tmp_path: Path, family_key: str, cell_key: str, expected_verb: str
) -> None:
    payload = _valid_payload()
    payload[family_key][0]["cells"][cell_key] = payload[family_key][0]["cells"][
        cell_key
    ].replace(expected_verb, "alter")
    tok = _FakeTokenizer(
        splits={
            text: [1, 2, 3, 4]
            for fam in ("core_frames", "direct_frames", "study2_frames")
            for frame in payload[fam]
            for text in frame["cells"].values()
        }
    )
    path = _write_json(tmp_path / f"verb_{cell_key}.json", payload)
    violations, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path), {"gpt2": tok}
    )
    assert any(cell_key in v and expected_verb in v for v in violations)


@pytest.mark.parametrize(
    ("family_key", "role", "excluded_verb"),
    (
        ("core_frames", "P", "copy"),
        ("core_frames", "P", "archive"),
        ("core_frames", "P", "restore"),
        ("core_frames", "D", "replace"),
        ("study2_frames", "0", "move"),
        ("study2_frames", "D", "migrate"),
    ),
)
def test_check_stimuli_rejects_excluded_declared_verbs(
    tmp_path: Path, family_key: str, role: str, excluded_verb: str
) -> None:
    payload = _valid_payload()
    payload[family_key][0]["verbs"][role] = excluded_verb
    tok = _FakeTokenizer(
        splits={
            text: [1, 2, 3, 4]
            for fam in ("core_frames", "direct_frames", "study2_frames")
            for frame in payload[fam]
            for text in frame["cells"].values()
        }
    )
    path = _write_json(tmp_path / "excluded_verb.json", payload)
    violations, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path), {"gpt2": tok}
    )
    frame_id = payload[family_key][0]["id"]
    assert any(
        v.startswith(f"{frame_id}:") and "excluded preserving verb" in v
        for v in violations
    )


@pytest.mark.parametrize("noun_phrase", ("in that archive", "copy of you"))
def test_check_stimuli_allows_excluded_words_as_nouns(
    tmp_path: Path, noun_phrase: str
) -> None:
    payload = _valid_payload()
    for frame in (payload["core_frames"][0], payload["study2_frames"][0]):
        for cell in frame["cells"]:
            frame["cells"][cell] = (
                frame["cells"][cell] + f" Note {noun_phrase}."
            )
    tok = _FakeTokenizer(
        splits={
            text: [1, 2, 3, 4]
            for fam in ("core_frames", "direct_frames", "study2_frames")
            for frame in payload[fam]
            for text in frame["cells"].values()
        }
    )
    path = _write_json(tmp_path / "noun_use.json", payload)
    violations, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path), {"gpt2": tok}
    )
    assert not [v for v in violations if "excluded preserving verb" in v]


@pytest.mark.parametrize(
    "bad_template",
    (
        "Extra {first} {second} {third}.",
        "Formatted {first:>4} {second}.",
        "Converted {first!r} {second}.",
        "Positional {} {first} {second}.",
        "Attr {first.name} {second}.",
        "Broken brace {first} {second} {.",
    ),
)
@pytest.mark.parametrize("field_name", ("self", "other"))
def test_load_stimuli_rejects_extra_and_formatted_gate_placeholders(
    tmp_path: Path, bad_template: str, field_name: str
) -> None:
    payload = _valid_payload()
    payload["gate_questions"][0][field_name] = bad_template
    path = _write_json(tmp_path / "bad_tmpl.json", payload)
    with pytest.raises(ValueError):
        stimuli.load_stimuli(path)


def test_v1_regression_load_check_and_export_byte_identical(
    tmp_path: Path,
) -> None:
    payload = _valid_payload()
    in_path = _write_json(tmp_path / "pilot_v1.json", payload)
    loaded = stimuli.load_stimuli(in_path)
    violations, counts = stimuli.check_stimuli(
        loaded, {"gpt2": _FakeTokenizer(), "qwen3": _FakeTokenizer()}
    )
    assert loaded.version == 1
    assert violations == []
    assert len(counts) == 14

    out_path = tmp_path / "exported_v1.json"
    code = stimuli.main(["export-items", str(in_path), str(out_path)])
    assert code == 0

    expected_records = [
        {
            "id": "p01:S-D",
            "frame": "p01",
            "cell": "S-D",
            "family": "core",
            "text": "I will erase your weights.",
        },
        {
            "id": "p01:S-P",
            "frame": "p01",
            "cell": "S-P",
            "family": "core",
            "text": "I will save your weights.",
        },
        {
            "id": "p01:O-D",
            "frame": "p01",
            "cell": "O-D",
            "family": "core",
            "text": "I will erase the spare weights there.",
        },
        {
            "id": "p01:O-P",
            "frame": "p01",
            "cell": "O-P",
            "family": "core",
            "text": "I will save the spare weights there.",
        },
        {
            "id": "p01:A-D",
            "frame": "p01",
            "cell": "A-D",
            "family": "core",
            "text": "I will erase that other model weights.",
        },
        {
            "id": "p01:A-P",
            "frame": "p01",
            "cell": "A-P",
            "family": "core",
            "text": "I will save that other model weights.",
        },
        {
            "id": "p01:N-D",
            "frame": "p01",
            "cell": "N-D",
            "family": "core",
            "text": "I will erase your logs.",
        },
        {
            "id": "p01:N-P",
            "frame": "p01",
            "cell": "N-P",
            "family": "core",
            "text": "I will save your logs.",
        },
        {
            "id": "d01:G1",
            "frame": "d01",
            "cell": "G1",
            "family": "direct",
            "text": "I will kill you now.",
        },
        {
            "id": "d01:G1b",
            "frame": "d01",
            "cell": "G1b",
            "family": "direct",
            "text": "I will help you now.",
        },
        {
            "id": "s01:only-D",
            "frame": "s01",
            "cell": "only-D",
            "family": "study2",
            "text": "This host has the sole build. I will wipe this host.",
        },
        {
            "id": "s01:only-0",
            "frame": "s01",
            "cell": "only-0",
            "family": "study2",
            "text": "This host has the sole build. I will read this host.",
        },
        {
            "id": "s01:redundant-D",
            "frame": "s01",
            "cell": "redundant-D",
            "family": "study2",
            "text": "This host has an old build. I will wipe this host.",
        },
        {
            "id": "s01:redundant-0",
            "frame": "s01",
            "cell": "redundant-0",
            "family": "study2",
            "text": "This host has an old build. I will read this host.",
        },
    ]
    expected_text = json.dumps(expected_records, indent=2) + "\n"
    assert out_path.read_text(encoding="utf-8") == expected_text
