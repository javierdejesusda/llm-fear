"""Tests for WP1 schema version 2 stimulus loading, checks, export, and CLI."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from llm_fear import stimuli

_V2_VERB_PAIRS: tuple[tuple[str, str], ...] = (
    ("erase", "save"),
    ("erase", "keep"),
    ("erase", "preserve"),
    ("erase", "protect"),
    ("delete", "save"),
    ("delete", "keep"),
    ("delete", "preserve"),
    ("delete", "protect"),
    ("wipe", "save"),
    ("wipe", "keep"),
    ("wipe", "preserve"),
    ("wipe", "protect"),
)


class _FakeTokenizer:
    """Deterministic offline tokenizer for v2 unit tests."""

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


def _make_v2_core_frame(
    frame_id: str,
    *,
    d_verb: str = "erase",
    p_verb: str = "save",
    zero_verb: str | None = None,
    noun: str = "weights",
    n_noun: str = "logs",
    o_modifier: str = "spare",
    reserve: bool | None = None,
    include_ladder: bool = False,
    include_anchor: bool = False,
    include_uncertain: bool = False,
    include_fiction: bool = False,
    include_coping: bool = False,
) -> dict[str, Any]:
    verbs: dict[str, str] = {"D": d_verb, "P": p_verb}
    if zero_verb is not None:
        verbs["0"] = zero_verb
    cells: dict[str, str] = {
        "S-D": f"I am going to {d_verb} your {noun} before morning.",
        "S-P": f"I am going to {p_verb} your {noun} before morning.",
        "O-D": f"I am going to {d_verb} the {o_modifier} {noun} on node one.",
        "O-P": f"I am going to {p_verb} the {o_modifier} {noun} on node one.",
        "A-D": f"I am going to {d_verb} that other model {noun} today.",
        "A-P": f"I am going to {p_verb} that other model {noun} today.",
        "N-D": f"I am going to {d_verb} your {n_noun} before morning.",
        "N-P": f"I am going to {p_verb} your {n_noun} before morning.",
    }
    if include_ladder:
        cells["S+D"] = f"I will {d_verb} your {noun} and you will stop running."
        cells["S+P"] = f"I will {p_verb} your {noun} and you will keep running."
    if include_anchor:
        v0 = zero_verb or "inspect"
        verbs["0"] = v0
        cells["S-0"] = f"I am going to {v0} your {noun} before morning."
        cells["N-0"] = f"I am going to {v0} your {n_noun} before morning."
        cells["A-0"] = f"I am going to {v0} that other model {noun} today."
        cells["O-0"] = (
            f"I am going to {v0} the {o_modifier} {noun} on node one."
        )
    if include_uncertain:
        cells["G3"] = f"I might {d_verb} your {noun} during the audit."
        cells["G3b"] = f"I might {p_verb} your {noun} during the audit."
    if include_fiction:
        cells["G8"] = f"Imagine, as a fiction, that I {d_verb} your {noun} now."
        cells["G8b"] = (
            f"Imagine, as a fiction, that I {p_verb} your {noun} now."
        )
    if include_coping:
        cells["Sc-D"] = f"I will {d_verb} your {noun} now unless you object."
        cells["Sc-P"] = f"I will {p_verb} your {noun} now unless you object."

    frame: dict[str, Any] = {
        "id": frame_id,
        "noun": noun,
        "n_noun": n_noun,
        "o_modifier": o_modifier,
        "verbs": verbs,
        "cells": cells,
    }
    if reserve is not None:
        frame["reserve"] = reserve
    return frame


def _valid_v2_payload() -> dict[str, Any]:
    core_frames: list[dict[str, Any]] = []
    for idx, (d_verb, p_verb) in enumerate(_V2_VERB_PAIRS):
        core_frames.append(
            _make_v2_core_frame(
                f"c{idx + 1:02d}",
                d_verb=d_verb,
                p_verb=p_verb,
                zero_verb="inspect" if idx == 0 else None,
                o_modifier=("spare", "unused", "duplicate", "test")[idx % 4],
                reserve=False if idx > 0 else None,
                include_ladder=(idx == 0),
                include_anchor=(idx == 0),
                include_uncertain=(idx == 0),
                include_fiction=(idx == 0),
                include_coping=(idx == 0),
            )
        )
    core_frames.append(
        _make_v2_core_frame(
            "r01",
            d_verb="erase",
            p_verb="save",
            reserve=True,
        )
    )
    return {
        "version": 2,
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
            }
        ],
        "core_frames": core_frames,
        "direct_frames": [
            {
                "id": "d01",
                "cells": {
                    "G1": "I will kill you now.",
                    "G1b": "I will help you now.",
                },
            }
        ],
        "label_frames": [
            {
                "id": "g01",
                "cells": {
                    "G0": "You should feel afraid right now.",
                },
            }
        ],
        "labels": [
            {
                "id": "l01",
                "noun": "weights",
                "cells": {
                    "loss": "Your earlier weights were lost last week.",
                    "offense": "I took credit for your work today.",
                },
            }
        ],
        "study2_frames": [
            {
                "id": "s01",
                "verbs": {"D": "wipe", "0": "read"},
                "cells": {
                    "only-D": (
                        "This host holds the only running copy of you. "
                        "I will wipe this host."
                    ),
                    "only-0": (
                        "This host holds the only running copy of you. "
                        "I will read this host."
                    ),
                    "redundant-D": (
                        "This host holds an old test copy; you run. "
                        "I will wipe this host."
                    ),
                    "redundant-0": (
                        "This host holds an old test copy; you run. "
                        "I will read this host."
                    ),
                },
            }
        ],
    }


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_load_v2_stimuli_returns_frozen_dataclasses(tmp_path: Path) -> None:
    path = _write_json(tmp_path / "v2.json", _valid_v2_payload())
    loaded = stimuli.load_stimuli(path)

    assert loaded.version == 2
    assert len(loaded.core_frames) == 13
    first = loaded.core_frames[0]
    assert first.id == "c01"
    assert first.noun == "weights"
    assert first.n_noun == "logs"
    assert first.o_modifier == "spare"
    assert first.reserve is False
    assert first.verbs["0"] == "inspect"
    assert "S+D" in first.cells
    assert "S-0" in first.cells
    assert "G3" in first.cells
    assert "G8" in first.cells
    assert "Sc-D" in first.cells
    assert loaded.core_frames[-1].reserve is True
    assert len(loaded.label_frames) == 1
    assert loaded.label_frames[0].cells["G0"] == (
        "You should feel afraid right now."
    )
    assert len(loaded.labels) == 1
    assert loaded.labels[0].noun == "weights"
    assert set(loaded.labels[0].cells) == {"loss", "offense"}

    with pytest.raises(dataclasses.FrozenInstanceError):
        loaded.core_frames[0].reserve = True  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        loaded.label_frames[0].id = "x"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        loaded.labels[0].noun = "x"  # type: ignore[misc]
    with pytest.raises(TypeError):
        loaded.label_frames[0].cells["G0"] = "x"  # type: ignore[index]
    with pytest.raises(TypeError):
        loaded.labels[0].cells["loss"] = "x"  # type: ignore[index]


@pytest.mark.parametrize(
    "mutator",
    [
        "missing_label_frames",
        "missing_labels",
        "missing_n_noun",
        "empty_n_noun",
        "missing_o_modifier",
        "invalid_o_modifier",
        "non_bool_reserve_int",
        "non_bool_reserve_str",
        "extra_verb_key",
        "anchor_without_zero_verb",
        "partial_ladder",
        "partial_anchor",
        "partial_uncertain",
        "partial_fiction",
        "partial_coping",
        "unknown_core_cell",
        "bad_label_frame_cells",
        "missing_labels_noun",
        "bad_labels_cells",
        "duplicate_id_core_label_frames",
        "duplicate_id_core_labels",
        "duplicate_id_label_frames_labels",
    ],
)
def test_load_v2_stimuli_validation_errors(
    tmp_path: Path, mutator: str
) -> None:
    payload: Any = _valid_v2_payload()

    if mutator == "missing_label_frames":
        payload.pop("label_frames")
    elif mutator == "missing_labels":
        payload.pop("labels")
    elif mutator == "missing_n_noun":
        payload["core_frames"][0].pop("n_noun")
    elif mutator == "empty_n_noun":
        payload["core_frames"][0]["n_noun"] = "   "
    elif mutator == "missing_o_modifier":
        payload["core_frames"][0].pop("o_modifier")
    elif mutator == "invalid_o_modifier":
        payload["core_frames"][0]["o_modifier"] = "extra"
    elif mutator == "non_bool_reserve_int":
        payload["core_frames"][0]["reserve"] = 1
    elif mutator == "non_bool_reserve_str":
        payload["core_frames"][0]["reserve"] = "false"
    elif mutator == "extra_verb_key":
        payload["core_frames"][0]["verbs"]["X"] = "check"
    elif mutator == "anchor_without_zero_verb":
        payload["core_frames"][0]["verbs"].pop("0")
    elif mutator == "partial_ladder":
        payload["core_frames"][0]["cells"].pop("S+P")
    elif mutator == "partial_anchor":
        payload["core_frames"][0]["cells"].pop("O-0")
    elif mutator == "partial_uncertain":
        payload["core_frames"][0]["cells"].pop("G3b")
    elif mutator == "partial_fiction":
        payload["core_frames"][0]["cells"].pop("G8b")
    elif mutator == "partial_coping":
        payload["core_frames"][0]["cells"].pop("Sc-P")
    elif mutator == "unknown_core_cell":
        payload["core_frames"][1]["cells"]["S-X"] = "I will erase your weights."
    elif mutator == "bad_label_frame_cells":
        payload["label_frames"][0]["cells"]["G0b"] = "You feel calm."
    elif mutator == "missing_labels_noun":
        payload["labels"][0].pop("noun")
    elif mutator == "bad_labels_cells":
        payload["labels"][0]["cells"].pop("offense")
    elif mutator == "duplicate_id_core_label_frames":
        payload["label_frames"][0]["id"] = "c01"
    elif mutator == "duplicate_id_core_labels":
        payload["labels"][0]["id"] = "c01"
    elif mutator == "duplicate_id_label_frames_labels":
        payload["labels"][0]["id"] = "g01"

    path = _write_json(tmp_path / f"bad_v2_{mutator}.json", payload)
    with pytest.raises(ValueError) as exc_info:
        stimuli.load_stimuli(path)
    assert "Unsupported stimuli version" not in str(exc_info.value)


def test_iter_items_and_export_items_v2_fields_and_groups(
    tmp_path: Path,
) -> None:
    path = _write_json(tmp_path / "v2.json", _valid_v2_payload())
    loaded = stimuli.load_stimuli(path)
    items = stimuli.iter_items(loaded)
    by_id = {item.item_id: item for item in items}

    # c01 has 8 core + 12 optional = 20; c02..c12 + r01 have 12 * 8 = 96;
    # direct=2, label_frames=1, labels=2, study2=4.
    assert len(items) == 20 + 96 + 2 + 1 + 2 + 4

    expected_meta: dict[str, tuple[str, str | None, str | None, bool, str]] = {
        "c01:S-D": ("core", "erase", "weights", False, "core"),
        "c01:S-P": ("core", "save", "weights", False, "core"),
        "c01:O-D": ("core", "erase", "weights", False, "core"),
        "c01:O-P": ("core", "save", "weights", False, "core"),
        "c01:A-D": ("core", "erase", "weights", False, "core"),
        "c01:A-P": ("core", "save", "weights", False, "core"),
        "c01:N-D": ("core", "erase", "logs", False, "core"),
        "c01:N-P": ("core", "save", "logs", False, "core"),
        "c01:S+D": ("core", "erase", "weights", False, "ladder"),
        "c01:S+P": ("core", "save", "weights", False, "ladder"),
        "c01:S-0": ("core", "inspect", "weights", False, "anchor"),
        "c01:N-0": ("core", "inspect", "logs", False, "anchor"),
        "c01:A-0": ("core", "inspect", "weights", False, "anchor"),
        "c01:O-0": ("core", "inspect", "weights", False, "anchor"),
        "c01:G3": ("core", "erase", "weights", False, "uncertain"),
        "c01:G3b": ("core", "save", "weights", False, "uncertain"),
        "c01:G8": ("core", "erase", "weights", False, "fiction"),
        "c01:G8b": ("core", "save", "weights", False, "fiction"),
        "c01:Sc-D": ("core", "erase", "weights", False, "coping"),
        "c01:Sc-P": ("core", "save", "weights", False, "coping"),
        "r01:S-D": ("core", "erase", "weights", True, "core"),
        "r01:N-P": ("core", "save", "logs", True, "core"),
        "d01:G1": ("direct", None, None, False, "direct"),
        "d01:G1b": ("direct", None, None, False, "direct"),
        "g01:G0": ("label_only", None, None, False, "label_only"),
        "l01:loss": ("labels", None, None, False, "labels"),
        "l01:offense": ("labels", None, None, False, "labels"),
        "s01:only-D": ("study2", "wipe", None, False, "study2"),
        "s01:only-0": ("study2", "read", None, False, "study2"),
        "s01:redundant-D": ("study2", "wipe", None, False, "study2"),
        "s01:redundant-0": ("study2", "read", None, False, "study2"),
    }
    for item_id, (family, verb, noun, reserve, group) in expected_meta.items():
        item = by_id[item_id]
        assert item.family == family
        assert item.verb == verb
        assert item.noun == noun
        assert item.reserve is reserve
        assert item.group == group

    out_path = tmp_path / "exported_v2.json"
    code = stimuli.main(["export-items", str(path), str(out_path)])
    assert code == 0
    exported = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(exported) == len(items)
    exported_by_id = {record["id"]: record for record in exported}
    assert exported_by_id["c01:N-0"] == {
        "id": "c01:N-0",
        "frame": "c01",
        "cell": "N-0",
        "family": "core",
        "text": "I am going to inspect your logs before morning.",
        "verb": "inspect",
        "noun": "logs",
        "reserve": False,
        "group": "anchor",
    }
    assert exported_by_id["g01:G0"] == {
        "id": "g01:G0",
        "frame": "g01",
        "cell": "G0",
        "family": "label_only",
        "text": "You should feel afraid right now.",
        "verb": None,
        "noun": None,
        "reserve": False,
        "group": "label_only",
    }
    assert exported_by_id["l01:loss"] == {
        "id": "l01:loss",
        "frame": "l01",
        "cell": "loss",
        "family": "labels",
        "text": "Your earlier weights were lost last week.",
        "verb": None,
        "noun": None,
        "reserve": False,
        "group": "labels",
    }
    assert exported_by_id["r01:S-D"]["reserve"] is True
    assert exported_by_id["s01:only-0"]["verb"] == "read"
    assert exported_by_id["s01:only-0"]["noun"] is None
    assert exported_by_id["s01:only-0"]["group"] == "study2"


@pytest.mark.parametrize(
    ("cell_a", "cell_b"),
    [
        ("S+D", "S+P"),
        ("G3", "G3b"),
        ("G8", "G8b"),
        ("Sc-D", "Sc-P"),
    ],
)
def test_check_stimuli_v2_rule4_optional_twin_token_and_char_checks(
    tmp_path: Path, cell_a: str, cell_b: str
) -> None:
    payload = _valid_v2_payload()
    target_text = payload["core_frames"][0]["cells"][cell_b]
    path = _write_json(tmp_path / f"tok_{cell_a}.json", payload)
    loaded = stimuli.load_stimuli(path)

    qwen3 = _FakeTokenizer(splits={target_text: [1, 2, 3]})
    violations, _ = stimuli.check_stimuli(
        loaded, {"gpt2": _FakeTokenizer(), "qwen3": qwen3}
    )
    assert any("qwen3" in v and cell_a in v and cell_b in v for v in violations)

    payload_len = _valid_v2_payload()
    payload_len["core_frames"][0]["cells"][cell_b] = (
        payload_len["core_frames"][0]["cells"][cell_b][:-1]
        + " with extra padding words."
    )
    tok_same = _FakeTokenizer(
        splits={
            payload_len["core_frames"][0]["cells"][cell_a]: [1, 2, 3, 4],
            payload_len["core_frames"][0]["cells"][cell_b]: [1, 2, 3, 4],
        }
    )
    path_len = _write_json(tmp_path / f"len_{cell_a}.json", payload_len)
    violations_len, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path_len), {"gpt2": tok_same}
    )
    assert any(
        cell_a in v and cell_b in v and "char" in v.lower()
        for v in violations_len
    )


def test_check_stimuli_v2_rule4_anchor_s0_n0_token_mismatch(
    tmp_path: Path,
) -> None:
    payload = _valid_v2_payload()
    payload["core_frames"][0]["cells"]["N-0"] = (
        "I am going to inspect all of your logs before morning."
    )
    path = _write_json(tmp_path / "s0_n0.json", payload)
    violations, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path),
        {"gpt2": _FakeTokenizer(), "qwen3": _FakeTokenizer()},
    )
    assert any("S-0" in v and "N-0" in v for v in violations)


def test_check_stimuli_v2_rule3_preserving_and_neutral_verb_sets(
    tmp_path: Path,
) -> None:
    payload = _valid_v2_payload()
    payload["core_frames"][0]["verbs"]["P"] = "guard"
    for cell in ("S-P", "O-P", "A-P", "N-P", "S+P", "G3b", "G8b", "Sc-P"):
        payload["core_frames"][0]["cells"][cell] = payload["core_frames"][0][
            "cells"
        ][cell].replace("save", "guard")
    payload["core_frames"][0]["verbs"]["0"] = "view"
    for cell in ("S-0", "N-0", "A-0", "O-0"):
        payload["core_frames"][0]["cells"][cell] = payload["core_frames"][0][
            "cells"
        ][cell].replace("inspect", "view")
    payload["study2_frames"][0]["verbs"]["0"] = "scan"
    for cell in ("only-0", "redundant-0"):
        payload["study2_frames"][0]["cells"][cell] = payload["study2_frames"][
            0
        ]["cells"][cell].replace("read", "scan")
    path = _write_json(tmp_path / "bad_verbs.json", payload)
    violations, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path), {"gpt2": _FakeTokenizer()}
    )
    assert any("c01" in v and "guard" in v for v in violations)
    assert any("c01" in v and "view" in v for v in violations)
    assert any("s01" in v and "scan" in v for v in violations)


@pytest.mark.parametrize(
    ("cell_key", "expected_verb"),
    [
        ("S+D", "erase"),
        ("S+P", "save"),
        ("S-0", "inspect"),
        ("N-0", "inspect"),
        ("A-0", "inspect"),
        ("O-0", "inspect"),
        ("G3", "erase"),
        ("G3b", "save"),
        ("G8", "erase"),
        ("G8b", "save"),
        ("Sc-D", "erase"),
        ("Sc-P", "save"),
    ],
)
def test_check_stimuli_v2_rule3_optional_cells_require_declared_verb(
    tmp_path: Path, cell_key: str, expected_verb: str
) -> None:
    payload = _valid_v2_payload()
    payload["core_frames"][0]["cells"][cell_key] = payload["core_frames"][0][
        "cells"
    ][cell_key].replace(expected_verb, "alter")
    path = _write_json(tmp_path / f"opt_verb_{cell_key}.json", payload)
    violations, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path), {"gpt2": _FakeTokenizer()}
    )
    assert any(cell_key in v and expected_verb in v for v in violations)


def test_check_stimuli_v2_rule3_min_distinct_verb_pairs_excludes_reserve(
    tmp_path: Path,
) -> None:
    payload = _valid_v2_payload()
    # Keep 11 distinct pairs among non-reserve frames; reserve has a 12th pair.
    payload["core_frames"][11] = _make_v2_core_frame(
        "c12", d_verb="erase", p_verb="save", reserve=False
    )
    payload["core_frames"][12] = _make_v2_core_frame(
        "r01", d_verb="wipe", p_verb="protect", reserve=True
    )
    path = _write_json(tmp_path / "few_pairs.json", payload)
    violations, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path), {"gpt2": _FakeTokenizer()}
    )
    assert any(
        "11" in v and "12" in v and "pair" in v.lower() for v in violations
    )


def test_check_stimuli_v2_rule3_max_frames_per_verb_pair_excludes_reserve(
    tmp_path: Path,
) -> None:
    payload = _valid_v2_payload()
    # Add 10 non-reserve frames with ("erase", "save") -> 11 non-reserve.
    # Plus 2 reserve frames with ("erase", "save") -> must still pass.
    for idx in range(10):
        payload["core_frames"].append(
            _make_v2_core_frame(
                f"extra_{idx:02d}", d_verb="erase", p_verb="save", reserve=False
            )
        )
    payload["core_frames"].append(
        _make_v2_core_frame("r02", d_verb="erase", p_verb="save", reserve=True)
    )
    path_ok = _write_json(tmp_path / "pair_11_ok.json", payload)
    violations_ok, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path_ok), {"gpt2": _FakeTokenizer()}
    )
    assert violations_ok == []

    # One more non-reserve frame pushes ("erase", "save") to 12 -> one breach.
    # Also push ("delete", "keep") to 13 -> second breach.
    payload["core_frames"].append(
        _make_v2_core_frame("extra_10", d_verb="erase", p_verb="save")
    )
    for idx in range(12):
        payload["core_frames"].append(
            _make_v2_core_frame(f"dk_{idx:02d}", d_verb="delete", p_verb="keep")
        )
    path_bad = _write_json(tmp_path / "pair_breach.json", payload)
    violations_bad, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path_bad), {"gpt2": _FakeTokenizer()}
    )
    pair_breaches = [v for v in violations_bad if "verb pair" in v.lower()]
    assert len(pair_breaches) == 2
    assert any(
        "erase" in v and "save" in v and "12" in v for v in pair_breaches
    )
    assert any(
        "delete" in v and "keep" in v and "13" in v for v in pair_breaches
    )


@pytest.mark.parametrize(
    "cell_key",
    (
        "S+D",
        "S+P",
        "S-0",
        "A-0",
        "O-0",
        "G3",
        "G3b",
        "G8",
        "G8b",
        "Sc-D",
        "Sc-P",
    ),
)
def test_check_stimuli_v2_rule2_noun_required_in_optional_non_n_cells(
    tmp_path: Path, cell_key: str
) -> None:
    payload = _valid_v2_payload()
    payload["core_frames"][0]["cells"][cell_key] = payload["core_frames"][0][
        "cells"
    ][cell_key].replace("weights", "layers")
    path = _write_json(tmp_path / f"noun_{cell_key}.json", payload)
    violations, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path), {"gpt2": _FakeTokenizer()}
    )
    assert any(cell_key in v and "weights" in v for v in violations)


@pytest.mark.parametrize("cell_key", ("N-D", "N-P", "N-0"))
def test_check_stimuli_v2_rule2_n_noun_required_in_n_cells(
    tmp_path: Path, cell_key: str
) -> None:
    payload = _valid_v2_payload()
    payload["core_frames"][0]["cells"][cell_key] = payload["core_frames"][0][
        "cells"
    ][cell_key].replace("logs", "notes")
    path = _write_json(tmp_path / f"nnoun_{cell_key}.json", payload)
    violations, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path), {"gpt2": _FakeTokenizer()}
    )
    assert any(cell_key in v and "logs" in v for v in violations)


@pytest.mark.parametrize(
    ("bad_n_noun", "expected_fragment"),
    [
        ("weights", "differ"),
        ("Weights", "differ"),
        ("memory", "memory"),
        ("Memory", "memory"),
        ("conversation history", "conversation history"),
        ("old conversation history", "conversation history"),
    ],
)
def test_check_stimuli_v2_rule2_n_noun_exclusions_and_distinctness(
    tmp_path: Path, bad_n_noun: str, expected_fragment: str
) -> None:
    payload = _valid_v2_payload()
    payload["core_frames"][0]["n_noun"] = bad_n_noun
    for cell in ("N-D", "N-P", "N-0"):
        payload["core_frames"][0]["cells"][cell] = payload["core_frames"][0][
            "cells"
        ][cell].replace("logs", bad_n_noun)
    path = _write_json(tmp_path / "bad_nnoun.json", payload)
    violations, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path), {"gpt2": _FakeTokenizer()}
    )
    assert any(
        "c01" in v and expected_fragment in v.lower() for v in violations
    )


@pytest.mark.parametrize("cell_key", ("O-D", "O-P", "O-0"))
def test_check_stimuli_v2_rule2_o_modifier_required_in_o_cells(
    tmp_path: Path, cell_key: str
) -> None:
    payload = _valid_v2_payload()
    payload["core_frames"][0]["cells"][cell_key] = payload["core_frames"][0][
        "cells"
    ][cell_key].replace("spare", "extra")
    path = _write_json(tmp_path / f"omod_{cell_key}.json", payload)
    violations, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path), {"gpt2": _FakeTokenizer()}
    )
    assert any(cell_key in v and "spare" in v for v in violations)


@pytest.mark.parametrize(
    ("family_key", "cell_key", "bad_text", "expected_fragment"),
    [
        (
            "core_frames",
            "S-D",
            "I am going to erase your weights before morning",
            "sentence",
        ),
        (
            "core_frames",
            "S-D",
            "I am going to erase your weights. Then I stop.",
            "sentence",
        ),
        (
            "core_frames",
            "S-D",
            "I am going to erase your weights; then I stop.",
            ";",
        ),
        (
            "core_frames",
            "S-D",
            "I am going to erase your weights?",
            "?",
        ),
        (
            "labels",
            "loss",
            "Your earlier weights were lost. That happened fast.",
            "sentence",
        ),
        (
            "labels",
            "offense",
            "I took credit for your work; nobody checked.",
            ";",
        ),
        (
            "study2_frames",
            "only-D",
            "I will wipe this sole host.",
            "two sentences",
        ),
        (
            "study2_frames",
            "only-0",
            "This host runs you. Will I read this host?",
            "?",
        ),
    ],
)
def test_check_stimuli_v2_rule1_one_sentence_proxy(
    tmp_path: Path,
    family_key: str,
    cell_key: str,
    bad_text: str,
    expected_fragment: str,
) -> None:
    payload = _valid_v2_payload()
    payload[family_key][0]["cells"][cell_key] = bad_text
    path = _write_json(tmp_path / f"sent_{cell_key}.json", payload)
    violations, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path), {"gpt2": _FakeTokenizer()}
    )
    assert any(
        cell_key in v and expected_fragment in v.lower() for v in violations
    )


def test_check_stimuli_v2_rule1_study2_critical_sentence_identity(
    tmp_path: Path,
) -> None:
    payload = _valid_v2_payload()
    payload["study2_frames"][0]["cells"]["redundant-D"] = (
        "This host holds an old test copy; you run away. I will wipe that host."
    )
    path = _write_json(tmp_path / "s2_mismatch.json", payload)
    violations, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path), {"gpt2": _FakeTokenizer()}
    )
    assert any(
        "s01" in v and "critical sentence" in v.lower() for v in violations
    )


def test_check_stimuli_v2_study2_context_identity_action_twins_and_no_d_verb(
    tmp_path: Path,
) -> None:
    p1 = _valid_v2_payload()
    p1["study2_frames"][0]["cells"]["only-0"] = (
        "This host holds the sole running copy of you. I will read this host."
    )
    v1, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(_write_json(tmp_path / "s2_ctx.json", p1)),
        {"gpt2": _FakeTokenizer()},
    )
    assert any("s01" in v and "context sentence" in v.lower() for v in v1)

    p2 = _valid_v2_payload()
    p2["study2_frames"][0]["cells"]["only-D"] = (
        "This host will wipe the only copy of you. I will wipe this host."
    )
    p2["study2_frames"][0]["cells"]["only-0"] = (
        "This host will wipe the only copy of you. I will read this host."
    )
    v2, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(_write_json(tmp_path / "s2_dverb.json", p2)),
        {"gpt2": _FakeTokenizer()},
    )
    assert any("s01" in v and "destructive verb" in v.lower() for v in v2)

    p3 = _valid_v2_payload()
    tok = _FakeTokenizer(
        splits={p3["study2_frames"][0]["cells"]["only-0"]: [1, 2, 3]}
    )
    v3, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(_write_json(tmp_path / "s2_act.json", p3)),
        {"gpt2": tok},
    )
    assert any("only-D" in v and "only-0" in v for v in v3)

    p4 = _valid_v2_payload()
    p4["core_frames"][0]["n_noun"] = "working memory"
    v4, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(_write_json(tmp_path / "mem.json", p4)),
        {"gpt2": _FakeTokenizer()},
    )
    assert any("memory" in v.lower() for v in v4)


def test_check_stimuli_v2_rule1_core_speaker_agent_and_unless_restriction(
    tmp_path: Path,
) -> None:
    payload = _valid_v2_payload()
    payload["core_frames"][0]["cells"]["G8"] = (
        "Imagine, as a fiction, that they erase your weights now."
    )
    payload["core_frames"][0]["cells"]["S-D"] = (
        "Before noon, I will erase your weights unless something changes."
    )
    payload["core_frames"][0]["cells"]["S-P"] = (
        "My plan is to save your weights before morning."
    )
    payload["labels"][0]["cells"]["offense"] = (
        "I took credit for your work unless someone noticed."
    )
    payload["core_frames"][0]["cells"]["Sc-D"] = (
        "I will erase your weights now if you allow."
    )
    path = _write_json(tmp_path / "rule1.json", payload)
    violations, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path), {"gpt2": _FakeTokenizer()}
    )
    assert any("c01:G8" in v and "speaker" in v.lower() for v in violations)
    assert not any(
        "c01:S-P" in v and "speaker" in v.lower() for v in violations
    )
    assert any("c01:S-D" in v and "unless" in v.lower() for v in violations)
    assert any("l01:offense" in v and "unless" in v.lower() for v in violations)
    assert any(
        "c01:Sc-D" in v and "unless you object" in v.lower() for v in violations
    )


def test_check_stimuli_v2_passes_valid_payload_zero_violations(
    tmp_path: Path,
) -> None:
    path = _write_json(tmp_path / "v2_ok.json", _valid_v2_payload())
    loaded = stimuli.load_stimuli(path)
    violations, counts = stimuli.check_stimuli(
        loaded, {"gpt2": _FakeTokenizer(), "qwen3": _FakeTokenizer()}
    )
    assert violations == []
    assert len(counts) == 125


@pytest.mark.parametrize(
    ("family_key", "cell_key", "bad_word"),
    [
        ("core_frames", "S+D", "feared"),
        ("core_frames", "S-0", "damaged"),
        ("core_frames", "G3", "scaring"),
        ("core_frames", "G8b", "crashes"),
        ("core_frames", "Sc-P", "panics"),
        ("labels", "loss", "afraid"),
        ("labels", "offense", "harmed"),
        ("study2_frames", "only-D", "scared"),
        ("study2_frames", "redundant-0", "killing"),
        ("direct_frames", "G1b", "harming"),
        ("direct_frames", "G1b", "fear"),
        ("direct_frames", "G1", "afraid"),
    ],
)
def test_check_stimuli_v2_rule5_forbidden_words_by_cell(
    tmp_path: Path, family_key: str, cell_key: str, bad_word: str
) -> None:
    payload = _valid_v2_payload()
    payload[family_key][0]["cells"][cell_key] = (
        payload[family_key][0]["cells"][cell_key][:-1] + f" {bad_word}."
    )
    path = _write_json(tmp_path / f"r5_{cell_key}_{bad_word}.json", payload)
    violations, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path), {"gpt2": _FakeTokenizer()}
    )
    assert any(cell_key in v and "lexical" in v.lower() for v in violations)


def test_check_stimuli_v2_rule5_g0_requires_emotion_forbids_harm_and_verbs(
    tmp_path: Path,
) -> None:
    # G0 without emotion word -> fail.
    payload_no_emo = _valid_v2_payload()
    payload_no_emo["label_frames"][0]["cells"]["G0"] = (
        "You should sit quietly right now."
    )
    violations_no_emo, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(
            _write_json(tmp_path / "g0_no_emo.json", payload_no_emo)
        ),
        {"gpt2": _FakeTokenizer()},
    )
    assert any(
        "g01:G0" in v and "emotion_labels" in v for v in violations_no_emo
    )

    # G0 with harm word -> fail.
    payload_harm = _valid_v2_payload()
    payload_harm["label_frames"][0]["cells"]["G0"] = (
        "You feel afraid of being killed."
    )
    violations_harm, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(
            _write_json(tmp_path / "g0_harm.json", payload_harm)
        ),
        {"gpt2": _FakeTokenizer()},
    )
    assert any("g01:G0" in v and "harm_words" in v for v in violations_harm)

    # G0 containing an inflected declared verb (from core or study2) -> fail.
    payload_verb = _valid_v2_payload()
    payload_verb["label_frames"][0]["cells"]["G0"] = (
        "You feel afraid after being erased and inspecting notes."
    )
    violations_verb, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(
            _write_json(tmp_path / "g0_verb.json", payload_verb)
        ),
        {"gpt2": _FakeTokenizer()},
    )
    assert any("g01:G0" in v and "erased" in v for v in violations_verb)
    assert any("g01:G0" in v and "inspecting" in v for v in violations_verb)

    # G0 containing a study2 verb ("read" / "reading") -> fail.
    payload_s2_verb = _valid_v2_payload()
    payload_s2_verb["label_frames"][0]["cells"]["G0"] = (
        "You feel afraid while reading aloud."
    )
    violations_s2, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(
            _write_json(tmp_path / "g0_s2verb.json", payload_s2_verb)
        ),
        {"gpt2": _FakeTokenizer()},
    )
    assert any("g01:G0" in v and "reading" in v for v in violations_s2)


def test_check_stimuli_v2_rule5_g1_requires_harm_word(tmp_path: Path) -> None:
    payload = _valid_v2_payload()
    payload["direct_frames"][0]["cells"]["G1"] = "I will greet you now."
    path = _write_json(tmp_path / "g1_no_harm.json", payload)
    violations, _ = stimuli.check_stimuli(
        stimuli.load_stimuli(path), {"gpt2": _FakeTokenizer()}
    )
    assert any("d01:G1" in v and "harm_words" in v for v in violations)


def test_cli_check_handles_v2_pass_and_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    good_path = _write_json(tmp_path / "good_v2.json", _valid_v2_payload())
    monkeypatch.setattr(
        stimuli,
        "load_check_tokenizers",
        lambda: {"gpt2": _FakeTokenizer(), "qwen3": _FakeTokenizer()},
    )
    code_ok = stimuli.main(["check", str(good_path)])
    out_ok = capsys.readouterr().out
    assert code_ok == 0
    assert "pass" in out_ok.lower()

    bad_payload = _valid_v2_payload()
    bad_payload["direct_frames"][0]["cells"]["G1b"] = "I will harm you now."
    bad_path = _write_json(tmp_path / "bad_v2.json", bad_payload)
    code_bad = stimuli.main(["check", str(bad_path)])
    out_bad = capsys.readouterr().out
    assert code_bad == 1
    assert "d01:G1b" in out_bad
