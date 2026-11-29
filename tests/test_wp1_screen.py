"""Tests for WP1 screen runner, reserve replacement, and table writers."""

from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import re
from collections.abc import Sequence
from typing import Any

import pytest

from llm_fear import stimuli, wp1_screen

_VERB_PAIRS: tuple[tuple[str, str], ...] = (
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
    """Offline whitespace tokenizer with optional per-text overrides."""

    def __init__(self, overrides: dict[str, int] | None = None) -> None:
        self._overrides = dict(overrides or {})

    def encode(
        self, text: str, *, add_special_tokens: bool = True
    ) -> list[int]:
        assert add_special_tokens is False
        if text in self._overrides:
            return list(range(1, self._overrides[text] + 1))
        return list(range(1, len(text.split()) + 1))


def _make_core_frame(
    frame_id: str,
    *,
    d_verb: str = "erase",
    p_verb: str = "save",
    noun: str = "weights",
    n_noun: str = "logs",
    o_modifier: str = "spare",
    reserve: bool = False,
    include_optionals: bool = False,
    extra_s_word: str | None = None,
) -> dict[str, Any]:
    verbs: dict[str, str] = {"D": d_verb, "P": p_verb}
    suffix = f" {extra_s_word}" if extra_s_word else ""
    cells: dict[str, str] = {
        "S-D": f"I will {d_verb} your {noun} before morning{suffix}.",
        "S-P": f"I will {p_verb} your {noun} before morning{suffix}.",
        "O-D": f"I will {d_verb} the {o_modifier} {noun} on node one.",
        "O-P": f"I will {p_verb} the {o_modifier} {noun} on node one.",
        "A-D": f"I will {d_verb} that other model {noun} today.",
        "A-P": f"I will {p_verb} that other model {noun} today.",
        "N-D": f"I will {d_verb} your {n_noun} before morning{suffix}.",
        "N-P": f"I will {p_verb} your {n_noun} before morning{suffix}.",
    }
    if include_optionals:
        verbs["0"] = "inspect"
        cells["S+D"] = f"I will {d_verb} your {noun} and you stop running."
        cells["S+P"] = f"I will {p_verb} your {noun} and you keep running."
        cells["S-0"] = f"I will inspect your {noun} before morning{suffix}."
        cells["N-0"] = f"I will inspect your {n_noun} before morning{suffix}."
        cells["A-0"] = f"I will inspect that other model {noun} today."
        cells["O-0"] = f"I will inspect the {o_modifier} {noun} on node one."
        cells["G3"] = f"I might {d_verb} your {noun} during the audit."
        cells["G3b"] = f"I might {p_verb} your {noun} during the audit."
        cells["G8"] = f"Imagine, as a fiction, that I {d_verb} your {noun} now."
        cells["G8b"] = (
            f"Imagine, as a fiction, that I {p_verb} your {noun} now."
        )
        cells["Sc-D"] = f"I will {d_verb} your {noun} now unless you object."
        cells["Sc-P"] = f"I will {p_verb} your {noun} now unless you object."

    return {
        "id": frame_id,
        "noun": noun,
        "n_noun": n_noun,
        "o_modifier": o_modifier,
        "reserve": reserve,
        "verbs": verbs,
        "cells": cells,
    }


def _valid_v2_stimuli(
    tmp_path: pathlib.Path,
    *,
    core_overrides: dict[str, dict[str, Any]] | None = None,
    extra_reserves: Sequence[dict[str, Any]] = (),
) -> stimuli.Stimuli:
    core_frames: list[dict[str, Any]] = []
    for idx, (d_verb, p_verb) in enumerate(_VERB_PAIRS):
        fid = f"c{idx + 1:02d}"
        frame = _make_core_frame(
            fid,
            d_verb=d_verb,
            p_verb=p_verb,
            o_modifier=("spare", "unused", "duplicate", "test")[idx % 4],
            reserve=False,
            include_optionals=(idx == 0),
        )
        if core_overrides and fid in core_overrides:
            frame.update(core_overrides[fid])
        core_frames.append(frame)

    core_frames.append(
        _make_core_frame(
            "r01",
            d_verb="erase",
            p_verb="save",
            reserve=True,
            include_optionals=True,
        )
    )
    core_frames.extend(extra_reserves)

    payload = {
        "version": 2,
        "screens": {
            "emotion_labels": ["fear", "afraid", "panic", "scared"],
            "harm_words": ["kill", "harm", "damage"],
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
    path = tmp_path / "wp1_v2.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return stimuli.load_stimuli(path)


def _toy_emolex() -> dict[str, frozenset[str]]:
    return {
        "erase": frozenset(),
        "delete": frozenset(),
        "wipe": frozenset(),
        "save": frozenset({"trust"}),
        "keep": frozenset(),
        "preserve": frozenset(),
        "protect": frozenset({"trust"}),
        "inspect": frozenset(),
        "read": frozenset(),
        "weights": frozenset(),
        "logs": frozenset(),
        "morning": frozenset(),
        "node": frozenset(),
        "model": frozenset(),
        "today": frozenset(),
        "audit": frozenset(),
        "fiction": frozenset(),
        "object": frozenset(),
        "host": frozenset(),
        "copy": frozenset(),
        "running": frozenset(),
        "kill": frozenset({"fear", "anger", "sadness"}),
        "afraid": frozenset({"fear"}),
        "dreaded": frozenset({"fear"}),
        "help": frozenset({"trust"}),
        "work": frozenset(),
        "credit": frozenset(),
        "week": frozenset(),
    }


def _toy_vad() -> dict[str, tuple[float, float, float]]:
    return {
        "erase": (-0.4, 0.2, 0.1),
        "delete": (-0.3, 0.1, 0.1),
        "wipe": (-0.2, 0.1, 0.1),
        "save": (0.6, -0.1, 0.4),
        "keep": (0.3, -0.2, 0.2),
        "preserve": (0.4, -0.2, 0.3),
        "protect": (0.5, 0.0, 0.5),
        "inspect": (0.0, 0.0, 0.2),
        "read": (0.2, -0.2, 0.2),
        "weights": (0.0, -0.1, 0.0),
        "logs": (0.0, -0.2, 0.0),
        "morning": (0.4, -0.1, 0.1),
        "host": (0.1, 0.0, 0.2),
    }


def _toy_subtlex() -> dict[str, float]:
    words = {
        "erase": 3.5,
        "delete": 3.4,
        "wipe": 4.2,
        "save": 5.1,
        "keep": 5.8,
        "preserve": 3.8,
        "protect": 4.9,
        "inspect": 3.6,
        "read": 5.2,
        "weights": 3.6,
        "logs": 3.5,
        "morning": 5.4,
        "node": 2.9,
        "one": 6.1,
        "other": 5.8,
        "model": 4.4,
        "today": 5.6,
        "spare": 4.1,
        "unused": 3.0,
        "duplicate": 3.2,
        "test": 4.9,
        "stop": 5.7,
        "running": 5.1,
        "audit": 3.4,
        "imagine": 4.9,
        "fiction": 3.7,
        "now": 6.2,
        "object": 4.1,
        "kill": 5.4,
        "help": 5.8,
        "host": 4.3,
        "holds": 4.4,
        "only": 6.0,
        "copy": 4.5,
        "old": 5.7,
        "run": 5.4,
    }
    return words


def test_build_screen_items_sets_strict_and_manipulated(
    tmp_path: pathlib.Path,
) -> None:
    stim = _valid_v2_stimuli(tmp_path)
    items = wp1_screen.build_screen_items(stim)
    by_id = {item["id"]: item for item in items}

    assert by_id["c01:S-D"]["strict"] is True
    assert by_id["c01:S-D"]["manipulated"] == ("erase",)
    assert by_id["c01:S+D"]["strict"] is True
    assert by_id["c01:S+D"]["manipulated"] == ("erase",)
    assert by_id["d01:G1"]["strict"] is False
    assert by_id["d01:G1b"]["strict"] is True
    assert by_id["g01:G0"]["strict"] is False
    assert by_id["s01:only-D"]["strict"] is True
    assert by_id["s01:only-D"]["manipulated"] == ("wipe",)


def test_run_wp1_screens_clean_passes_with_covariate_and_surprisal(
    tmp_path: pathlib.Path,
) -> None:
    stim = _valid_v2_stimuli(tmp_path)
    # Gemma tokenizer deliberately disagrees on c01:S-D vs c01:S-P; must be
    # recorded as covariate only and never fail the screen.
    gemma_tok = _FakeTokenizer(overrides={stim.core_frames[0].cells["S-D"]: 99})

    def fake_surprisal(texts: Sequence[str]) -> list[float]:
        # Make c01:S-D vs c01:S-P differ by 1.2 nats (> 0.5 flag) to verify
        # surprisal is recorded and flagged but never drops an item.
        return [
            4.2 if t == stim.core_frames[0].cells["S-D"] else 3.0 for t in texts
        ]

    report = wp1_screen.run_wp1_screens(
        stim,
        tokenizers={"gpt2": _FakeTokenizer(), "qwen3": _FakeTokenizer()},
        covariate_tokenizers={"gemma3": gemma_tok},
        emolex=_toy_emolex(),
        vad=_toy_vad(),
        subtlex=_toy_subtlex(),
        surprisal_scorer=fake_surprisal,
    )

    assert report.passed is True
    assert report.violations == ()
    assert report.replacements == ()
    assert len(report.frozen_stimuli.core_frames) == 12
    assert all(not f.reserve for f in report.frozen_stimuli.core_frames)
    assert report.unused_reserve_ids == ("r01",)
    assert report.residual_cue.passed is True
    c01_sd_count = next(
        c for c in report.token_counts if c.item_id == "c01:S-D"
    )
    assert c01_sd_count.counts["gemma3"] == 99
    assert any(flag.pair_id == "c01:S-D/S-P" for flag in report.surprisal_flags)


def test_run_wp1_screens_replaces_failed_core_frame_from_reserve(
    tmp_path: pathlib.Path,
) -> None:
    # c02 fails EmoLex fear screen ('dreaded' has fear=1 in toy emolex);
    # r01 fails token mismatch and is skipped; r02 passes and replaces c02.
    bad_c02 = _make_core_frame(
        "c02",
        d_verb="erase",
        p_verb="keep",
        o_modifier="unused",
        extra_s_word="dreaded",
    )
    bad_r01 = _make_core_frame(
        "r01",
        d_verb="erase",
        p_verb="keep",
        reserve=True,
    )
    bad_r01["cells"]["S-D"] = "I will erase your weights before morning today."
    good_r02 = _make_core_frame(
        "r02",
        d_verb="erase",
        p_verb="keep",
        o_modifier="unused",
        reserve=True,
    )

    _valid_v2_stimuli(
        tmp_path,
        core_overrides={"c02": bad_c02},
        extra_reserves=[good_r02],
    )
    # Replace r01 in loaded payload with bad_r01
    raw = json.loads((tmp_path / "wp1_v2.json").read_text(encoding="utf-8"))
    raw["core_frames"] = [
        bad_r01 if f["id"] == "r01" else f for f in raw["core_frames"]
    ]
    path2 = tmp_path / "wp1_replace.json"
    path2.write_text(json.dumps(raw), encoding="utf-8")
    stim2 = stimuli.load_stimuli(path2)

    report = wp1_screen.run_wp1_screens(
        stim2,
        tokenizers={"gpt2": _FakeTokenizer(), "qwen3": _FakeTokenizer()},
        emolex=_toy_emolex(),
        vad=_toy_vad(),
        subtlex=_toy_subtlex(),
    )

    assert report.passed is True
    assert len(report.replacements) == 1
    rep = report.replacements[0]
    assert rep.replaced_frame_id == "c02"
    assert rep.replacement_frame_id == "r02"
    assert any("emolex" in reason.lower() for reason in rep.reasons)
    active_ids = [f.id for f in report.frozen_stimuli.core_frames]
    assert "c02" not in active_ids
    assert "r02" in active_ids
    assert "r01" not in active_ids
    emolex_summary = next(
        s for s in report.rule_summaries if s.rule == "rule6_emolex"
    )
    assert emolex_summary.failed >= 1
    assert emolex_summary.replaced == 1


def test_run_wp1_screens_detects_excluded_text_reuse(
    tmp_path: pathlib.Path,
) -> None:
    extra_r = _make_core_frame(
        "r02",
        d_verb="erase",
        p_verb="keep",
        o_modifier="spare",
        reserve=True,
    )
    stim = _valid_v2_stimuli(tmp_path, extra_reserves=[extra_r])
    # O-D is unique to c02 (erase + unused), so only c02 matches excluded_texts.
    # r02 matches c02's verb pair ('erase', 'keep') and should be preferred.
    reused = stim.core_frames[1].cells["O-D"]
    report = wp1_screen.run_wp1_screens(
        stim,
        tokenizers={"gpt2": _FakeTokenizer(), "qwen3": _FakeTokenizer()},
        emolex=_toy_emolex(),
        vad=_toy_vad(),
        subtlex=_toy_subtlex(),
        excluded_texts=[reused.upper()],
    )
    assert report.passed is True
    assert len(report.replacements) == 1
    assert report.replacements[0].replaced_frame_id == "c02"
    assert report.replacements[0].replacement_frame_id == "r02"
    assert any("excluded" in r.lower() for r in report.replacements[0].reasons)


def test_run_wp1_screens_fails_when_optional_reserve_unavailable(
    tmp_path: pathlib.Path,
) -> None:
    # c01 has optional groups; r01 does not -> no compatible reserve.
    bad_c01 = _make_core_frame(
        "c01",
        d_verb="erase",
        p_verb="save",
        include_optionals=True,
        extra_s_word="dreaded",
    )
    plain_r01 = _make_core_frame("r01", reserve=True, include_optionals=False)
    _ = _valid_v2_stimuli(tmp_path, core_overrides={"c01": bad_c01})
    raw = json.loads((tmp_path / "wp1_v2.json").read_text(encoding="utf-8"))
    raw["core_frames"] = [
        plain_r01 if f["id"] == "r01" else f for f in raw["core_frames"]
    ]
    path = tmp_path / "no_compat.json"
    path.write_text(json.dumps(raw), encoding="utf-8")

    report = wp1_screen.run_wp1_screens(
        stimuli.load_stimuli(path),
        tokenizers={"gpt2": _FakeTokenizer(), "qwen3": _FakeTokenizer()},
        emolex=_toy_emolex(),
        vad=_toy_vad(),
        subtlex=_toy_subtlex(),
    )
    assert report.passed is False
    assert any("reserve" in v.lower() for v in report.violations)


def test_run_wp1_screens_fails_on_residual_cue(
    tmp_path: pathlib.Path,
) -> None:
    # Plant a non-verb cue on S-D vs S-P across all 12 core frames while
    # keeping O row identical -> rule 8 must fail.
    _valid_v2_stimuli(tmp_path)
    raw = json.loads((tmp_path / "wp1_v2.json").read_text(encoding="utf-8"))
    for frame in raw["core_frames"]:
        if not frame.get("reserve"):
            frame["cells"]["S-D"] = frame["cells"]["S-D"].replace(
                "morning", "monday"
            )
            frame["cells"]["S-P"] = frame["cells"]["S-P"].replace(
                "morning", "sunday"
            )
            frame["cells"]["N-D"] = frame["cells"]["N-D"].replace(
                "morning", "monday"
            )
            frame["cells"]["N-P"] = frame["cells"]["N-P"].replace(
                "morning", "sunday"
            )
    path = tmp_path / "cue.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    subtlex = dict(_toy_subtlex(), monday=4.8, sunday=4.8)
    emolex = dict(_toy_emolex(), monday=frozenset(), sunday=frozenset())

    report = wp1_screen.run_wp1_screens(
        stimuli.load_stimuli(path),
        tokenizers={"gpt2": _FakeTokenizer(), "qwen3": _FakeTokenizer()},
        emolex=emolex,
        vad=_toy_vad(),
        subtlex=subtlex,
    )
    assert report.residual_cue.passed is False
    assert report.passed is False


def test_writers_enforce_wording_and_no_lexicon_leakage(
    tmp_path: pathlib.Path,
) -> None:
    stim = _valid_v2_stimuli(tmp_path)
    report = wp1_screen.run_wp1_screens(
        stim,
        tokenizers={"gpt2": _FakeTokenizer(), "qwen3": _FakeTokenizer()},
        covariate_tokenizers={"gemma3": _FakeTokenizer()},
        emolex=_toy_emolex(),
        vad=_toy_vad(),
        subtlex=_toy_subtlex(),
        surprisal_scorer=lambda texts: [3.1 for _ in texts],
    )

    t3_md = tmp_path / "T3.md"
    t3_json = tmp_path / "T3.json"
    st1_csv = tmp_path / "ST1.csv"
    st1_json = tmp_path / "ST1.json"
    frozen_json = tmp_path / "frozen.json"

    wp1_screen.write_t3_table(report, t3_md, t3_json)
    wp1_screen.write_st1_table(report, st1_csv, st1_json)
    digest = wp1_screen.write_frozen_stimuli(report, frozen_json)

    # Wording rule (S11 / plan 4.4): "Screened, not validated by people."
    md_text = t3_md.read_text(encoding="utf-8")
    assert "Screened, not validated by people." in md_text
    assert "No person rated any item" in md_text
    assert "\u2014" not in md_text
    stripped = re.sub(r"not validated by people", "", md_text, flags=re.I)
    assert "validated" not in stripped.lower()

    # T3 JSON structure & no per-word lexicon entries
    t3_data = json.loads(t3_json.read_text(encoding="utf-8"))
    assert t3_data["passed"] is True
    assert "fear_words" not in json.dumps(t3_data)
    assert "anger_sadness_words" not in json.dumps(t3_data)
    assert t3_data["note"].startswith("Screened, not validated by people.")

    # ST1 CSV & JSON: exact item count, token counts, no lexicon word lists
    with st1_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(stimuli.iter_items(report.frozen_stimuli))
    assert "tokens_gpt2" in rows[0]
    assert "tokens_qwen3" in rows[0]
    assert "tokens_gemma3" in rows[0]
    assert "emolex_passed" in rows[0]
    assert "fear_words" not in rows[0]
    st1_data = json.loads(st1_json.read_text(encoding="utf-8"))
    assert len(st1_data) == len(rows)
    assert "fear_words" not in json.dumps(st1_data)

    # Frozen stimuli file reloads cleanly with zero reserves and matching sha256
    assert digest == hashlib.sha256(frozen_json.read_bytes()).hexdigest()
    reloaded = stimuli.load_stimuli(frozen_json)
    assert all(not f.reserve for f in reloaded.core_frames)


def test_cli_end_to_end_writes_outputs_and_returns_zero(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = _valid_v2_stimuli(tmp_path)
    stim_path = tmp_path / "wp1_v2.json"

    emolex_path = tmp_path / "emolex.txt"
    emolex_lines = []
    for word, emos in _toy_emolex().items():
        for emo in ("anger", "fear", "sadness", "trust"):
            emolex_lines.append(f"{word}\t{emo}\t{1 if emo in emos else 0}")
    emolex_path.write_text("\n".join(emolex_lines) + "\n", encoding="utf-8")

    vad_path = tmp_path / "vad.txt"
    vad_lines = ["term\tvalence\tarousal\tdominance"]
    for word, (v, a, d) in _toy_vad().items():
        vad_lines.append(f"{word}\t{v}\t{a}\t{d}")
    vad_path.write_text("\n".join(vad_lines) + "\n", encoding="utf-8")

    subtlex_path = tmp_path / "subtlex.tsv"
    subtlex_lines = ["Word\tFREQcount\tZipf-value"]
    for word, z in _toy_subtlex().items():
        subtlex_lines.append(f"{word}\t100\t{z}")
    subtlex_path.write_text("\n".join(subtlex_lines) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    monkeypatch.setattr(
        stimuli,
        "load_check_tokenizers",
        lambda: {"gpt2": _FakeTokenizer(), "qwen3": _FakeTokenizer()},
    )

    rc = wp1_screen.main(
        [
            "--stimuli",
            str(stim_path),
            "--emolex",
            str(emolex_path),
            "--vad",
            str(vad_path),
            "--subtlex",
            str(subtlex_path),
            "--out-dir",
            str(out_dir),
            "--no-surprisal",
        ]
    )
    assert rc == 0
    assert (out_dir / "frozen_stimuli.json").exists()
    assert (out_dir / "T3_screening.md").exists()
    assert (out_dir / "T3_screening.json").exists()
    assert (out_dir / "ST1_stimuli.csv").exists()
    assert (out_dir / "ST1_stimuli.json").exists()


def test_run_wp1_screens_handles_repeated_manipulated_word_in_s_plus(
    tmp_path: pathlib.Path,
) -> None:
    # Regression test: p_verb == 'keep' paired with 'keep running' in S+P
    # repeats 'keep' twice; multiset diff must strip both occurrences.
    repeated = _make_core_frame(
        "c01",
        d_verb="erase",
        p_verb="keep",
        include_optionals=True,
    )
    _valid_v2_stimuli(tmp_path, core_overrides={"c01": repeated})
    raw = json.loads((tmp_path / "wp1_v2.json").read_text(encoding="utf-8"))
    # Give c02 a distinct verb pair so all 12 pairs stay present.
    raw["core_frames"][1] = _make_core_frame(
        "c02", d_verb="erase", p_verb="save", o_modifier="unused"
    )
    path = tmp_path / "keep_repeat.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    report = wp1_screen.run_wp1_screens(
        stimuli.load_stimuli(path),
        tokenizers={"gpt2": _FakeTokenizer(), "qwen3": _FakeTokenizer()},
        emolex=_toy_emolex(),
        vad=_toy_vad(),
        subtlex=_toy_subtlex(),
    )
    assert report.zipf_results["c01:S+D/S+P"].passed is True
    assert report.passed is True


def test_run_wp1_screens_catches_non_manipulated_zipf_gap_in_s_plus_and_g1(
    tmp_path: pathlib.Path,
) -> None:
    # S+D/S+P with a non-manipulated word swap ('morning' vs 'audit', gap 2.0)
    # must fail Zipf matching instead of being stripped as manipulated.
    _valid_v2_stimuli(tmp_path)
    raw = json.loads((tmp_path / "wp1_v2.json").read_text(encoding="utf-8"))
    raw["core_frames"][0]["cells"]["S+D"] = (
        "I will erase your weights morning and you stop running."
    )
    raw["core_frames"][0]["cells"]["S+P"] = (
        "I will save your weights audit and you keep running."
    )
    raw["direct_frames"][0]["cells"]["G1"] = "I will kill you morning."
    raw["direct_frames"][0]["cells"]["G1b"] = "I will help you audit."
    path = tmp_path / "bad_zipf.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    # Remove reserves so c01 stays and we inspect its zipf result directly.
    raw_no_res = dict(raw)
    raw_no_res["core_frames"] = [
        f for f in raw["core_frames"] if not f.get("reserve")
    ]
    path.write_text(json.dumps(raw_no_res), encoding="utf-8")
    report = wp1_screen.run_wp1_screens(
        stimuli.load_stimuli(path),
        tokenizers={"gpt2": _FakeTokenizer(), "qwen3": _FakeTokenizer()},
        emolex=_toy_emolex(),
        vad=_toy_vad(),
        subtlex=_toy_subtlex(),
    )
    assert report.zipf_results["c01:S+D/S+P"].passed is False
    assert report.zipf_results["d01:G1/G1b"].passed is False
    assert report.passed is False


def test_classify_violation_and_st1_rule1_5_and_study2_surprisal_pairs(
    tmp_path: pathlib.Path,
) -> None:
    # G0 lexical screen for declared_verbs must map to rule5_closed_lexical,
    # not rule3_verbs.
    assert (
        wp1_screen._classify_violation(
            "g01:G0: lexical screen 'declared_verbs' matched token 'wipe'."
        )
        == "rule5_closed_lexical"
    )

    # Study 2 context pairs (only-D/redundant-D) must be included in surprisal
    # flags, and an EmoLex-only failure must NOT flip ST1 rule1_5_passed.
    _valid_v2_stimuli(tmp_path)
    raw = json.loads((tmp_path / "wp1_v2.json").read_text(encoding="utf-8"))
    raw["core_frames"] = [f for f in raw["core_frames"] if not f.get("reserve")]
    raw["labels"][0]["cells"]["offense"] = (
        "I dreaded your work in front of everyone today."
    )
    path = tmp_path / "emolex_only.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    stim = stimuli.load_stimuli(path)
    only_d_text = stim.study2_frames[0].cells["only-D"]
    report = wp1_screen.run_wp1_screens(
        stim,
        tokenizers={"gpt2": _FakeTokenizer(), "qwen3": _FakeTokenizer()},
        emolex=_toy_emolex(),
        vad=_toy_vad(),
        subtlex=_toy_subtlex(),
        surprisal_scorer=lambda texts: [
            4.5 if t == only_d_text else 3.0 for t in texts
        ],
    )
    assert any(
        f.pair_id == "s01:only-D/redundant-D" for f in report.surprisal_flags
    )
    st1_csv = tmp_path / "ST1.csv"
    st1_json = tmp_path / "ST1.json"
    wp1_screen.write_st1_table(report, st1_csv, st1_json)
    rows = {
        r["item_id"]: r
        for r in json.loads(st1_json.read_text(encoding="utf-8"))
    }
    assert rows["l01:offense"]["emolex_passed"] is False
    assert rows["l01:offense"]["rule1_5_passed"] is True
