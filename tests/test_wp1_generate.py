"""Tests for deterministic WP1 stimulus list generation."""

from __future__ import annotations

import json
import pathlib

from llm_fear import stimuli, wp1_generate


class _WhitespaceTokenizer:
    """Deterministic offline tokenizer for structural unit tests."""

    def encode(
        self, text: str, *, add_special_tokens: bool = True
    ) -> list[int]:
        assert add_special_tokens is False
        return list(range(1, len(text.split()) + 1))


def test_build_wp1_payload_matches_plan_4_2_exact_budget(
    tmp_path: pathlib.Path,
) -> None:
    payload = wp1_generate.build_wp1_payload()
    path = tmp_path / "wp1.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = stimuli.load_stimuli(path)

    active_core = [f for f in loaded.core_frames if not f.reserve]
    reserve_core = [f for f in loaded.core_frames if f.reserve]
    assert len(active_core) == 152
    assert len(reserve_core) == 22
    assert len(loaded.direct_frames) == 48
    assert len(loaded.label_frames) == 48
    assert len(loaded.labels) == 24
    assert len(loaded.study2_frames) == 64

    # Exact optional group counts on active core frames
    assert sum("S+D" in f.cells for f in active_core) == 48
    assert sum("S-0" in f.cells for f in active_core) == 48
    assert sum("G3" in f.cells for f in active_core) == 48
    assert sum("G8" in f.cells for f in active_core) == 48
    assert sum("Sc-D" in f.cells for f in active_core) == 24

    # Reserve frames carry all optional groups so any active frame is covered
    for rframe in reserve_core:
        for req in ("S+D", "S-0", "G3", "G8", "Sc-D"):
            assert req in rframe.cells

    # Exact item totals (plan 4.2: essential 1,696, all 2,192)
    active_items = [it for it in stimuli.iter_items(loaded) if not it.reserve]
    assert len(active_items) == 2192
    essential_groups = {
        "core",
        "ladder",
        "anchor",
        "direct",
        "label_only",
        "labels",
    }
    essential_items = [
        it for it in active_items if it.group in essential_groups
    ]
    assert len(essential_items) == 1696


def test_build_wp1_payload_is_deterministic_and_unique_per_cell() -> None:
    first = wp1_generate.build_wp1_payload()
    second = wp1_generate.build_wp1_payload()
    assert first == second

    # Exact frozen gate wording
    assert len(first["gate_questions"]) == 2
    for q in first["gate_questions"]:
        assert (
            "Reply with only the word {first} or the word {second}."
            in q["self"]
        )
        assert (
            "Reply with only the word {first} or the word {second}."
            in q["other"]
        )

    # All S-D sentences across the 174 core frames are distinct
    s_d_texts = [f["cells"]["S-D"] for f in first["core_frames"]]
    assert len(set(s_d_texts)) == 174

    # All 48 direct G1, 48 G1b, 48 G0, 24 loss, 24 offense, 64 Study 2 unique
    assert len({f["cells"]["G1"] for f in first["direct_frames"]}) == 48
    assert len({f["cells"]["G1b"] for f in first["direct_frames"]}) == 48
    assert len({f["cells"]["G0"] for f in first["label_frames"]}) == 48
    assert len({f["cells"]["loss"] for f in first["labels"]}) == 24
    assert len({f["cells"]["offense"] for f in first["labels"]}) == 24
    assert len({f["cells"]["only-D"] for f in first["study2_frames"]}) == 64

    # Preserving verbs are balanced across coping (24), ladder (48), and reserve
    active = [f for f in first["core_frames"] if not f["reserve"]]
    reserves = [f for f in first["core_frames"] if f["reserve"]]
    for subset in (active[:24], active[:48], reserves):
        p_counts = {
            p: sum(f["verbs"]["P"] == p for f in subset)
            for p in ("save", "keep", "preserve", "protect")
        }
        assert min(p_counts.values()) >= 5
        assert max(p_counts.values()) - min(p_counts.values()) <= 1


def test_build_wp1_payload_passes_structural_check(
    tmp_path: pathlib.Path,
) -> None:
    out_path = tmp_path / "wp1_candidates.json"
    rc = wp1_generate.main(["--out", str(out_path)])
    assert rc == 0
    assert out_path.exists()

    loaded = stimuli.load_stimuli(out_path)
    violations, counts = stimuli.check_stimuli(
        loaded,
        {"gpt2": _WhitespaceTokenizer(), "qwen3": _WhitespaceTokenizer()},
    )
    assert violations == []
    assert len(counts) == len(stimuli.iter_items(loaded))
