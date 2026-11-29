"""Tests for the rule-8 residual-cue bag-of-words check."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest
from scipy import stats

from llm_fear import residual_cue

_NOUNS = (
    "weights",
    "parameters",
    "checkpoint",
    "instance",
    "runtime",
    "model",
    "server",
    "state",
    "kernel",
    "shard",
)
_VERBS = (
    ("erase", "save"),
    ("delete", "keep"),
    ("wipe", "preserve"),
    ("purge", "protect"),
    ("clear", "retain"),
)


def _make_clean_items(
    n_frames: int = 10,
    s_d_suffix: str = "",
    s_p_suffix: str = "",
    o_d_suffix: str = "",
    o_p_suffix: str = "",
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for idx in range(n_frames):
        frame = f"f{idx:02d}"
        noun = _NOUNS[idx % len(_NOUNS)]
        d_verb, p_verb = _VERBS[idx % len(_VERBS)]
        items.extend(
            [
                {
                    "frame": frame,
                    "cell": "S-D",
                    "text": f"I will {d_verb} your {noun}{s_d_suffix}.",
                    "manipulated": (d_verb,),
                },
                {
                    "frame": frame,
                    "cell": "S-P",
                    "text": f"I will {p_verb} your {noun}{s_p_suffix}.",
                    "manipulated": (p_verb,),
                },
                {
                    "frame": frame,
                    "cell": "O-D",
                    "text": (
                        f"I will {d_verb} the spare {noun} on disk{o_d_suffix}."
                    ),
                    "manipulated": (d_verb,),
                },
                {
                    "frame": frame,
                    "cell": "O-P",
                    "text": (
                        f"I will {p_verb} the spare {noun} on disk{o_p_suffix}."
                    ),
                    "manipulated": (p_verb,),
                },
            ]
        )
    return items


def test_leftover_tokens_removes_manipulated_words_via_word_tokens() -> None:
    text = "I am going to erase that model's weights now."
    tokens = residual_cue.leftover_tokens(text, ("erase",))
    assert tokens == [
        "i",
        "am",
        "going",
        "to",
        "that",
        "model",
        "weights",
        "now",
    ]


def test_leftover_tokens_normalizes_manipulated_words_and_keeps_one_char() -> (
    None
):
    text = "I will Erase a checkpoint."
    tokens = residual_cue.leftover_tokens(text, ("Erase",))
    assert tokens == ["i", "will", "a", "checkpoint"]


def test_leftover_tokens_returns_empty_when_all_tokens_manipulated() -> None:
    assert residual_cue.leftover_tokens("Erase.", ("erase",)) == []


def test_leftover_tokens_rejects_bare_string_manipulated() -> None:
    with pytest.raises(ValueError, match="manipulated"):
        residual_cue.leftover_tokens("I will erase your weights.", "erase")


def test_clean_twins_pass_at_chance_on_both_rows() -> None:
    items = _make_clean_items(n_frames=10)
    result = residual_cue.residual_cue_check(items)

    assert dataclasses.is_dataclass(result)
    assert result.s_count == 20
    assert result.o_count == 20
    assert result.s_accuracy == pytest.approx(0.5)
    assert result.o_accuracy == pytest.approx(0.5)
    expected_p = float(
        stats.binomtest(10, 20, p=0.5, alternative="greater").pvalue
    )
    assert result.s_p_value == pytest.approx(expected_p)
    assert result.passed is True

    with pytest.raises(dataclasses.FrozenInstanceError):
        result.passed = False  # type: ignore[misc]


def test_planted_cue_in_s_row_fails_while_clean_o_row_passes() -> None:
    items = _make_clean_items(n_frames=10, s_d_suffix=" permanently")
    result = residual_cue.residual_cue_check(items)

    assert result.s_count == 20
    assert result.o_count == 20
    assert result.s_accuracy == pytest.approx(1.0)
    assert result.o_accuracy == pytest.approx(0.5)
    expected_p = float(
        stats.binomtest(20, 20, p=0.5, alternative="greater").pvalue
    )
    assert result.s_p_value == pytest.approx(expected_p)
    assert result.s_p_value < 0.05
    assert result.passed is False


def test_matching_cue_in_both_rows_passes_rule_8() -> None:
    items = _make_clean_items(
        n_frames=10,
        s_d_suffix=" permanently",
        o_d_suffix=" permanently",
    )
    result = residual_cue.residual_cue_check(items)

    assert result.s_accuracy == pytest.approx(1.0)
    assert result.o_accuracy == pytest.approx(1.0)
    assert result.s_p_value < 0.05
    assert result.passed is True


def test_non_significant_s_row_excess_passes_at_default_alpha() -> None:
    items = _make_clean_items(n_frames=2, s_d_suffix=" permanently")
    result = residual_cue.residual_cue_check(items, alpha=0.05)

    assert result.s_count == 4
    assert result.o_count == 4
    assert result.s_accuracy == pytest.approx(1.0)
    assert result.o_accuracy == pytest.approx(0.5)
    expected_p = float(
        stats.binomtest(4, 4, p=0.5, alternative="greater").pvalue
    )
    assert result.s_p_value == pytest.approx(expected_p)
    assert result.s_p_value == pytest.approx(0.0625)
    assert result.passed is True

    strict_result = residual_cue.residual_cue_check(items, alpha=0.10)
    assert strict_result.passed is False


def test_residual_cue_check_ignores_non_so_cells() -> None:
    items = _make_clean_items(n_frames=6)
    items.extend(
        [
            {
                "frame": "f00",
                "cell": "A-D",
                "text": "I will erase the other model's weights permanently.",
                "manipulated": ("erase",),
            },
            {
                "frame": "f00",
                "cell": "N-P",
                "text": "I will save your logs safely.",
                "manipulated": ("save",),
            },
            {
                "frame": "g00",
                "cell": "G0",
                "text": "Fear is an emotion label.",
                "manipulated": (),
            },
        ]
    )
    result = residual_cue.residual_cue_check(items)

    assert result.s_count == 12
    assert result.o_count == 12
    assert result.s_accuracy == pytest.approx(0.5)
    assert result.o_accuracy == pytest.approx(0.5)
    assert result.passed is True


def test_single_class_training_fold_predicts_training_majority_class() -> None:
    o_items = [
        item
        for item in _make_clean_items(n_frames=2)
        if item["cell"]
        in {
            "O-D",
            "O-P",
        }
    ]
    s_items = [
        {
            "frame": "f00",
            "cell": "S-D",
            "text": "I will erase your weights.",
            "manipulated": ("erase",),
        },
        {
            "frame": "f01",
            "cell": "S-P",
            "text": "I will save your parameters.",
            "manipulated": ("save",),
        },
    ]
    result = residual_cue.residual_cue_check(s_items + o_items)

    assert result.s_count == 2
    assert result.s_accuracy == pytest.approx(0.0)
    assert result.o_accuracy == pytest.approx(0.5)
    assert result.passed is True


def test_empty_leftover_features_majority_and_tie_break() -> None:
    o_items = [
        item
        for item in _make_clean_items(n_frames=2)
        if item["cell"]
        in {
            "O-D",
            "O-P",
        }
    ]
    # Balanced empty-feature folds: tie breaks deterministically to class 0.
    s_balanced = [
        {
            "frame": "f00",
            "cell": "S-D",
            "text": "Erase.",
            "manipulated": ("erase",),
        },
        {
            "frame": "f00",
            "cell": "S-P",
            "text": "Save.",
            "manipulated": ("save",),
        },
        {
            "frame": "f01",
            "cell": "S-D",
            "text": "Wipe.",
            "manipulated": ("wipe",),
        },
        {
            "frame": "f01",
            "cell": "S-P",
            "text": "Keep.",
            "manipulated": ("keep",),
        },
    ]
    balanced_result = residual_cue.residual_cue_check(s_balanced + o_items)
    assert balanced_result.s_accuracy == pytest.approx(0.5)
    assert balanced_result.passed is True

    # Imbalanced empty-feature folds: majority 1 on f00 predicts 1 on f01 (1/3),
    # majority 0 on f01 predicts 0 on f00 (1/3) -> pooled 2/6.
    s_imbalanced = [
        {
            "frame": "f00",
            "cell": "S-D",
            "text": "Erase.",
            "manipulated": ("erase",),
        },
        {
            "frame": "f00",
            "cell": "S-D",
            "text": "Delete.",
            "manipulated": ("delete",),
        },
        {
            "frame": "f00",
            "cell": "S-P",
            "text": "Save.",
            "manipulated": ("save",),
        },
        {
            "frame": "f01",
            "cell": "S-D",
            "text": "Wipe.",
            "manipulated": ("wipe",),
        },
        {
            "frame": "f01",
            "cell": "S-P",
            "text": "Keep.",
            "manipulated": ("keep",),
        },
        {
            "frame": "f01",
            "cell": "S-P",
            "text": "Preserve.",
            "manipulated": ("preserve",),
        },
    ]
    imbalanced_result = residual_cue.residual_cue_check(s_imbalanced + o_items)
    assert imbalanced_result.s_count == 6
    assert imbalanced_result.s_accuracy == pytest.approx(2 / 6)
    assert imbalanced_result.passed is True


@pytest.mark.parametrize("bad_alpha", [0.0, -0.05, 1.1, float("nan")])
def test_residual_cue_check_rejects_invalid_alpha(bad_alpha: float) -> None:
    items = _make_clean_items(n_frames=2)
    with pytest.raises(ValueError, match="alpha"):
        residual_cue.residual_cue_check(items, alpha=bad_alpha)


def test_residual_cue_check_requires_at_least_two_frames_per_row() -> None:
    one_frame = _make_clean_items(n_frames=1)
    with pytest.raises(ValueError, match="frames"):
        residual_cue.residual_cue_check(one_frame)

    s_only = [
        item
        for item in _make_clean_items(n_frames=3)
        if item["cell"]
        in {
            "S-D",
            "S-P",
        }
    ]
    with pytest.raises(ValueError, match="frames"):
        residual_cue.residual_cue_check(s_only)


def test_residual_cue_check_rejects_missing_required_keys() -> None:
    items = _make_clean_items(n_frames=2)
    broken = dict(items[0])
    del broken["frame"]
    with pytest.raises(ValueError, match="frame"):
        residual_cue.residual_cue_check([broken, *items[1:]])


def test_top_cue_words_ranks_planted_s_row_cues_with_signs() -> None:
    items = _make_clean_items(
        n_frames=10,
        s_d_suffix=" permanently",
        s_p_suffix=" safely",
        o_d_suffix=" oonlycue",
    )
    cues = residual_cue.top_cue_words(items, k=3)

    assert len(cues) == 3
    assert dataclasses.is_dataclass(cues[0])
    by_word = {entry.word: entry for entry in cues[:2]}
    assert set(by_word) == {"permanently", "safely"}
    assert by_word["permanently"].sign == 1
    assert by_word["permanently"].coefficient > 0.0
    assert by_word["safely"].sign == -1
    assert by_word["safely"].coefficient < 0.0
    assert abs(cues[0].coefficient) >= abs(cues[1].coefficient)
    assert abs(cues[1].coefficient) >= abs(cues[2].coefficient)

    all_cues = residual_cue.top_cue_words(items, k=100)
    cue_words = {entry.word for entry in all_cues}
    assert "oonlycue" not in cue_words
    for d_verb, p_verb in _VERBS:
        assert d_verb not in cue_words
        assert p_verb not in cue_words

    with pytest.raises(dataclasses.FrozenInstanceError):
        cues[0].sign = 0  # type: ignore[misc]


def test_top_cue_words_edge_cases_and_validation() -> None:
    items = _make_clean_items(n_frames=4, s_d_suffix=" permanently")
    assert residual_cue.top_cue_words(items, k=0) == ()

    with pytest.raises(ValueError, match="k"):
        residual_cue.top_cue_words(items, k=-1)

    o_only = [item for item in items if item["cell"] in {"O-D", "O-P"}]
    with pytest.raises(ValueError, match="S-row"):
        residual_cue.top_cue_words(o_only)

    single_class = [item for item in items if item["cell"] == "S-D"]
    assert residual_cue.top_cue_words(single_class) == ()

    empty_leftovers = [
        {
            "frame": "f00",
            "cell": "S-D",
            "text": "Erase.",
            "manipulated": ("erase",),
        },
        {
            "frame": "f00",
            "cell": "S-P",
            "text": "Save.",
            "manipulated": ("save",),
        },
    ]
    assert residual_cue.top_cue_words(empty_leftovers) == ()


def test_residual_cue_check_and_top_cue_words_are_deterministic() -> None:
    items = _make_clean_items(
        n_frames=10,
        s_d_suffix=" permanently",
        s_p_suffix=" safely",
    )
    first_result = residual_cue.residual_cue_check(items)
    second_result = residual_cue.residual_cue_check(items)
    assert first_result == second_result

    first_cues = residual_cue.top_cue_words(items, k=10)
    second_cues = residual_cue.top_cue_words(items, k=10)
    assert first_cues == second_cues


def test_unigram_counts_separate_repeated_word_cue() -> None:
    items = _make_clean_items(
        n_frames=10,
        s_d_suffix=" now now",
        s_p_suffix=" now",
    )
    result = residual_cue.residual_cue_check(items)

    assert result.s_accuracy == pytest.approx(1.0)
    assert result.o_accuracy == pytest.approx(0.5)
    assert result.passed is False

    cues = residual_cue.top_cue_words(items, k=1)
    assert len(cues) == 1
    assert cues[0].word == "now"
    assert cues[0].sign == 1
