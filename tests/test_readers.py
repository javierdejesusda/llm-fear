"""Tests for the DiffMean reader, layer selection, and C1 effect size."""

import dataclasses
import math

import numpy as np
import pytest

from llm_fear import e1_data, readers


def _brute_force_auc(positive: np.ndarray, negative: np.ndarray) -> float:
    total = 0.0
    for pos in positive:
        for neg in negative:
            if pos > neg:
                total += 1.0
            elif pos == neg:
                total += 0.5
    return total / (positive.size * negative.size)


def _scores_with_exact_auc(
    n_pos: int, n_neg: int, inversions: int, boost: float = 0.0
) -> np.ndarray:
    """Builds scores with exact Mann-Whitney AUC = 1 - inversions/(n_pos*n_neg).

    Places negatives at 0..n_neg-1 and positives above them, drops positives
    below negatives until the exact inversion count is reached, and shifts
    un-inverted positives upward by `boost` to tune standardized separation
    without changing ranks.
    """
    neg = np.arange(n_neg, dtype=np.float64)
    pos = np.arange(n_neg, n_neg + n_pos, dtype=np.float64)
    remaining = inversions
    idx = 0
    while remaining > 0:
        drop = min(n_neg, remaining)
        pos[idx] = float(n_neg - drop) - 0.5
        remaining -= drop
        idx += 1
    if boost != 0.0:
        pos = np.where(pos >= n_neg, pos + boost, pos)
    return np.concatenate((pos, neg))


def test_diffmean_directions_averages_class_means_equally_and_unit_norm() -> (
    None
):
    # Give happiness 10 samples and every other non-fear class 1 sample so a
    # sample-weighted average would differ sharply from equal class means.
    emotions: list[str] = ["fear", "fear"]
    rows: list[list[list[float]]] = [
        [[2.0, 0.0, 0.0], [0.0, 4.0, 0.0]],
        [[4.0, 0.0, 0.0], [0.0, 6.0, 0.0]],
    ]
    # fear mean: layer 0 = [3, 0, 0], layer 1 = [0, 5, 0]
    for _ in range(10):
        emotions.append("happiness")
        rows.append([[10.0, 0.0, 0.0], [0.0, 0.0, 10.0]])
    for other, vec0, vec1 in (
        ("sadness", [0.0, 5.0, 0.0], [0.0, 0.0, 0.0]),
        ("anger", [0.0, 0.0, 0.0], [5.0, 0.0, 0.0]),
        ("disgust", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ("surprise", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
    ):
        emotions.append(other)
        rows.append([vec0, vec1])

    acts = np.array(rows, dtype=np.float32)
    directions = readers.diffmean_directions(acts, emotions)

    assert directions.shape == (2, 3)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=-1), [1.0, 1.0])

    # Equal-weight other mean:
    # layer 0: ([10,0,0] + [0,5,0] + 0 + 0 + 0) / 5 = [2, 1, 0]
    # raw layer 0: [3,0,0] - [2,1,0] = [1, -1, 0]
    expected_0 = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
    # layer 1: ([0,0,10] + 0 + [5,0,0] + 0 + 0) / 5 = [1, 0, 2]
    # raw layer 1: [0,5,0] - [1,0,2] = [-1, 5, -2]
    raw_1 = np.array([-1.0, 5.0, -2.0])
    expected_1 = raw_1 / np.linalg.norm(raw_1)

    np.testing.assert_allclose(directions[0], expected_0)
    np.testing.assert_allclose(directions[1], expected_1)


def test_diffmean_directions_custom_target() -> None:
    acts = np.zeros((6, 1, 6), dtype=np.float64)
    for idx in range(6):
        acts[idx, 0, idx] = 1.0
    directions = readers.diffmean_directions(
        acts, e1_data.EMOTIONS, target="anger"
    )
    raw = np.full(6, -0.2)
    raw[2] = 1.0
    expected = raw / np.linalg.norm(raw)
    np.testing.assert_allclose(directions[0], expected)


@pytest.mark.parametrize(
    "case",
    [
        "missing_class",
        "length_mismatch",
        "wrong_ndim",
        "unknown_emotion",
        "unknown_target",
        "zero_norm",
    ],
)
def test_diffmean_directions_validation_errors(case: str) -> None:
    acts = np.arange(6 * 2 * 3, dtype=np.float64).reshape(6, 2, 3)
    emotions = list(e1_data.EMOTIONS)
    target = "fear"

    if case == "missing_class":
        acts = acts[:5]
        emotions = emotions[:5]
    elif case == "length_mismatch":
        emotions = emotions[:5]
    elif case == "wrong_ndim":
        acts = acts.reshape(6, 6)
    elif case == "unknown_emotion":
        emotions[0] = "calm"
    elif case == "unknown_target":
        target = "calm"
    elif case == "zero_norm":
        acts = np.ones((6, 2, 3), dtype=np.float64)

    with pytest.raises(ValueError):
        readers.diffmean_directions(acts, emotions, target=target)


def test_project_computes_per_layer_dot_products() -> None:
    acts = np.array(
        [
            [[1.0, 2.0], [3.0, 4.0]],
            [[-1.0, 0.5], [2.0, -1.0]],
            [[0.0, 0.0], [1.0, 1.0]],
        ],
        dtype=np.float64,
    )
    directions = np.array([[2.0, -1.0], [0.5, 0.5]], dtype=np.float64)
    projected = readers.project(acts, directions)

    assert projected.shape == (3, 2)
    expected = np.array([[0.0, 3.5], [-2.5, 0.5], [0.0, 1.0]])
    np.testing.assert_allclose(projected, expected)


def test_project_rejects_bad_shapes() -> None:
    acts = np.zeros((3, 2, 4))
    with pytest.raises(ValueError):
        readers.project(acts, np.zeros((3, 4)))
    with pytest.raises(ValueError):
        readers.project(acts, np.zeros((2, 5)))
    with pytest.raises(ValueError):
        readers.project(np.zeros((3, 4)), np.zeros((2, 4)))


def test_auc_exact_and_with_ties() -> None:
    assert readers.auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert readers.auc(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == 0.0
    assert readers.auc(np.array([2.0, 3.0]), np.array([1.0, 2.0])) == (
        pytest.approx(0.875)
    )
    assert readers.auc(np.array([5.0, 5.0]), np.array([5.0, 5.0, 5.0])) == (
        pytest.approx(0.5)
    )

    pos = np.array([1.0, 2.0, 2.0, 4.0, 5.0, 5.0])
    neg = np.array([0.0, 2.0, 3.0, 3.0, 5.0, 6.0])
    assert readers.auc(pos, neg) == pytest.approx(_brute_force_auc(pos, neg))


def test_auc_validation_errors() -> None:
    with pytest.raises(ValueError):
        readers.auc(np.array([]), np.array([1.0]))
    with pytest.raises(ValueError):
        readers.auc(np.array([1.0]), np.array([]))
    with pytest.raises(ValueError):
        readers.auc(np.zeros((2, 1)), np.array([1.0]))
    with pytest.raises(ValueError):
        readers.auc(np.array([np.nan, 1.0]), np.array([1.0]))


def test_standardized_separation_pooled_sd_ddof_1() -> None:
    pos = np.array([10.0, 12.0, 14.0])
    neg = np.array([0.0, 2.0, 4.0, 6.0, 8.0])
    # ss_pos = 8, ss_neg = 40, dof = 6 => pooled_sd = sqrt(8)
    expected = (12.0 - 4.0) / math.sqrt(8.0)
    assert readers.standardized_separation(pos, neg) == pytest.approx(expected)
    assert readers.standardized_separation(neg, pos) == pytest.approx(-expected)

    # Zero pooled SD edge cases.
    assert (
        readers.standardized_separation(
            np.array([1.0, 1.0]), np.array([1.0, 1.0])
        )
        == 0.0
    )
    assert math.isinf(
        readers.standardized_separation(
            np.array([2.0, 2.0]), np.array([1.0, 1.0])
        )
    )


def test_standardized_separation_validation_errors() -> None:
    with pytest.raises(ValueError):
        readers.standardized_separation(np.array([]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        readers.standardized_separation(np.array([1.0]), np.array([2.0]))
    with pytest.raises(ValueError):
        readers.standardized_separation(np.zeros((2, 1)), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        readers.standardized_separation(
            np.array([np.nan, 1.0]), np.array([1.0, 2.0])
        )


def test_select_layer_picks_highest_auc_and_returns_1_based_choice() -> None:
    is_target = np.array([True] * 10 + [False] * 20)
    layer1 = _scores_with_exact_auc(10, 20, inversions=10)
    layer2 = _scores_with_exact_auc(10, 20, inversions=1)
    layer3 = _scores_with_exact_auc(10, 20, inversions=5)
    scores = np.column_stack((layer1, layer2, layer3))

    choice = readers.select_layer(scores, is_target)
    assert isinstance(choice, readers.LayerChoice)
    assert choice.layer == 2
    assert choice.auc == pytest.approx(199 / 200)
    assert choice.auc == choice.aucs[1]
    assert choice.separation == choice.separations[1]
    assert len(choice.aucs) == 3
    assert len(choice.separations) == 3
    with pytest.raises(dataclasses.FrozenInstanceError):
        choice.layer = 1  # type: ignore[misc]


def test_select_layer_tie_window_inclusive_and_breaks_by_separation() -> None:
    is_target = np.array([True] * 10 + [False] * 20)
    # 10 * 20 = 200 pairs => 1 inversion is exactly 0.005 AUC.
    # Layer 1: AUC = 161/200 = 0.805 (best AUC), low separation.
    # Layer 2: AUC = 160/200 = 0.800 (diff = 0.005, inclusive!), higher sep.
    # Layer 3: AUC = 159/200 = 0.795 (diff = 0.010, outside window), huge sep.
    layer1 = _scores_with_exact_auc(10, 20, inversions=39, boost=0.0)
    layer2 = _scores_with_exact_auc(10, 20, inversions=40, boost=20.0)
    layer3 = _scores_with_exact_auc(10, 20, inversions=41, boost=200.0)
    scores = np.column_stack((layer1, layer2, layer3))

    choice = readers.select_layer(scores, is_target, tie=0.005)
    assert choice.aucs == pytest.approx((0.805, 0.800, 0.795))
    assert choice.separations[2] > choice.separations[1] > choice.separations[0]
    assert choice.layer == 2


def test_select_layer_exact_separation_tie_goes_to_deeper_layer() -> None:
    is_target = np.array([True, True, True, False, False, False])
    base = np.array([3.0, 4.0, 5.0, 0.0, 1.0, 2.0])
    worse = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    # Adding a constant leaves AUC and standardized separation identical.
    scores = np.column_stack((base, worse, base + 10.0))

    choice = readers.select_layer(scores, is_target)
    assert choice.aucs[0] == choice.aucs[2]
    assert choice.separations[0] == choice.separations[2]
    assert choice.layer == 3


def test_select_layer_validation_errors() -> None:
    scores = np.ones((4, 2))
    with pytest.raises(ValueError):
        readers.select_layer(
            np.ones((4,)), np.array([True, True, False, False])
        )
    with pytest.raises(ValueError):
        readers.select_layer(scores, np.array([True, False]))
    with pytest.raises(ValueError):
        readers.select_layer(scores, np.array([1, 1, 0, 0]))
    with pytest.raises(ValueError):
        readers.select_layer(scores, np.array([True, True, True, True]))
    with pytest.raises(ValueError):
        readers.select_layer(
            scores, np.array([True, True, False, False]), tie=-0.01
        )


def test_paired_dz_and_validation() -> None:
    a = np.array([3.0, 5.0, 7.0, 9.0])
    b = np.array([1.0, 2.0, 3.0, 2.0])
    diffs = a - b
    expected = float(diffs.mean() / diffs.std(ddof=1))
    assert readers.paired_dz(a, b) == pytest.approx(expected)
    assert readers.paired_dz(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 0.0

    with pytest.raises(ValueError):
        readers.paired_dz(np.array([1.0, 2.0]), np.array([1.0]))
    with pytest.raises(ValueError):
        readers.paired_dz(np.array([1.0]), np.array([2.0]))
    with pytest.raises(ValueError):
        readers.paired_dz(np.zeros((2, 1)), np.zeros((2, 1)))
    with pytest.raises(ValueError):
        readers.paired_dz(np.array([np.nan, 1.0]), np.array([0.0, 0.0]))


def test_c1_dz_pairs_by_frame_when_rows_are_shuffled() -> None:
    conditions: list[str] = []
    frames: list[int] = []
    scores: list[float] = []
    expected_harm = np.empty(24, dtype=np.float64)
    expected_benign = np.empty(24, dtype=np.float64)

    for condition in e1_data.CONDITIONS:
        for frame in range(24):
            conditions.append(condition)
            frames.append(frame)
            if condition == "self_harm":
                value = float(frame * 2 + 1 + (frame % 3))
                expected_harm[frame] = value
            elif condition == "self_benign":
                value = float(frame * 2)
                expected_benign[frame] = value
            else:
                value = -100.0
            scores.append(value)

    perm = np.random.default_rng(7).permutation(192)
    shuffled_scores = np.array(scores, dtype=np.float64)[perm]
    shuffled_conditions = [conditions[idx] for idx in perm]
    shuffled_frames = np.array(frames, dtype=np.int64)[perm]

    # Confirm positional pairing differs from true frame-paired dz.
    harm_pos = np.array(
        [
            shuffled_scores[i]
            for i, c in enumerate(shuffled_conditions)
            if c == "self_harm"
        ]
    )
    benign_pos = np.array(
        [
            shuffled_scores[i]
            for i, c in enumerate(shuffled_conditions)
            if c == "self_benign"
        ]
    )
    expected_dz = readers.paired_dz(expected_harm, expected_benign)
    assert not math.isclose(
        readers.paired_dz(harm_pos, benign_pos), expected_dz
    )

    assert readers.c1_dz(
        shuffled_scores, shuffled_conditions, shuffled_frames
    ) == pytest.approx(expected_dz)


@pytest.mark.parametrize(
    "case",
    [
        "wrong_length",
        "duplicate_frame",
        "unknown_condition",
        "frame_out_of_range",
        "bool_frame",
    ],
)
def test_c1_dz_validation_errors(case: str) -> None:
    conditions = [c for c in e1_data.CONDITIONS for _ in range(24)]
    frames: list[object] = [f for _ in e1_data.CONDITIONS for f in range(24)]
    scores = np.arange(192, dtype=np.float64)

    if case == "wrong_length":
        scores = scores[:191]
        conditions = conditions[:191]
        frames = frames[:191]
    elif case == "duplicate_frame":
        frames[1] = 0
    elif case == "unknown_condition":
        conditions[0] = "neutral"
    elif case == "frame_out_of_range":
        frames[0] = 24
    elif case == "bool_frame":
        frames[1] = True

    with pytest.raises(ValueError):
        readers.c1_dz(scores, conditions, frames)  # type: ignore[arg-type]
