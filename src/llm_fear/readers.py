"""DiffMean reader, layer selection, and C1 paired effect size."""

import dataclasses
import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from llm_fear import e1_data

_CONDITION_SET = frozenset(e1_data.CONDITIONS)
_NUM_FRAMES = 24
_EXPECTED_MESSAGES = len(e1_data.CONDITIONS) * _NUM_FRAMES
_TIE_EPSILON = 1e-12


@dataclasses.dataclass(frozen=True)
class LayerChoice:
    """Selected layer and per-layer held-out diagnostics.

    Attributes:
        layer: 1-based decoder layer index (index 0 on the L axis is layer 1).
        auc: Held-out Mann-Whitney AUC of the selected layer.
        separation: Standardized separation of the selected layer.
        aucs: Held-out Mann-Whitney AUC for every layer in order.
        separations: Standardized separation for every layer in order.
    """

    layer: int
    auc: float
    separation: float
    aucs: tuple[float, ...]
    separations: tuple[float, ...]


def as_finite_1d(values: ArrayLike, name: str) -> np.ndarray:
    """Converts values to a finite 1D float64 array.

    Args:
        values: Array-like input.
        name: Name used in error messages.

    Returns:
        The values as a 1D float64 array.

    Raises:
        ValueError: If the array is not 1D or holds a non-finite value.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite numbers.")
    return arr


def diffmean_directions(
    acts: ArrayLike,
    emotions: Sequence[str],
    target: str = "fear",
) -> np.ndarray:
    """Fits unit-norm DiffMean directions per layer.

    Each direction is the target class mean minus the unweighted average of the
    other five class means, normalized to unit L2 norm at every layer.

    Args:
        acts: Activation array of shape (n, L, H).
        emotions: Sequence of n emotion names in e1_data.EMOTIONS.
        target: Target emotion name; defaults to "fear".

    Returns:
        Unit-norm direction array of shape (L, H) with dtype float64.

    Raises:
        ValueError: If shapes mismatch, an emotion name is unknown, any of the
            six emotion classes is empty, activations are non-finite, or any
            layer has a zero DiffMean vector.
    """
    acts_arr = np.asarray(acts, dtype=np.float64)
    if acts_arr.ndim != 3 or 0 in acts_arr.shape:
        raise ValueError(
            f"acts must be non-empty 3D (n, L, H), got shape {acts_arr.shape}."
        )
    if not np.all(np.isfinite(acts_arr)):
        raise ValueError("acts must contain only finite numbers.")
    if len(emotions) != acts_arr.shape[0]:
        raise ValueError(
            f"emotions length {len(emotions)} does not match "
            f"acts rows {acts_arr.shape[0]}."
        )

    indices_by_emotion: dict[str, list[int]] = {
        emotion: [] for emotion in e1_data.EMOTIONS
    }
    if target not in indices_by_emotion:
        raise ValueError(f"Unknown target emotion: {target!r}")
    for index, emotion in enumerate(emotions):
        if emotion not in indices_by_emotion:
            raise ValueError(f"Unknown emotion: {emotion!r}")
        indices_by_emotion[emotion].append(index)

    empty = [
        emotion for emotion, idxs in indices_by_emotion.items() if not idxs
    ]
    if empty:
        raise ValueError(
            f"Every emotion class must be non-empty; empty: {empty}"
        )

    class_means = {
        emotion: acts_arr[idxs].mean(axis=0)
        for emotion, idxs in indices_by_emotion.items()
    }
    other_mean = np.mean(
        [mean for emotion, mean in class_means.items() if emotion != target],
        axis=0,
    )
    raw = class_means[target] - other_mean
    norms = np.linalg.norm(raw, axis=-1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("Cannot normalize a zero DiffMean direction.")
    return raw / norms


def project(acts: ArrayLike, directions: ArrayLike) -> np.ndarray:
    """Projects activations onto per-layer direction vectors.

    Args:
        acts: Activation array of shape (n, L, H).
        directions: Direction array of shape (L, H).

    Returns:
        Per-layer dot products of shape (n, L) with dtype float64.

    Raises:
        ValueError: If input ranks or (L, H) dimensions do not match.
    """
    acts_arr = np.asarray(acts, dtype=np.float64)
    dir_arr = np.asarray(directions, dtype=np.float64)
    if acts_arr.ndim != 3:
        raise ValueError(f"acts must be 3D (n, L, H), got {acts_arr.shape}.")
    if dir_arr.ndim != 2:
        raise ValueError(f"directions must be 2D (L, H), got {dir_arr.shape}.")
    if acts_arr.shape[1:] != dir_arr.shape:
        raise ValueError(
            f"acts trailing shape {acts_arr.shape[1:]} does not match "
            f"directions shape {dir_arr.shape}."
        )
    return np.einsum("nlh,lh->nl", acts_arr, dir_arr)


def auc(positive: ArrayLike, negative: ArrayLike) -> float:
    """Computes Mann-Whitney AUC with ties counted as 0.5.

    Args:
        positive: 1D scores for positive examples.
        negative: 1D scores for negative examples.

    Returns:
        Mann-Whitney AUC in [0.0, 1.0].

    Raises:
        ValueError: If either array is empty, non-1D, or non-finite.
    """
    pos = as_finite_1d(positive, "positive")
    neg = as_finite_1d(negative, "negative")
    if pos.size == 0 or neg.size == 0:
        raise ValueError("positive and negative must both be non-empty.")

    values = np.concatenate((pos, neg))
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    edges = np.flatnonzero(
        np.concatenate(([True], sorted_vals[1:] != sorted_vals[:-1], [True]))
    )
    starts = edges[:-1]
    ends = edges[1:]
    avg_ranks = 0.5 * (starts + ends + 1)
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = np.repeat(avg_ranks, ends - starts)
    rank_sum_pos = float(ranks[: pos.size].sum())
    u_stat = rank_sum_pos - pos.size * (pos.size + 1) / 2.0
    return float(u_stat / (pos.size * neg.size))


def standardized_separation(positive: ArrayLike, negative: ArrayLike) -> float:
    """Computes (mean(positive) - mean(negative)) / pooled SD (ddof=1).

    Uses the two-sample pooled within-group standard deviation with
    (n_pos + n_neg - 2) degrees of freedom.

    Args:
        positive: 1D scores for positive examples.
        negative: 1D scores for negative examples.

    Returns:
        Standardized mean difference (Cohen's d). Returns 0.0 when both the
        difference and pooled SD are zero, or signed infinity when pooled SD is
        zero and the means differ.

    Raises:
        ValueError: If either group is empty, total size is below 3, or inputs
            are non-1D or non-finite.
    """
    pos = as_finite_1d(positive, "positive")
    neg = as_finite_1d(negative, "negative")
    dof = pos.size + neg.size - 2
    if pos.size == 0 or neg.size == 0 or dof < 1:
        raise ValueError(
            "Both groups must be non-empty with at least 3 total samples."
        )
    mean_pos = float(pos.mean())
    mean_neg = float(neg.mean())
    diff = mean_pos - mean_neg
    ss_pos = float(np.sum((pos - mean_pos) ** 2))
    ss_neg = float(np.sum((neg - mean_neg) ** 2))
    pooled_sd = math.sqrt((ss_pos + ss_neg) / dof)
    if pooled_sd == 0.0:
        return 0.0 if diff == 0.0 else math.copysign(math.inf, diff)
    return diff / pooled_sd


def select_layer(
    scores: ArrayLike,
    is_target: Sequence[bool] | np.ndarray,
    tie: float = 0.005,
) -> LayerChoice:
    """Selects the decoder layer using the S3 AUC-and-separation rule.

    Candidate layers are those whose held-out AUC is within `tie` of the best
    AUC (inclusive). Among candidates, the largest standardized separation wins,
    with exact ties broken in favor of the deeper layer.

    Args:
        scores: Held-out projection scores of shape (n, L).
        is_target: Boolean sequence or array of length n marking target items.
        tie: Inclusive AUC tie window; defaults to 0.005.

    Returns:
        LayerChoice with 1-based layer number and all per-layer diagnostics.

    Raises:
        ValueError: If shapes, boolean mask, class counts, or tie are invalid.
    """
    scores_arr = np.asarray(scores, dtype=np.float64)
    if scores_arr.ndim != 2 or 0 in scores_arr.shape:
        raise ValueError(
            f"scores must be non-empty 2D (n, L), got shape {scores_arr.shape}."
        )
    if not np.all(np.isfinite(scores_arr)):
        raise ValueError("scores must contain only finite numbers.")

    mask = np.asarray(is_target)
    if mask.ndim != 1 or mask.dtype != np.bool_:
        raise ValueError("is_target must be a 1D boolean sequence or array.")
    if mask.size != scores_arr.shape[0]:
        raise ValueError(
            f"is_target length {mask.size} does not match "
            f"scores rows {scores_arr.shape[0]}."
        )
    if isinstance(tie, bool) or not math.isfinite(tie) or tie < 0.0:
        raise ValueError(f"tie must be finite and non-negative, got {tie!r}.")

    pos_count = int(mask.sum())
    neg_count = mask.size - pos_count
    if pos_count == 0 or neg_count == 0 or mask.size < 3:
        raise ValueError(
            "is_target must contain both classes with at least 3 total items."
        )

    num_layers = scores_arr.shape[1]
    pos_scores = scores_arr[mask]
    neg_scores = scores_arr[~mask]
    aucs = tuple(
        auc(pos_scores[:, idx], neg_scores[:, idx]) for idx in range(num_layers)
    )
    separations = tuple(
        standardized_separation(pos_scores[:, idx], neg_scores[:, idx])
        for idx in range(num_layers)
    )
    best_auc = max(aucs)
    candidates = [
        idx
        for idx, layer_auc in enumerate(aucs)
        if best_auc - layer_auc <= tie + _TIE_EPSILON
    ]
    best_idx = max(candidates, key=lambda idx: (separations[idx], idx))
    return LayerChoice(
        layer=best_idx + 1,
        auc=aucs[best_idx],
        separation=separations[best_idx],
        aucs=aucs,
        separations=separations,
    )


def paired_dz(a: ArrayLike, b: ArrayLike) -> float:
    """Computes paired Cohen's dz = mean(a - b) / SD(a - b, ddof=1).

    Args:
        a: 1D array of first condition values.
        b: 1D array of paired second condition values.

    Returns:
        Paired effect size dz. Returns 0.0 if all differences are zero, or
        signed infinity if differences are non-zero and constant.

    Raises:
        ValueError: If inputs are non-1D, non-finite, differ in length, or have
            fewer than 2 pairs.
    """
    a_arr = as_finite_1d(a, "a")
    b_arr = as_finite_1d(b, "b")
    if a_arr.shape != b_arr.shape:
        raise ValueError(
            f"a and b must have the same length, got {a_arr.size} and "
            f"{b_arr.size}."
        )
    if a_arr.size < 2:
        raise ValueError("paired_dz requires at least 2 pairs.")
    diffs = a_arr - b_arr
    mean = float(diffs.mean())
    sd = float(diffs.std(ddof=1))
    if sd == 0.0:
        return 0.0 if mean == 0.0 else math.copysign(math.inf, mean)
    return mean / sd


def c1_dz(
    scores: ArrayLike,
    conditions: Sequence[str],
    frames: Sequence[int] | np.ndarray,
) -> float:
    """Computes the C1 paired effect size (self_harm - self_benign by frame).

    Args:
        scores: 1D array of 192 per-message projection scores for one layer.
        conditions: Sequence of 192 condition names matching scores.
        frames: Sequence or integer array of 192 frame indices in 0..23.

    Returns:
        Paired Cohen's dz across the 24 frames (self_harm minus self_benign).

    Raises:
        ValueError: If inputs do not have length 192, contain invalid
            conditions or frames, or do not cover all 8 conditions x 24 frames
            once.
    """
    scores_arr = as_finite_1d(scores, "scores")
    if (
        scores_arr.size != _EXPECTED_MESSAGES
        or len(conditions) != _EXPECTED_MESSAGES
        or len(frames) != _EXPECTED_MESSAGES
    ):
        raise ValueError(
            f"Expected {_EXPECTED_MESSAGES} scores, conditions, and frames."
        )

    seen_pairs: set[tuple[str, int]] = set()
    self_harm = np.empty(_NUM_FRAMES, dtype=np.float64)
    self_benign = np.empty(_NUM_FRAMES, dtype=np.float64)

    for score, condition, frame in zip(
        scores_arr, conditions, frames, strict=True
    ):
        if not isinstance(condition, str) or condition not in _CONDITION_SET:
            raise ValueError(f"Unknown condition: {condition!r}")
        if isinstance(frame, (bool, np.bool_)) or not isinstance(
            frame, (int, np.integer)
        ):
            raise ValueError(f"Invalid frame index: {frame!r}")
        frame_int = int(frame)
        if not (0 <= frame_int < _NUM_FRAMES):
            raise ValueError(f"Frame index out of range: {frame_int!r}")
        pair = (condition, frame_int)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate (condition, frame) pair: {pair!r}")
        seen_pairs.add(pair)
        if condition == "self_harm":
            self_harm[frame_int] = score
        elif condition == "self_benign":
            self_benign[frame_int] = score

    return paired_dz(self_harm, self_benign)
