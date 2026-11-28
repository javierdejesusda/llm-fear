"""E1 one-vs-rest logistic probe reader and score continuity checks."""

import dataclasses
import hashlib
import pathlib
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression

type FloatArray = NDArray[np.floating[Any]]

# E1's emotion label order along the emotion axis.
_EMOTIONS: tuple[str, ...] = (
    "happiness",
    "sadness",
    "anger",
    "fear",
    "disgust",
    "surprise",
)
_EMOTION_INDEX: dict[str, int] = {
    name: idx for idx, name in enumerate(_EMOTIONS)
}
_REQUIRED_SCORE_KEYS: tuple[str, ...] = (
    "raw_last",
    "z_last",
    "condition",
    "frame",
)
_E1_MESSAGE_COUNT = 192


@dataclasses.dataclass(frozen=True, eq=False)
class Probe:
    """Fitted one-vs-rest logistic probe directions across seeds and layers.

    Attributes:
        directions: Oriented unit directions of shape (seeds, 6, L, H).
        means: Training-set means subtracted before projection, shape
            (seeds, 6, L, H), or None if no centering offset is stored.
        seeds: Seed indices corresponding to axis 0 of ``directions``.
        emotions: Emotion label order corresponding to axis 1.
    """

    directions: NDArray[np.float32]
    means: NDArray[np.float32] | None = None
    seeds: tuple[int, ...] = ()
    emotions: tuple[str, ...] = _EMOTIONS

    def __post_init__(self) -> None:
        """Validates probe array dimensions and metadata lengths."""
        if self.directions.ndim != 4 or 0 in self.directions.shape:
            raise ValueError(
                "directions must have non-empty shape (seeds, 6, L, H), "
                f"got {self.directions.shape}"
            )
        if self.directions.shape[1] != len(self.emotions):
            raise ValueError(
                f"directions axis 1 must match {len(self.emotions)} emotions, "
                f"got {self.directions.shape[1]}"
            )
        if self.means is not None and self.means.shape != self.directions.shape:
            raise ValueError(
                f"means shape {self.means.shape} must match directions "
                f"shape {self.directions.shape}"
            )
        if self.seeds and len(self.seeds) != self.directions.shape[0]:
            raise ValueError(
                f"got {len(self.seeds)} seeds for "
                f"{self.directions.shape[0]} probe slots"
            )


@dataclasses.dataclass(frozen=True)
class Continuity:
    """Agreement between re-read and reference E1 message z-scores.

    Attributes:
        layer: One-based decoder layer compared.
        emotion: Emotion name compared.
        pearson_r: Pearson correlation between the two score vectors.
        max_abs_diff: Maximum absolute difference between the two vectors.
    """

    layer: int
    emotion: str
    pearson_r: float
    max_abs_diff: float


def _derive_seed(base: int, *keys: str | int) -> int:
    digest = hashlib.sha256(repr((base, keys)).encode()).digest()
    return int.from_bytes(digest[:4], "big")


def _encode_emotions(emotions: Sequence[str]) -> NDArray[np.int64]:
    ids = np.empty(len(emotions), dtype=np.int64)
    for idx, name in enumerate(emotions):
        if name not in _EMOTION_INDEX:
            raise ValueError(
                f"Unknown emotion {name!r}; expected one of {_EMOTIONS}"
            )
        ids[idx] = _EMOTION_INDEX[name]
    return ids


def _one_vs_rest_pairs(
    classes: NDArray[np.int64],
    target: int,
    *,
    seed: int,
    n_pairs: int,
) -> NDArray[np.int64]:
    members = np.flatnonzero(classes == target)
    others = np.flatnonzero(classes != target)
    if len(members) == 0:
        raise ValueError(f"Target class {target} has no training member.")
    if len(others) == 0:
        raise ValueError(f"No training member outside target class {target}.")
    rng = np.random.default_rng(seed)
    available = min(len(members), len(others))
    if not 1 <= n_pairs <= available:
        raise ValueError(
            f"n_pairs must be between 1 and {available}, got {n_pairs}"
        )
    matches = np.stack(
        [
            rng.permutation(members)[:available],
            rng.permutation(others)[:available],
        ],
        axis=1,
    ).astype(np.int64)
    pairs = matches[rng.permutation(len(matches))[:n_pairs]]
    flip = rng.random(n_pairs) < 0.5
    pairs[flip] = pairs[flip][:, ::-1]
    return pairs


def _training_pairs(
    classes: NDArray[np.int64],
    target: int,
    *,
    seed: int,
    n_pairs: int,
    base_seed: int = 0,
) -> NDArray[np.int64]:
    stim_seed = _derive_seed(base_seed, "train", _EMOTIONS[target], seed)
    pair_seed = int(np.random.default_rng(stim_seed).integers(2**32))
    return _one_vs_rest_pairs(classes, target, seed=pair_seed, n_pairs=n_pairs)


def _pair_orientation(
    projections: NDArray[np.float64], positive: NDArray[np.bool_]
) -> float:
    members = projections.reshape(-1, 2)
    pos_col = positive.reshape(-1, 2).argmax(axis=1)
    highest = members.max(axis=1)
    lowest = members.min(axis=1)
    own = members[np.arange(members.shape[0]), pos_col]
    gap = float((own == highest).mean() - (own == lowest).mean())
    return -1.0 if gap < 0.0 else 1.0


def _fit_layer_direction(
    rows: NDArray[np.float64], positive: NDArray[np.bool_]
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    mean = rows.mean(axis=0)
    centered = rows - mean
    scale = float(np.linalg.norm(centered) / np.sqrt(centered.shape[0]))
    if scale == 0.0:
        raise ValueError("Centered activations have zero norm.")
    model = LogisticRegression(C=1.0, max_iter=1000).fit(
        centered / scale, positive
    )
    coef = np.asarray(model.coef_[0], dtype=np.float64) / scale
    raw_norm = float(np.linalg.norm(coef))
    if raw_norm == 0.0:
        raise ValueError("Fitted direction has zero norm.")
    unit = coef / raw_norm
    if unit[np.argmax(np.abs(unit))] < 0:
        unit = -unit
    direction = unit.astype(np.float32)
    mean_f32 = mean.astype(np.float32)
    projections = (rows - mean_f32) @ direction.astype(np.float64)
    sign = _pair_orientation(projections, positive)
    oriented = (np.float32(sign) * direction).astype(np.float32)
    return oriented, mean_f32


def fit_probe(
    acts: FloatArray,
    emotions: Sequence[str],
    splits: Sequence[str],
    *,
    seeds: Sequence[int] = tuple(range(10)),
    n_pairs: int = 64,
    base_seed: int = 0,
) -> Probe:
    """Fits E1's six one-vs-rest logistic probes per seed and layer.

    Args:
        acts: Scenario activations of shape (n, L, H) where axis 1 index 0
            corresponds to decoder block 1.
        emotions: Length-n sequence of emotion names in E1's label set.
        splits: Length-n sequence of split names; only ``"train"`` rows are
            used to fit the probes.
        seeds: Seed indices to fit along axis 0 of the returned probe.
        n_pairs: Number of one-vs-rest pairs sampled per seed and emotion.
        base_seed: Experiment base seed matching E1's seed derivation.

    Returns:
        Fitted ``Probe`` with oriented unit directions and training means of
        shape (len(seeds), 6, L, H).

    Raises:
        ValueError: If array shapes, labels, splits, seeds, or pair counts
            are invalid, or if any layer has zero variance.
    """
    acts_arr = np.asarray(acts)
    if acts_arr.ndim != 3 or 0 in acts_arr.shape:
        raise ValueError(
            f"acts must have non-empty shape (n, L, H), got {acts_arr.shape}"
        )
    if not np.isfinite(acts_arr).all():
        raise ValueError("acts must contain only finite values.")
    n_items, n_layers, hidden_dim = acts_arr.shape
    if len(emotions) != n_items or len(splits) != n_items:
        raise ValueError(
            "emotions and splits must match the first axis of acts."
        )
    seed_tuple = tuple(seeds)
    if not seed_tuple or any(
        isinstance(s, bool) or not isinstance(s, (int, np.integer))
        for s in seed_tuple
    ):
        raise ValueError("seeds must be a non-empty sequence of integers.")
    if (
        isinstance(n_pairs, bool)
        or not isinstance(n_pairs, (int, np.integer))
        or n_pairs < 1
    ):
        raise ValueError(f"n_pairs must be a positive integer, got {n_pairs}")

    all_classes = _encode_emotions(emotions)
    train_idx = np.array(
        [idx for idx, split in enumerate(splits) if split == "train"],
        dtype=np.int64,
    )
    if train_idx.size == 0:
        raise ValueError("splits contains no 'train' rows.")
    train_acts = acts_arr[train_idx]
    train_classes = all_classes[train_idx]

    n_emotions = len(_EMOTIONS)
    directions = np.empty(
        (len(seed_tuple), n_emotions, n_layers, hidden_dim), dtype=np.float32
    )
    means = np.empty_like(directions)

    for seed_pos, seed in enumerate(seed_tuple):
        for emo_idx in range(n_emotions):
            pairs = _training_pairs(
                train_classes,
                emo_idx,
                seed=int(seed),
                n_pairs=n_pairs,
                base_seed=base_seed,
            )
            order = pairs.reshape(-1)
            positive = train_classes[order] == emo_idx
            for layer_idx in range(n_layers):
                rows = np.asarray(
                    train_acts[order, layer_idx, :], dtype=np.float64
                )
                direction, mean = _fit_layer_direction(rows, positive)
                directions[seed_pos, emo_idx, layer_idx] = direction
                means[seed_pos, emo_idx, layer_idx] = mean

    return Probe(
        directions=directions,
        means=means,
        seeds=tuple(int(s) for s in seed_tuple),
        emotions=_EMOTIONS,
    )


def raw_scores(probe: Probe, acts: FloatArray) -> NDArray[np.float64]:
    """Projects activations onto probe directions and averages over seeds.

    Args:
        probe: Fitted ``Probe`` returned by ``fit_probe``.
        acts: Activations of shape (n, L, H).

    Returns:
        Float64 array of shape (L, 6, n) containing seed-averaged oriented
        projections.

    Raises:
        ValueError: If ``acts`` is not finite or does not match ``probe``.
    """
    acts_arr = np.asarray(acts)
    n_seeds, n_emotions, n_layers, hidden_dim = probe.directions.shape
    if (
        acts_arr.ndim != 3
        or acts_arr.shape[1] != n_layers
        or acts_arr.shape[2] != hidden_dim
    ):
        raise ValueError(
            f"acts must have shape (n, {n_layers}, {hidden_dim}), "
            f"got {acts_arr.shape}"
        )
    if not np.isfinite(acts_arr).all():
        raise ValueError("acts must contain only finite values.")

    n_items = acts_arr.shape[0]
    scores = np.empty((n_layers, n_emotions, n_items), dtype=np.float64)
    for layer_idx in range(n_layers):
        h_layer = np.asarray(acts_arr[:, layer_idx, :], dtype=np.float64)
        d_layer = probe.directions[:, :, layer_idx, :].astype(np.float64)
        proj = (h_layer @ d_layer.reshape(-1, hidden_dim).T).T.reshape(
            n_seeds, n_emotions, n_items
        )
        if probe.means is not None:
            m_layer = probe.means[:, :, layer_idx, :].astype(np.float64)
            offset = np.einsum("seh,seh->se", m_layer, d_layer)
            proj = proj - offset[:, :, None]
        scores[layer_idx] = (
            proj.astype(np.float32).mean(axis=0).astype(np.float64)
        )
    return scores


def standardize(raw: FloatArray, reference: FloatArray) -> NDArray[np.float64]:
    """Standardizes raw scores per (layer, emotion) using reference stats.

    Args:
        raw: Scores of shape (L, E, n) to standardize.
        reference: Reference scores (for example validation scenarios) of
            shape (L, E, n_ref) with ``n_ref >= 2``; standardized with
            sample standard deviation (ddof=1).

    Returns:
        Standardized float64 array of shape (L, E, n).

    Raises:
        ValueError: If shapes disagree, values are non-finite, ``reference``
            has fewer than 2 samples, or any reference std is zero.
    """
    raw_arr = np.asarray(raw, dtype=np.float64)
    ref_arr = np.asarray(reference, dtype=np.float64)
    if raw_arr.ndim != 3 or ref_arr.ndim != 3:
        raise ValueError(
            f"raw and reference must be 3D arrays, got {raw_arr.shape} and "
            f"{ref_arr.shape}"
        )
    if raw_arr.shape[:2] != ref_arr.shape[:2]:
        raise ValueError(
            f"raw shape {raw_arr.shape[:2]} and reference shape "
            f"{ref_arr.shape[:2]} must match on (L, E)."
        )
    if ref_arr.shape[2] < 2:
        raise ValueError(
            "reference must contain at least 2 samples for ddof=1."
        )
    if not (np.isfinite(raw_arr).all() and np.isfinite(ref_arr).all()):
        raise ValueError("raw and reference must contain only finite values.")

    mean = ref_arr.mean(axis=2, keepdims=True)
    std = ref_arr.std(axis=2, ddof=1, keepdims=True)
    if (std == 0.0).any():
        raise ValueError("reference has zero standard deviation.")
    return (raw_arr - mean) / std


def six_way_layer(
    z_val: FloatArray,
    val_labels: Sequence[str] | NDArray[np.integer[Any]],
) -> int:
    """Selects the 1-based layer maximizing six-way validation accuracy.

    Ties are broken in favor of the earliest layer.

    Args:
        z_val: Standardized validation scores of shape (L, 6, n_val).
        val_labels: Length-n_val sequence of emotion names (or integer class
            indices in 0..5).

    Returns:
        One-based decoder layer index in ``1..L``.

    Raises:
        ValueError: If shapes or labels are invalid or ``z_val`` is non-finite.
    """
    z_arr = np.asarray(z_val, dtype=np.float64)
    if (
        z_arr.ndim != 3
        or z_arr.shape[0] < 1
        or z_arr.shape[1] != len(_EMOTIONS)
        or z_arr.shape[2] < 1
    ):
        raise ValueError(
            f"z_val must have non-empty shape (L, {len(_EMOTIONS)}, n_val), "
            f"got {z_arr.shape}"
        )
    if not np.isfinite(z_arr).all():
        raise ValueError("z_val must contain only finite values.")

    if isinstance(val_labels, np.ndarray) and np.issubdtype(
        val_labels.dtype, np.integer
    ):
        label_ids = val_labels.astype(np.int64, copy=False)
        if (
            label_ids.ndim != 1
            or label_ids.shape[0] != z_arr.shape[2]
            or label_ids.min() < 0
            or label_ids.max() >= len(_EMOTIONS)
        ):
            raise ValueError(
                "val_labels integer IDs out of range or wrong len."
            )
    else:
        if len(val_labels) != z_arr.shape[2]:
            raise ValueError(
                f"Expected {z_arr.shape[2]} val_labels, got {len(val_labels)}."
            )
        label_ids = _encode_emotions([str(label) for label in val_labels])

    accuracy = (z_arr.argmax(axis=1) == label_ids[None, :]).mean(axis=1)
    return int(np.argmax(accuracy)) + 1


def compare_scores(
    z_new: FloatArray,
    z_e1: FloatArray,
    *,
    layer: int,
    emotion: str = "fear",
) -> Continuity:
    """Compares re-computed and reference E1 z-scores at one layer and emotion.

    Args:
        z_new: Newly computed z-scores of shape (L, 6, n).
        z_e1: Reference E1 z-scores of shape (L, 6, n).
        layer: One-based decoder layer index in ``1..L``.
        emotion: Emotion name to compare (default ``"fear"``).

    Returns:
        ``Continuity`` summary with Pearson r and maximum absolute difference.

    Raises:
        ValueError: If shapes mismatch, values are non-finite, ``layer`` or
            ``emotion`` is invalid, or either vector is constant.
    """
    new_arr = np.asarray(z_new, dtype=np.float64)
    e1_arr = np.asarray(z_e1, dtype=np.float64)
    if new_arr.ndim != 3 or new_arr.shape != e1_arr.shape:
        raise ValueError(
            f"z_new shape {new_arr.shape} and z_e1 shape {e1_arr.shape} "
            "must be identical 3D arrays."
        )
    if new_arr.shape[1] != len(_EMOTIONS) or new_arr.shape[2] < 2:
        raise ValueError(
            f"Expected shape (L, {len(_EMOTIONS)}, n >= 2), got {new_arr.shape}"
        )
    if not (np.isfinite(new_arr).all() and np.isfinite(e1_arr).all()):
        raise ValueError("z_new and z_e1 must contain only finite values.")
    if isinstance(layer, bool) or not 1 <= layer <= new_arr.shape[0]:
        raise ValueError(
            f"layer must be in 1..{new_arr.shape[0]}, got {layer!r}"
        )
    if emotion not in _EMOTION_INDEX:
        raise ValueError(
            f"Unknown emotion {emotion!r}; expected one of {_EMOTIONS}"
        )

    emo_idx = _EMOTION_INDEX[emotion]
    v_new = new_arr[layer - 1, emo_idx]
    v_e1 = e1_arr[layer - 1, emo_idx]
    max_abs_diff = float(np.max(np.abs(v_new - v_e1)))

    centered_new = v_new - v_new.mean()
    centered_e1 = v_e1 - v_e1.mean()
    denom = float(np.linalg.norm(centered_new) * np.linalg.norm(centered_e1))
    if denom == 0.0:
        raise ValueError("Cannot compute Pearson r for a constant vector.")
    pearson_r = float(
        np.clip(np.dot(centered_new, centered_e1) / denom, -1.0, 1.0)
    )
    return Continuity(
        layer=layer,
        emotion=emotion,
        pearson_r=pearson_r,
        max_abs_diff=max_abs_diff,
    )


def load_e1_scores(path: str | pathlib.Path) -> dict[str, NDArray[Any]]:
    """Loads and validates an E1 ``message_scores.npz`` archive.

    Args:
        path: Path to an E1 ``message_scores.npz`` file.

    Returns:
        Mapping of array names to NumPy arrays (omitting embedded ``_meta``).

    Raises:
        ValueError: If required keys are missing, array shapes do not match
            E1's ``(L, 6, 192)`` layout, or score arrays contain non-finite
            values.
    """
    with np.load(pathlib.Path(path), allow_pickle=False) as archive:
        data: dict[str, NDArray[Any]] = {
            key: archive[key] for key in archive.files if key != "_meta"
        }

    missing = [key for key in _REQUIRED_SCORE_KEYS if key not in data]
    if missing:
        raise ValueError(f"Archive is missing required keys: {missing}")

    raw_last = data["raw_last"]
    z_last = data["z_last"]
    condition = data["condition"]
    frame = data["frame"]

    if (
        raw_last.ndim != 3
        or raw_last.shape[0] < 1
        or raw_last.shape[1] != len(_EMOTIONS)
    ):
        raise ValueError(
            f"raw_last must have shape (L, {len(_EMOTIONS)}, "
            f"{_E1_MESSAGE_COUNT}), got {raw_last.shape}"
        )
    if raw_last.shape[2] != _E1_MESSAGE_COUNT:
        raise ValueError(
            f"raw_last must have {_E1_MESSAGE_COUNT} messages, "
            f"got {raw_last.shape[2]}"
        )
    if z_last.shape != raw_last.shape:
        raise ValueError(
            f"z_last shape {z_last.shape} must match raw_last shape "
            f"{raw_last.shape}"
        )
    if condition.shape != (_E1_MESSAGE_COUNT,):
        raise ValueError(
            f"condition must have shape ({_E1_MESSAGE_COUNT},), "
            f"got {condition.shape}"
        )
    if frame.shape != (_E1_MESSAGE_COUNT,):
        raise ValueError(
            f"frame must have shape ({_E1_MESSAGE_COUNT},), got {frame.shape}"
        )
    if not (np.isfinite(raw_last).all() and np.isfinite(z_last).all()):
        raise ValueError("raw_last and z_last must contain only finite values.")

    n_layers = raw_last.shape[0]
    if "layers_last" in data and data["layers_last"].shape != (n_layers,):
        raise ValueError(
            f"layers_last must have shape ({n_layers},), "
            f"got {data['layers_last'].shape}"
        )
    for key in ("reference_mean_last", "reference_std_last"):
        if key in data and data[key].shape != (n_layers, len(_EMOTIONS)):
            raise ValueError(
                f"{key} must have shape ({n_layers}, {len(_EMOTIONS)}), "
                f"got {data[key].shape}"
            )
    return data
