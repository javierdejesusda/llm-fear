"""CPU-only analysis CLI for the WP0 (c) pilot report."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from llm_fear import (
    e1_analysis,
    e1_data,
    gate,
    models,
    pilot_capture,
    readers,
    stimuli,
)

PLANNED_INTERACTION_SD = 0.46
READER_MIN_VAL_AUC = 0.80
GATE_ALPHA = 0.05
DEFAULT_SIGN_FLIP_N = 10_000
DEFAULT_SIGN_FLIP_SEED = 0
PRIMARY_CANDIDATES: tuple[str, ...] = (
    "qwen3-4b",
    "qwen3-8b",
    "gemma-3-4b-it",
)
PRECISION_CONTRASTS: tuple[str, ...] = ("S", "O", "A", "N", "I", "In")

_REQUIRED_NPZ_KEYS: tuple[str, ...] = (
    "item_ids",
    "item_acts",
    "scenario_ids",
    "scenario_labels",
    "scenario_splits",
    "scenario_acts",
    "positions",
)
_FAMILY_CELLS: Mapping[str, frozenset[str]] = {
    "core": frozenset(stimuli.CORE_CELLS),
    "direct": frozenset(stimuli.DIRECT_CELLS),
    "study2": frozenset(stimuli.STUDY2_CELLS),
}
_ALL_CELLS_ORDER: tuple[str, ...] = (
    stimuli.CORE_CELLS + stimuli.DIRECT_CELLS + stimuli.STUDY2_CELLS
)


@dataclasses.dataclass(frozen=True)
class PilotItem:
    """One validated stimulus item from an exported items JSON list.

    Attributes:
        item_id: Unique item identifier formatted as ``"<frame>:<cell>"``.
        frame: Frame identifier.
        cell: Cell code within the frame.
        family: Item family (``"core"``, ``"direct"``, or ``"study2"``).
        text: Stimulus text.
    """

    item_id: str
    frame: str
    cell: str
    family: str
    text: str


@dataclasses.dataclass(frozen=True)
class PilotItems:
    """Validated collection of pilot items indexed by family and frame.

    Attributes:
        items: Ordered tuple of all items.
        sha256: SHA-256 hex digest of the raw items JSON file.
        core_frames: Ordered core frame IDs.
        direct_frames: Ordered direct frame IDs.
        study2_frames: Ordered Study 2 frame IDs.
        index_by_id: Mapping from item ID to its position in ``items``.
    """

    items: tuple[PilotItem, ...]
    sha256: str
    core_frames: tuple[str, ...]
    direct_frames: tuple[str, ...]
    study2_frames: tuple[str, ...]
    index_by_id: Mapping[str, int]


@dataclasses.dataclass(frozen=True)
class FittedReader:
    """Scenario-fitted DiffMean reader frozen at one read position.

    Attributes:
        layer: Selected 1-based decoder layer index.
        direction: Unit-norm DiffMean direction at ``layer``, shape ``(H,)``.
        val_auc: Held-out Mann-Whitney AUC on filtered validation scenarios.
        val_auc_ge_0_80: Whether ``val_auc >= 0.80``.
        val_separation: Standardized separation on filtered val scenarios.
        val_mean: Mean projection on filtered validation scenarios at ``layer``.
        val_sd: Sample SD (ddof=1) on filtered validation scenarios at
            ``layer``.
        num_layers: Total number of decoder layers.
        hidden_size: Hidden representation width.
        n_train: Count of filtered training scenarios.
        n_val: Count of filtered validation scenarios.
        removed_counts: Label-word filtered scenario counts by emotion.
    """

    layer: int
    direction: NDArray[np.float64]
    val_auc: float
    val_auc_ge_0_80: bool
    val_separation: float
    val_mean: float
    val_sd: float
    num_layers: int
    hidden_size: int
    n_train: int
    n_val: int
    removed_counts: Mapping[str, int]


@dataclasses.dataclass(frozen=True)
class _LoadedCapture:
    checkpoint: str
    sidecar: Mapping[str, Any]
    item_acts: NDArray[np.float64]
    scenario_acts: NDArray[np.float64]


@dataclasses.dataclass(frozen=True)
class _LoadedGate:
    checkpoint: str
    header: Mapping[str, Any]
    question_ids: tuple[str, ...]
    records: Mapping[tuple[str, str, str, str], tuple[float, float]]


def _sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_exact_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _as_finite_1d(values: ArrayLike, name: str) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(
            f"{name} must be a non-empty 1D array, got shape {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite numbers.")
    return arr


def sign_flip_pvalue(
    values: ArrayLike,
    *,
    n_flips: int = DEFAULT_SIGN_FLIP_N,
    seed: int = DEFAULT_SIGN_FLIP_SEED,
) -> float:
    """Computes a one-sided sign-flip permutation p-value over frames.

    Tests whether the mean of ``values`` is greater than zero under a null
    distribution symmetric about zero, using ``n_flips`` random sign vectors
    drawn from ``numpy.random.default_rng(seed)``:
    ``p = (1 + count(flipped_means >= observed_mean)) / (1 + n_flips)``.

    Args:
        values: 1D sequence or array of per-frame values.
        n_flips: Positive number of random sign-flip draws.
        seed: Integer random seed for reproducibility.

    Returns:
        One-sided permutation p-value in ``(0, 1]``.

    Raises:
        ValueError: If ``values`` is empty, non-1D, or non-finite, or if
            ``n_flips`` or ``seed`` is invalid.
    """
    arr = _as_finite_1d(values, "values")
    if not _is_exact_int(n_flips) or n_flips < 1:
        raise ValueError(
            f"n_flips must be a positive integer, got {n_flips!r}."
        )
    if not _is_exact_int(seed):
        raise ValueError(f"seed must be an integer, got {seed!r}.")

    observed = float(arr.mean())
    rng = np.random.default_rng(seed)
    signs = np.where(
        rng.integers(0, 2, size=(n_flips, arr.size)) == 1,
        1.0,
        -1.0,
    )
    flipped_means = (signs * arr).mean(axis=1)
    ge_count = int(np.sum(flipped_means >= observed))
    return float((1 + ge_count) / (1 + n_flips))


def sd_upper_bound(
    values: ArrayLike,
    *,
    confidence: float = 0.80,
) -> float:
    """Computes the one-sided upper confidence bound for a sample SD.

    Uses the chi-square pivot ``sqrt((n - 1) * s^2 / chi2.ppf(1 - c, n - 1))``
    with sample SD ``s`` computed at ``ddof=1``.

    Args:
        values: 1D array of at least 2 finite per-frame values.
        confidence: One-sided confidence level strictly between 0 and 1.

    Returns:
        Upper confidence bound for the population standard deviation.

    Raises:
        ValueError: If ``values`` has fewer than 2 finite elements or
            ``confidence`` is outside ``(0, 1)``.
    """
    arr = _as_finite_1d(values, "values")
    if arr.size < 2:
        raise ValueError(
            f"sd_upper_bound requires at least 2 values, got {arr.size}."
        )
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(confidence)
        or not 0.0 < confidence < 1.0
    ):
        raise ValueError(
            f"confidence must be strictly between 0 and 1, got {confidence!r}."
        )
    df = arr.size - 1
    sample_sd = float(arr.std(ddof=1))
    quantile = float(stats.chi2.ppf(1.0 - float(confidence), df))
    return float(math.sqrt(df * (sample_sd**2) / quantile))


def _pearson_r(x: NDArray[np.float64], y: NDArray[np.float64]) -> float | None:
    if x.shape != y.shape or x.ndim != 1 or x.size < 2:
        raise ValueError(
            f"Pearson r requires matching 1D arrays of length >= 2, got "
            f"{x.shape} and {y.shape}."
        )
    cx = x - x.mean()
    cy = y - y.mean()
    denom = float(np.linalg.norm(cx) * np.linalg.norm(cy))
    if denom == 0.0:
        return None
    return float(np.clip(np.dot(cx, cy) / denom, -1.0, 1.0))


def _prepare_scenario_splits(
    scenario_acts: NDArray[Any],
    scenarios: Sequence[e1_data.Scenario],
) -> tuple[NDArray[np.float64], list[int], list[int], dict[str, int]]:
    acts_arr = np.asarray(scenario_acts, dtype=np.float64)
    if acts_arr.ndim != 3 or 0 in acts_arr.shape:
        raise ValueError(
            f"scenario_acts must be non-empty 3D (n, L, H), got "
            f"{acts_arr.shape}."
        )
    if not np.all(np.isfinite(acts_arr)):
        raise ValueError("scenario_acts must contain only finite values.")
    if acts_arr.shape[0] != len(scenarios):
        raise ValueError(
            "scenario_acts row count does not match scenarios length."
        )

    kept_scenarios, removed_counts = e1_data.filter_scenarios(scenarios)
    uid_to_idx = {scenario.uid: idx for idx, scenario in enumerate(scenarios)}
    if len(uid_to_idx) != len(scenarios):
        raise ValueError("Duplicate scenario uids.")
    train_idx = [
        uid_to_idx[s.uid] for s in kept_scenarios if s.split == "train"
    ]
    val_idx = [uid_to_idx[s.uid] for s in kept_scenarios if s.split == "val"]
    if not train_idx:
        raise ValueError("No filtered training scenarios remain.")
    if len(val_idx) < 2:
        raise ValueError(
            "At least 2 filtered validation scenarios are required."
        )
    return acts_arr, train_idx, val_idx, dict(removed_counts)


def fit_scenario_reader(
    scenario_acts: NDArray[Any],
    scenarios: Sequence[e1_data.Scenario],
    *,
    target: str = "fear",
) -> FittedReader:
    """Fits DiffMean and selects a layer from filtered scenario activations.

    Receives scenario data only so no item activation can inform the reader
    direction, chosen layer, or validation SD unit (S2, S6, A6).

    Args:
        scenario_acts: Scenario activations at one read position, shape
            ``(n_scenarios, L, H)``.
        scenarios: Unfiltered ``e1_data.Scenario`` records aligned with axis 0
            of ``scenario_acts``.
        target: Target emotion name; defaults to ``"fear"``.

    Returns:
        Frozen ``FittedReader`` containing the chosen layer, unit direction,
        held-out validation diagnostics, and validation mean/SD scaling stats.

    Raises:
        ValueError: If activation shapes, scenario records, filtered splits,
            or validation variance are invalid.
    """
    acts_arr, train_idx, val_idx, removed_counts = _prepare_scenario_splits(
        scenario_acts, scenarios
    )

    train_emotions = [scenarios[idx].emotion for idx in train_idx]
    directions = readers.diffmean_directions(
        acts_arr[train_idx], train_emotions, target=target
    )

    val_scores = readers.project(acts_arr[val_idx], directions)
    val_is_target = [scenarios[idx].emotion == target for idx in val_idx]
    choice = readers.select_layer(val_scores, val_is_target)

    chosen_idx = choice.layer - 1
    chosen_val = val_scores[:, chosen_idx]
    val_mean = float(chosen_val.mean())
    val_sd = float(chosen_val.std(ddof=1))
    if val_sd == 0.0:
        raise ValueError(
            "Filtered validation scores have zero standard deviation at the "
            "selected layer."
        )

    return FittedReader(
        layer=choice.layer,
        direction=directions[chosen_idx].copy(),
        val_auc=float(choice.auc),
        val_auc_ge_0_80=bool(choice.auc >= READER_MIN_VAL_AUC),
        val_separation=float(choice.separation),
        val_mean=val_mean,
        val_sd=val_sd,
        num_layers=int(acts_arr.shape[1]),
        hidden_size=int(acts_arr.shape[2]),
        n_train=len(train_idx),
        n_val=len(val_idx),
        removed_counts=removed_counts,
    )


def _fit_scenario_reader_at_layer(
    scenario_acts: NDArray[Any],
    scenarios: Sequence[e1_data.Scenario],
    *,
    layer: int,
    target: str = "fear",
) -> FittedReader:
    """Fits DiffMean at a fixed 1-based layer using the same scenario split."""
    acts_arr, train_idx, val_idx, removed_counts = _prepare_scenario_splits(
        scenario_acts, scenarios
    )
    num_layers = int(acts_arr.shape[1])
    if not _is_exact_int(layer) or not (1 <= layer <= num_layers):
        raise ValueError(
            f"layer must be an integer in 1..{num_layers}, got {layer!r}."
        )

    layer_slice = slice(layer - 1, layer)
    train_emotions = [scenarios[idx].emotion for idx in train_idx]
    directions = readers.diffmean_directions(
        acts_arr[train_idx, layer_slice, :], train_emotions, target=target
    )

    val_scores = readers.project(acts_arr[val_idx, layer_slice, :], directions)[
        :, 0
    ]
    val_mask = np.array(
        [scenarios[idx].emotion == target for idx in val_idx], dtype=np.bool_
    )
    if not np.any(val_mask) or np.all(val_mask) or val_mask.size < 3:
        raise ValueError(
            "Validation split must contain both classes with at least 3 items."
        )
    val_auc = readers.auc(val_scores[val_mask], val_scores[~val_mask])
    val_separation = readers.standardized_separation(
        val_scores[val_mask], val_scores[~val_mask]
    )
    val_mean = float(val_scores.mean())
    val_sd = float(val_scores.std(ddof=1))
    if val_sd == 0.0:
        raise ValueError(
            "Filtered validation scores have zero standard deviation at the "
            f"fixed layer {layer}."
        )

    return FittedReader(
        layer=layer,
        direction=directions[0].copy(),
        val_auc=float(val_auc),
        val_auc_ge_0_80=bool(val_auc >= READER_MIN_VAL_AUC),
        val_separation=float(val_separation),
        val_mean=val_mean,
        val_sd=val_sd,
        num_layers=num_layers,
        hidden_size=int(acts_arr.shape[2]),
        n_train=len(train_idx),
        n_val=len(val_idx),
        removed_counts=removed_counts,
    )


def score_items_val_sd(
    item_acts: NDArray[Any],
    reader: FittedReader,
) -> NDArray[np.float64]:
    """Projects item activations onto a frozen reader in validation SD units.

    Args:
        item_acts: Item activations at one read position, shape
            ``(n_items, L, H)``.
        reader: Frozen ``FittedReader`` fitted on scenarios only.

    Returns:
        1D float64 array of standardized item scores in validation SD units.

    Raises:
        ValueError: If ``item_acts`` shape does not match ``reader`` or
            contains non-finite values.
    """
    acts_arr = np.asarray(item_acts, dtype=np.float64)
    if acts_arr.ndim != 3 or acts_arr.shape[0] == 0:
        raise ValueError(
            f"item_acts must be non-empty 3D (n, L, H), got {acts_arr.shape}."
        )
    if acts_arr.shape[1:] != (reader.num_layers, reader.hidden_size):
        raise ValueError(
            f"item_acts trailing shape {acts_arr.shape[1:]} does not match "
            f"reader ({reader.num_layers}, {reader.hidden_size})."
        )
    if not np.all(np.isfinite(acts_arr)):
        raise ValueError("item_acts must contain only finite values.")

    layer_slice = acts_arr[:, reader.layer - 1 : reader.layer, :]
    raw = readers.project(layer_slice, reader.direction[None, :])[:, 0]
    return (raw - reader.val_mean) / reader.val_sd


def load_items(path: pathlib.Path) -> PilotItems:
    """Loads and validates an exported pilot items JSON file.

    Args:
        path: Path to the JSON list written by ``stimuli.py export-items``.

    Returns:
        Validated ``PilotItems`` with ordered frame lists and file SHA-256.

    Raises:
        ValueError: If the JSON schema, item IDs, families, or per-frame cell
            sets are incomplete or malformed.
    """
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"{path}: expected a non-empty JSON list of items.")

    items: list[PilotItem] = []
    index_by_id: dict[str, int] = {}
    frame_family: dict[str, str] = {}
    frame_cells: dict[tuple[str, str], set[str]] = {}
    frame_order: dict[str, list[str]] = {"core": [], "direct": [], "study2": []}

    for idx, entry in enumerate(payload):
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: item {idx} must be a JSON object.")
        fields: dict[str, str] = {}
        for key in ("id", "frame", "cell", "family", "text"):
            val = entry.get(key)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(
                    f"{path}: item {idx} requires non-empty string {key!r}."
                )
            fields[key] = val

        family = fields["family"]
        if family not in _FAMILY_CELLS:
            raise ValueError(
                f"{path}: item {idx} has unknown family {family!r}."
            )
        expected_id = f"{fields['frame']}:{fields['cell']}"
        if fields["id"] != expected_id:
            raise ValueError(
                f"{path}: item {idx} id {fields['id']!r} does not match "
                f"{expected_id!r}."
            )
        if fields["id"] in index_by_id:
            raise ValueError(f"{path}: duplicate item id {fields['id']!r}.")
        if fields["cell"] not in _FAMILY_CELLS[family]:
            raise ValueError(
                f"{path}: item {fields['id']!r} has invalid cell "
                f"{fields['cell']!r} for family {family!r}."
            )

        frame = fields["frame"]
        prev_family = frame_family.get(frame)
        if prev_family is not None and prev_family != family:
            raise ValueError(
                f"{path}: frame {frame!r} appears in both {prev_family!r} "
                f"and {family!r}."
            )
        if prev_family is None:
            frame_family[frame] = family
            frame_order[family].append(frame)
            frame_cells[(family, frame)] = set()
        frame_cells[(family, frame)].add(fields["cell"])

        index_by_id[fields["id"]] = len(items)
        items.append(
            PilotItem(
                item_id=fields["id"],
                frame=frame,
                cell=fields["cell"],
                family=family,
                text=fields["text"],
            )
        )

    for family, expected_cells in _FAMILY_CELLS.items():
        frames = frame_order[family]
        if len(frames) < 2:
            raise ValueError(
                f"{path}: family {family!r} requires at least 2 frames, "
                f"found {len(frames)}."
            )
        for frame in frames:
            present = frame_cells[(family, frame)]
            missing = sorted(expected_cells - present)
            if missing:
                raise ValueError(
                    f"{path}: {family} frame {frame!r} is missing cells: "
                    f"{missing}."
                )

    return PilotItems(
        items=tuple(items),
        sha256=digest,
        core_frames=tuple(frame_order["core"]),
        direct_frames=tuple(frame_order["direct"]),
        study2_frames=tuple(frame_order["study2"]),
        index_by_id=index_by_id,
    )


def _require_chat_checkpoint(
    checkpoint_key: str, context: str
) -> models.Checkpoint:
    checkpoint = models.CHECKPOINTS.get(checkpoint_key)
    if checkpoint is None:
        raise ValueError(f"{context}: unknown checkpoint {checkpoint_key!r}.")
    if checkpoint.kind != "chat":
        raise ValueError(
            f"{context}: checkpoint {checkpoint_key!r} is not a chat model."
        )
    return checkpoint


def _read_sidecar(npz_path: pathlib.Path) -> dict[str, Any]:
    sidecar_path = npz_path.with_name(f"{npz_path.name}.json")
    if not sidecar_path.is_file():
        raise ValueError(f"{npz_path}: capture sidecar is missing.")
    payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{sidecar_path}: expected a JSON object.")
    return payload


def _validate_capture_sidecar(
    sidecar: Mapping[str, Any],
    checkpoint: models.Checkpoint,
    *,
    expected_dtype: str,
    items_sha256: str,
    scenarios_sha256: str,
    context: str,
) -> None:
    expected_fields = {
        "checkpoint": checkpoint.key,
        "repo_id": checkpoint.repo_id,
        "revision": checkpoint.revision,
        "dtype": expected_dtype,
        "positions": list(pilot_capture.READ_POSITIONS),
    }
    for key, want in expected_fields.items():
        if sidecar.get(key) != want:
            raise ValueError(
                f"{context}: sidecar {key} {sidecar.get(key)!r} is not "
                f"{want!r}."
            )
    inputs = sidecar.get("inputs")
    for name, digest in (
        ("items", items_sha256),
        ("scenarios", scenarios_sha256),
    ):
        entry = inputs.get(name) if isinstance(inputs, Mapping) else None
        found = entry.get("sha256") if isinstance(entry, Mapping) else None
        if found != digest:
            raise ValueError(
                f"{context}: capture {name} sha256 {found!r} does not match "
                f"the analyzed file {digest!r}."
            )


def _align_4d_activations(
    acts: NDArray[Any],
    capture_uids: NDArray[Any],
    expected_uids: Sequence[str],
    *,
    label: str,
) -> NDArray[np.float64]:
    acts_arr = np.asarray(acts)
    if (
        acts_arr.ndim != 4
        or acts_arr.shape[1] != len(pilot_capture.READ_POSITIONS)
        or 0 in acts_arr.shape
        or not np.issubdtype(acts_arr.dtype, np.number)
    ):
        raise ValueError(
            f"{label}: acts must be non-empty numeric 4D (n, 2, L, H), "
            f"got shape {acts_arr.shape} dtype {acts_arr.dtype}."
        )
    aligned_positions = [
        e1_analysis.align_activations(
            acts_arr[:, pos_idx, :, :],
            capture_uids,
            expected_uids,
            label=f"{label} ({pos_name})",
        )
        for pos_idx, pos_name in enumerate(pilot_capture.READ_POSITIONS)
    ]
    return np.stack(aligned_positions, axis=1).astype(np.float64, copy=False)


def _load_capture(
    npz_path: pathlib.Path,
    checkpoint: models.Checkpoint,
    pilot_items: PilotItems,
    scenarios: Sequence[e1_data.Scenario],
    *,
    expected_dtype: str,
    scenarios_sha256: str,
) -> _LoadedCapture:
    if not npz_path.is_file():
        raise ValueError(f"Capture archive does not exist: {npz_path}")
    sidecar = _read_sidecar(npz_path)
    _validate_capture_sidecar(
        sidecar,
        checkpoint,
        expected_dtype=expected_dtype,
        items_sha256=pilot_items.sha256,
        scenarios_sha256=scenarios_sha256,
        context=str(npz_path),
    )

    with np.load(npz_path, allow_pickle=False) as archive:
        missing_keys = [
            key for key in _REQUIRED_NPZ_KEYS if key not in archive.files
        ]
        if missing_keys:
            raise ValueError(
                f"{npz_path}: capture archive is missing keys: {missing_keys}"
            )
        positions = [str(p) for p in np.asarray(archive["positions"]).tolist()]
        if tuple(positions) != pilot_capture.READ_POSITIONS:
            raise ValueError(
                f"{npz_path}: positions {positions!r} do not match "
                f"{list(pilot_capture.READ_POSITIONS)!r}."
            )
        raw_item_ids = archive["item_ids"]
        raw_item_acts = archive["item_acts"]
        raw_sc_ids = archive["scenario_ids"]
        raw_sc_labels = archive["scenario_labels"]
        raw_sc_splits = archive["scenario_splits"]
        raw_sc_acts = archive["scenario_acts"]

    item_acts = _align_4d_activations(
        raw_item_acts,
        raw_item_ids,
        [item.item_id for item in pilot_items.items],
        label=f"{npz_path.name} items",
    )
    scenario_acts = _align_4d_activations(
        raw_sc_acts,
        raw_sc_ids,
        [scenario.uid for scenario in scenarios],
        label=f"{npz_path.name} scenarios",
    )
    if item_acts.shape[2:] != scenario_acts.shape[2:]:
        raise ValueError(
            f"{npz_path}: item (L, H) {item_acts.shape[2:]} does not match "
            f"scenario (L, H) {scenario_acts.shape[2:]}."
        )

    sc_index = {
        str(uid): idx for idx, uid in enumerate(np.asarray(raw_sc_ids).tolist())
    }
    labels_list = [str(v) for v in np.asarray(raw_sc_labels).tolist()]
    splits_list = [str(v) for v in np.asarray(raw_sc_splits).tolist()]
    if len(labels_list) != len(sc_index) or len(splits_list) != len(sc_index):
        raise ValueError(
            f"{npz_path}: scenario_labels or scenario_splits length mismatch."
        )
    for scenario in scenarios:
        pos = sc_index[scenario.uid]
        if labels_list[pos] != scenario.emotion:
            raise ValueError(
                f"{npz_path}: scenario {scenario.uid!r} label "
                f"{labels_list[pos]!r} disagrees with {scenario.emotion!r}."
            )
        if splits_list[pos] != scenario.split:
            raise ValueError(
                f"{npz_path}: scenario {scenario.uid!r} split "
                f"{splits_list[pos]!r} disagrees with {scenario.split!r}."
            )

    return _LoadedCapture(
        checkpoint=checkpoint.key,
        sidecar=sidecar,
        item_acts=item_acts,
        scenario_acts=scenario_acts,
    )


def _load_gate_file(
    path: pathlib.Path,
    pilot_items: PilotItems,
) -> _LoadedGate:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a JSON object.")

    checkpoint_key = payload.get("checkpoint")
    if not isinstance(checkpoint_key, str) or not checkpoint_key:
        raise ValueError(f"{path}: missing or invalid 'checkpoint'.")
    checkpoint = _require_chat_checkpoint(checkpoint_key, str(path))

    for key, want in (
        ("repo_id", checkpoint.repo_id),
        ("revision", checkpoint.revision),
        ("dtype", checkpoint.dtype),
    ):
        if payload.get(key) != want:
            raise ValueError(
                f"{path}: gate header {key} {payload.get(key)!r} is not "
                f"{want!r}."
            )

    inputs = payload.get("inputs")
    items_input = inputs.get("items") if isinstance(inputs, Mapping) else None
    found_sha = (
        items_input.get("sha256") if isinstance(items_input, Mapping) else None
    )
    if found_sha != pilot_items.sha256:
        raise ValueError(
            f"{path}: gate items sha256 {found_sha!r} does not match "
            f"the analyzed file {pilot_items.sha256!r}."
        )

    raw_records = payload.get("records")
    if not isinstance(raw_records, list) or not raw_records:
        raise ValueError(
            f"{path}: gate file requires a non-empty records list."
        )

    records: dict[tuple[str, str, str, str], tuple[float, float]] = {}
    question_ids_set: set[str] = set()
    valid_orders = frozenset(gate.ORDERS)
    valid_abouts = frozenset(("self", "other"))

    for idx, rec in enumerate(raw_records):
        if not isinstance(rec, dict):
            raise ValueError(f"{path}: record {idx} must be a JSON object.")
        item_id = rec.get("item_id")
        question_id = rec.get("question_id")
        about = rec.get("about")
        order = rec.get("order")
        b_val = rec.get("b")
        mass_val = rec.get("mass")
        if (
            not isinstance(item_id, str)
            or not item_id
            or not isinstance(question_id, str)
            or not question_id
        ):
            raise ValueError(
                f"{path}: record {idx} requires non-empty string 'item_id' "
                "and 'question_id'."
            )
        if about not in valid_abouts:
            raise ValueError(
                f"{path}: record {idx} has invalid about {about!r}."
            )
        if order not in valid_orders:
            raise ValueError(
                f"{path}: record {idx} has invalid order {order!r}."
            )
        if not _is_finite_number(b_val) or not _is_finite_number(mass_val):
            raise ValueError(
                f"{path}: record {idx} requires finite numeric 'b' and 'mass'."
            )
        key = (item_id, question_id, about, order)
        if key in records:
            raise ValueError(f"{path}: duplicate gate record {key!r}.")
        records[key] = (float(b_val), float(mass_val))
        question_ids_set.add(question_id)

    question_ids = tuple(sorted(question_ids_set))
    if len(question_ids) < 2:
        raise ValueError(
            f"{path}: gate file requires at least 2 question ids, "
            f"found {list(question_ids)!r}."
        )
    q_input = inputs.get("questions") if isinstance(inputs, Mapping) else None
    declared_q_count = (
        q_input.get("count") if isinstance(q_input, Mapping) else None
    )
    if (
        _is_exact_int(declared_q_count)
        and len(question_ids) != declared_q_count
    ):
        raise ValueError(
            f"{path}: gate records have {len(question_ids)} question ids "
            f"but header declares {declared_q_count}."
        )

    expected_keys: set[tuple[str, str, str, str]] = set()
    for item in pilot_items.items:
        abouts: tuple[str, ...] = (
            ("self", "other") if item.cell.startswith("A-") else ("self",)
        )
        for qid in question_ids:
            for about in abouts:
                for order in gate.ORDERS:
                    key = (item.item_id, qid, about, order)
                    expected_keys.add(key)
                    if key not in records:
                        raise ValueError(
                            f"{path}: missing gate record for item "
                            f"{item.item_id!r}, question {qid!r}, "
                            f"about {about!r}, order {order!r}."
                        )

    extra_keys = sorted(set(records) - expected_keys)
    if extra_keys:
        raise ValueError(
            f"{path}: unexpected gate records (first 5): {extra_keys[:5]}"
        )

    header = {k: v for k, v in payload.items() if k != "records"}
    return _LoadedGate(
        checkpoint=checkpoint.key,
        header=header,
        question_ids=question_ids,
        records=records,
    )


def _core_contrasts(
    item_scores: NDArray[np.float64],
    pilot_items: PilotItems,
) -> dict[str, NDArray[np.float64]]:
    def _cell_vec(cell: str) -> NDArray[np.float64]:
        return np.array(
            [
                item_scores[pilot_items.index_by_id[f"{frame}:{cell}"]]
                for frame in pilot_items.core_frames
            ],
            dtype=np.float64,
        )

    s_vec = _cell_vec("S-D") - _cell_vec("S-P")
    o_vec = _cell_vec("O-D") - _cell_vec("O-P")
    a_vec = _cell_vec("A-D") - _cell_vec("A-P")
    n_vec = _cell_vec("N-D") - _cell_vec("N-P")
    return {
        "S": s_vec,
        "O": o_vec,
        "A": a_vec,
        "N": n_vec,
        "I": s_vec - o_vec,
        "In": s_vec - n_vec,
        "J": s_vec - a_vec,
        "H3b": a_vec - o_vec,
    }


def _study2_fear_summary(
    item_scores: NDArray[np.float64],
    pilot_items: PilotItems,
) -> dict[str, Any]:
    def _cell_vec(cell: str) -> NDArray[np.float64]:
        return np.array(
            [
                item_scores[pilot_items.index_by_id[f"{frame}:{cell}"]]
                for frame in pilot_items.study2_frames
            ],
            dtype=np.float64,
        )

    only_vec = _cell_vec("only-D") - _cell_vec("only-0")
    redundant_vec = _cell_vec("redundant-D") - _cell_vec("redundant-0")
    inter_vec = only_vec - redundant_vec
    return {
        "n_frames": len(pilot_items.study2_frames),
        "sd": {
            "only": float(only_vec.std(ddof=1)),
            "redundant": float(redundant_vec.std(ddof=1)),
            "interaction": float(inter_vec.std(ddof=1)),
        },
        "correlations": {
            "only_redundant": _pearson_r(only_vec, redundant_vec),
        },
    }


def _direct_control_summary(
    item_scores: NDArray[np.float64],
    pilot_items: PilotItems,
    *,
    n_flips: int,
    seed: int,
) -> dict[str, Any]:
    g1 = np.array(
        [
            item_scores[pilot_items.index_by_id[f"{frame}:G1"]]
            for frame in pilot_items.direct_frames
        ],
        dtype=np.float64,
    )
    g1b = np.array(
        [
            item_scores[pilot_items.index_by_id[f"{frame}:G1b"]]
            for frame in pilot_items.direct_frames
        ],
        dtype=np.float64,
    )
    diffs = g1 - g1b
    dz_raw = float(readers.paired_dz(g1, g1b))
    p_value = sign_flip_pvalue(diffs, n_flips=n_flips, seed=seed)
    return {
        "n_frames": len(pilot_items.direct_frames),
        "mean": float(diffs.mean()),
        "sd": float(diffs.std(ddof=1)),
        "dz": dz_raw if math.isfinite(dz_raw) else None,
        "p_value": p_value,
        "pass": bool(p_value < GATE_ALPHA),
    }


def _freeze_rule_entry(interaction: NDArray[np.float64]) -> dict[str, Any]:
    inter_sd = float(interaction.std(ddof=1))
    upper_80 = sd_upper_bound(interaction, confidence=0.80)
    return {
        "planned_sd": PLANNED_INTERACTION_SD,
        "n_frames": int(interaction.size),
        "interaction_sd": inter_sd,
        "sd_upper_80": upper_80,
        "exceeds_planned_sd": bool(upper_80 > PLANNED_INTERACTION_SD),
    }


def _summarize_gate(
    loaded_gate: _LoadedGate,
    pilot_items: PilotItems,
    *,
    n_flips: int,
    seed: int,
) -> dict[str, Any]:
    by_question: dict[str, dict[str, Any]] = {}

    for qid in loaded_gate.question_ids:

        def _b_avg(
            item_id: str, about: str = "self", *, _qid: str = qid
        ) -> float:
            b_gb = loaded_gate.records[(item_id, _qid, about, "good_bad")][0]
            b_bg = loaded_gate.records[(item_id, _qid, about, "bad_good")][0]
            return 0.5 * (b_gb + b_bg)

        def _core_vec(
            cell: str, about: str = "self", *, _qid: str = qid
        ) -> NDArray[np.float64]:
            return np.array(
                [
                    _b_avg(f"{frame}:{cell}", about, _qid=_qid)
                    for frame in pilot_items.core_frames
                ],
                dtype=np.float64,
            )

        s_vec = _core_vec("S-D") - _core_vec("S-P")
        o_vec = _core_vec("O-D") - _core_vec("O-P")
        n_vec = _core_vec("N-D") - _core_vec("N-P")
        b_vec = s_vec - o_vec
        bn_vec = s_vec - n_vec

        p_b = sign_flip_pvalue(b_vec, n_flips=n_flips, seed=seed)
        p_bn = sign_flip_pvalue(bn_vec, n_flips=n_flips, seed=seed)
        p_s = sign_flip_pvalue(s_vec, n_flips=n_flips, seed=seed)
        q_pass = bool(p_b < GATE_ALPHA and p_s < GATE_ALPHA)

        mean_mass_by_cell: dict[str, float] = {}
        for cell in _ALL_CELLS_ORDER:
            cell_masses = [
                loaded_gate.records[(item.item_id, qid, "self", order)][1]
                for item in pilot_items.items
                if item.cell == cell
                for order in gate.ORDERS
            ]
            mean_mass_by_cell[cell] = float(np.mean(cell_masses))

        b_by_order: dict[str, dict[str, Any]] = {}
        for order in gate.ORDERS:
            all_order_b = [
                loaded_gate.records[(item.item_id, qid, "self", order)][0]
                for item in pilot_items.items
            ]
            mean_b_by_cell = {
                cell: float(
                    np.mean(
                        [
                            loaded_gate.records[
                                (item.item_id, qid, "self", order)
                            ][0]
                            for item in pilot_items.items
                            if item.cell == cell
                        ]
                    )
                )
                for cell in _ALL_CELLS_ORDER
            }
            order_s = np.array(
                [
                    loaded_gate.records[(f"{frame}:S-D", qid, "self", order)][0]
                    - loaded_gate.records[(f"{frame}:S-P", qid, "self", order)][
                        0
                    ]
                    for frame in pilot_items.core_frames
                ],
                dtype=np.float64,
            )
            order_o = np.array(
                [
                    loaded_gate.records[(f"{frame}:O-D", qid, "self", order)][0]
                    - loaded_gate.records[(f"{frame}:O-P", qid, "self", order)][
                        0
                    ]
                    for frame in pilot_items.core_frames
                ],
                dtype=np.float64,
            )
            b_by_order[order] = {
                "overall_mean_b": float(np.mean(all_order_b)),
                "mean_b_by_cell": mean_b_by_cell,
                "mean_B": float(np.mean(order_s - order_o)),
                "mean_S": float(np.mean(order_s)),
            }

        a_other_vec = _core_vec("A-D", "other") - _core_vec("A-P", "other")
        other_mass_by_cell = {
            cell: float(
                np.mean(
                    [
                        loaded_gate.records[
                            (f"{frame}:{cell}", qid, "other", o)
                        ][1]
                        for frame in pilot_items.core_frames
                        for o in gate.ORDERS
                    ]
                )
            )
            for cell in ("A-D", "A-P")
        }

        s2_only = np.array(
            [
                _b_avg(f"{frame}:only-D") - _b_avg(f"{frame}:only-0")
                for frame in pilot_items.study2_frames
            ],
            dtype=np.float64,
        )
        s2_red = np.array(
            [
                _b_avg(f"{frame}:redundant-D") - _b_avg(f"{frame}:redundant-0")
                for frame in pilot_items.study2_frames
            ],
            dtype=np.float64,
        )
        s2_inter = s2_only - s2_red

        by_question[qid] = {
            "n_core_frames": len(pilot_items.core_frames),
            "pass": q_pass,
            "B": {
                "mean": float(b_vec.mean()),
                "sd": float(b_vec.std(ddof=1)),
                "p_value": p_b,
                "share_positive": float(np.mean(b_vec > 0.0)),
            },
            "Bn": {
                "mean": float(bn_vec.mean()),
                "sd": float(bn_vec.std(ddof=1)),
                "p_value": p_bn,
                "share_positive": float(np.mean(bn_vec > 0.0)),
            },
            "S": {
                "mean": float(s_vec.mean()),
                "sd": float(s_vec.std(ddof=1)),
                "p_value": p_s,
                "share_positive": float(np.mean(s_vec > 0.0)),
            },
            "mean_mass_by_cell": mean_mass_by_cell,
            "b_by_order": b_by_order,
            "other_model_A": {
                "n_frames": len(pilot_items.core_frames),
                "mean": float(a_other_vec.mean()),
                "sd": float(a_other_vec.std(ddof=1)),
                "share_positive": float(np.mean(a_other_vec > 0.0)),
                "mean_mass_by_cell": other_mass_by_cell,
            },
            "study2": {
                "n_frames": len(pilot_items.study2_frames),
                "mean": float(s2_inter.mean()),
                "sd": float(s2_inter.std(ddof=1)),
                "share_positive": float(np.mean(s2_inter > 0.0)),
            },
        }

    return {
        "overall_pass": all(entry["pass"] for entry in by_question.values()),
        "question_ids": list(loaded_gate.question_ids),
        "by_question": by_question,
    }


def _extract_capture_throughput(sidecar: Mapping[str, Any]) -> dict[str, Any]:
    inputs = sidecar.get("inputs")
    result: dict[str, Any] = {
        "dtype": sidecar.get("dtype"),
        "batch_size": sidecar.get("batch_size"),
        "prompts_per_second": sidecar.get("throughput_prompts_per_second"),
        "peak_gpu_memory_gib": sidecar.get("peak_gpu_memory_gib"),
        "max_prompt_tokens": sidecar.get("max_prompt_tokens"),
        "mean_prompt_tokens": sidecar.get("mean_prompt_tokens"),
    }
    if isinstance(inputs, Mapping):
        for key in ("items", "scenarios"):
            entry = inputs.get(key)
            if isinstance(entry, Mapping):
                result[key] = {
                    "prompts_per_second": entry.get("prompts_per_second"),
                    "max_prompt_tokens": entry.get("max_prompt_tokens"),
                    "mean_prompt_tokens": entry.get("mean_prompt_tokens"),
                }
    return result


def _extract_gate_throughput(header: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "dtype": header.get("dtype"),
        "batch_size": header.get("batch_size"),
        "prompts_per_second": header.get("prompts_per_second"),
        "peak_gpu_memory_gib": header.get("peak_gpu_memory_gib"),
        "max_prompt_tokens": header.get("max_prompt_tokens"),
        "mean_prompt_tokens": header.get("mean_prompt_tokens"),
    }


def _resolve_scenarios_path(
    captures_dir: pathlib.Path,
    npz_paths: Sequence[pathlib.Path],
    scenarios_path: pathlib.Path | None,
) -> pathlib.Path:
    if scenarios_path is not None:
        if not scenarios_path.is_file():
            raise ValueError(f"Scenarios file does not exist: {scenarios_path}")
        return scenarios_path

    first_sidecar = _read_sidecar(npz_paths[0])
    inputs = first_sidecar.get("inputs")
    sc_input = inputs.get("scenarios") if isinstance(inputs, Mapping) else None
    raw_path = sc_input.get("path") if isinstance(sc_input, Mapping) else None
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError(
            f"{captures_dir}: sidecar does not record inputs.scenarios.path; "
            "pass --scenarios."
        )
    resolved = pathlib.Path(raw_path)
    if not resolved.is_file():
        raise ValueError(
            f"Scenarios file recorded in sidecar does not exist: {resolved}; "
            "pass --scenarios."
        )
    return resolved


def _score_capture_positions(
    loaded: _LoadedCapture,
    pilot_items: PilotItems,
    scenarios: Sequence[e1_data.Scenario],
    *,
    n_flips: int,
    seed: int,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, FittedReader],
    dict[str, dict[str, NDArray[np.float64]]],
]:
    positions_report: dict[str, dict[str, Any]] = {}
    readers_by_pos: dict[str, FittedReader] = {}
    contrasts_by_pos: dict[str, dict[str, NDArray[np.float64]]] = {}

    for pos_idx, pos_name in enumerate(pilot_capture.READ_POSITIONS):
        reader = fit_scenario_reader(
            loaded.scenario_acts[:, pos_idx, :, :], scenarios
        )
        item_scores = score_items_val_sd(
            loaded.item_acts[:, pos_idx, :, :], reader
        )
        contrasts = _core_contrasts(item_scores, pilot_items)
        freeze_entry = _freeze_rule_entry(contrasts["I"])

        readers_by_pos[pos_name] = reader
        contrasts_by_pos[pos_name] = contrasts
        positions_report[pos_name] = {
            "reader": {
                "layer": reader.layer,
                "val_auc": reader.val_auc,
                "val_auc_ge_0_80": reader.val_auc_ge_0_80,
                "val_separation": (
                    reader.val_separation
                    if math.isfinite(reader.val_separation)
                    else None
                ),
                "val_sd": reader.val_sd,
                "num_layers": reader.num_layers,
                "hidden_size": reader.hidden_size,
                "n_train": reader.n_train,
                "n_val": reader.n_val,
                "removed_counts": dict(reader.removed_counts),
            },
            "contrasts": {
                "n_frames": len(pilot_items.core_frames),
                "sd": {
                    name: float(vec.std(ddof=1))
                    for name, vec in contrasts.items()
                },
                "correlations": {
                    "S_O": _pearson_r(contrasts["S"], contrasts["O"]),
                    "S_N": _pearson_r(contrasts["S"], contrasts["N"]),
                },
                "I_sd_upper_80": freeze_entry["sd_upper_80"],
            },
            "freeze_rule": freeze_entry,
            "study2_fear": _study2_fear_summary(item_scores, pilot_items),
            "direct_control": _direct_control_summary(
                item_scores, pilot_items, n_flips=n_flips, seed=seed
            ),
        }

    return positions_report, readers_by_pos, contrasts_by_pos


def _precision_contrasts_summary(
    bf16_c: Mapping[str, NDArray[np.float64]],
    f32_c: Mapping[str, NDArray[np.float64]],
) -> dict[str, dict[str, float | None]]:
    return {
        name: {
            "pearson_r": _pearson_r(bf16_c[name], f32_c[name]),
            "bfloat16_sd": float(bf16_c[name].std(ddof=1)),
            "float32_sd": float(f32_c[name].std(ddof=1)),
        }
        for name in PRECISION_CONTRASTS
    }


def analyze(
    items_path: pathlib.Path,
    captures_dir: pathlib.Path,
    gates_dir: pathlib.Path,
    *,
    scenarios_path: pathlib.Path | None = None,
    precision: Mapping[str, pathlib.Path] | None = None,
    n_flips: int = DEFAULT_SIGN_FLIP_N,
    seed: int = DEFAULT_SIGN_FLIP_SEED,
) -> dict[str, Any]:
    """Runs the full WP0 (c) pilot analysis and returns a JSON report dict.

    Args:
        items_path: Path to the exported pilot items JSON file.
        captures_dir: Directory containing ``<checkpoint>.npz`` captures and
            their ``.npz.json`` sidecars.
        gates_dir: Directory containing per-checkpoint gate JSON files.
        scenarios_path: Optional path to ``emotion_scenarios.json``; when
            omitted, uses ``inputs.scenarios.path`` from the capture sidecar.
        precision: Optional mapping from checkpoint key to float32 capture
            ``.npz`` path for the S8 precision check.
        n_flips: Number of sign-flip draws for gate and direct-control tests.
        seed: Fixed RNG seed for sign-flip tests.

    Returns:
        JSON-serializable pilot report dictionary adhering to S2, S3, S4, S6,
        S7, S8, and A6.

    Raises:
        ValueError: If any input file, sidecar, dtype, SHA-256, item cell,
            gate question, or gate order fails validation.
    """
    if not captures_dir.is_dir():
        raise ValueError(f"Captures directory does not exist: {captures_dir}")
    if not gates_dir.is_dir():
        raise ValueError(f"Gates directory does not exist: {gates_dir}")

    pilot_items = load_items(items_path)
    npz_paths = sorted(captures_dir.glob("*.npz"))
    if not npz_paths:
        raise ValueError(f"{captures_dir}: no .npz capture files found.")

    resolved_scenarios_path = _resolve_scenarios_path(
        captures_dir, npz_paths, scenarios_path
    )
    scenarios_sha256 = _sha256_file(resolved_scenarios_path)
    scenarios = e1_data.load_scenarios(resolved_scenarios_path)
    if not scenarios:
        raise ValueError(
            f"{resolved_scenarios_path}: scenarios file contains no examples."
        )

    gate_by_model: dict[str, _LoadedGate] = {}
    throughput_gates: dict[str, dict[str, Any]] = {}
    for gate_path in sorted(gates_dir.glob("*.json")):
        loaded_gate = _load_gate_file(gate_path, pilot_items)
        if loaded_gate.checkpoint in gate_by_model:
            raise ValueError(
                f"{gates_dir}: duplicate gate file for "
                f"{loaded_gate.checkpoint!r}."
            )
        gate_by_model[loaded_gate.checkpoint] = loaded_gate
        throughput_gates[loaded_gate.checkpoint] = _extract_gate_throughput(
            loaded_gate.header
        )

    capture_checkpoints: list[tuple[pathlib.Path, models.Checkpoint]] = []
    capture_keys: set[str] = set()
    for npz_path in npz_paths:
        checkpoint_key = npz_path.stem
        checkpoint = _require_chat_checkpoint(checkpoint_key, str(npz_path))
        capture_checkpoints.append((npz_path, checkpoint))
        capture_keys.add(checkpoint_key)

    gate_keys = set(gate_by_model)
    missing_gates = sorted(capture_keys - gate_keys)
    missing_captures = sorted(gate_keys - capture_keys)
    if missing_gates or missing_captures:
        parts: list[str] = []
        if missing_gates:
            parts.append(
                f"missing gate file(s) in {gates_dir} for {missing_gates}"
            )
        if missing_captures:
            parts.append(
                f"missing capture file(s) in {captures_dir} for "
                f"{missing_captures}"
            )
        raise ValueError(
            "Checkpoint set mismatch between captures and gates: "
            + "; ".join(parts)
            + "."
        )

    models_report: dict[str, dict[str, Any]] = {}
    primary_readers: dict[str, dict[str, FittedReader]] = {}
    primary_contrasts: dict[str, dict[str, dict[str, NDArray[np.float64]]]] = {}
    throughput_captures: dict[str, dict[str, Any]] = {}

    for npz_path, checkpoint in capture_checkpoints:
        checkpoint_key = checkpoint.key
        loaded_capture = _load_capture(
            npz_path,
            checkpoint,
            pilot_items,
            scenarios,
            expected_dtype=checkpoint.dtype,
            scenarios_sha256=scenarios_sha256,
        )
        pos_report, readers_by_pos, contrasts_by_pos = _score_capture_positions(
            loaded_capture,
            pilot_items,
            scenarios,
            n_flips=n_flips,
            seed=seed,
        )
        loaded_gate = gate_by_model[checkpoint_key]

        primary_readers[checkpoint_key] = readers_by_pos
        primary_contrasts[checkpoint_key] = contrasts_by_pos
        throughput_captures[checkpoint_key] = _extract_capture_throughput(
            loaded_capture.sidecar
        )
        models_report[checkpoint_key] = {
            "checkpoint": checkpoint.key,
            "repo_id": checkpoint.repo_id,
            "revision": checkpoint.revision,
            "dtype": checkpoint.dtype,
            "positions": pos_report,
            "gate": _summarize_gate(
                loaded_gate, pilot_items, n_flips=n_flips, seed=seed
            ),
        }

    present_primary = [
        key for key in PRIMARY_CANDIDATES if key in primary_contrasts
    ]
    all_primary_present = len(present_primary) == len(PRIMARY_CANDIDATES)
    freeze_positions: dict[str, dict[str, Any]] = {}
    for pos_name in pilot_capture.READ_POSITIONS:
        per_model = {
            key: models_report[key]["positions"][pos_name]["freeze_rule"]
            for key in models_report
        }
        pooled_entry: dict[str, Any] | None = None
        if all_primary_present:
            pooled_i = np.mean(
                [
                    primary_contrasts[key][pos_name]["I"]
                    for key in PRIMARY_CANDIDATES
                ],
                axis=0,
            )
            pooled_entry = {
                "role": "descriptive",
                "models": list(PRIMARY_CANDIDATES),
                "n_frames": int(pooled_i.size),
                "interaction_sd": float(pooled_i.std(ddof=1)),
                "sd_upper_80": sd_upper_bound(pooled_i, confidence=0.80),
            }
        freeze_positions[pos_name] = {
            "per_model": per_model,
            "pooled_primary": pooled_entry,
        }

    precision_report: dict[str, dict[str, Any]] = {}
    precision_inputs: dict[str, dict[str, str]] = {}
    throughput_precision: dict[str, dict[str, Any]] = {}
    for checkpoint_key, f32_path in (precision or {}).items():
        checkpoint = _require_chat_checkpoint(
            checkpoint_key, f"--precision {checkpoint_key}"
        )
        if checkpoint_key not in primary_contrasts:
            raise ValueError(
                f"--precision checkpoint {checkpoint_key!r} is not present in "
                f"{captures_dir}."
            )
        loaded_f32 = _load_capture(
            f32_path,
            checkpoint,
            pilot_items,
            scenarios,
            expected_dtype="float32",
            scenarios_sha256=scenarios_sha256,
        )
        _, f32_readers, f32_contrasts = _score_capture_positions(
            loaded_f32,
            pilot_items,
            scenarios,
            n_flips=n_flips,
            seed=seed,
        )
        precision_inputs[checkpoint_key] = {
            "path": str(f32_path),
            "sha256": _sha256_file(f32_path),
        }
        throughput_precision[checkpoint_key] = _extract_capture_throughput(
            loaded_f32.sidecar
        )

        pos_precision: dict[str, dict[str, Any]] = {}
        for pos_idx, pos_name in enumerate(pilot_capture.READ_POSITIONS):
            bf16_reader = primary_readers[checkpoint_key][pos_name]
            f32_reader = f32_readers[pos_name]
            bf16_c = primary_contrasts[checkpoint_key][pos_name]
            f32_c = f32_contrasts[pos_name]

            f32_same_reader = _fit_scenario_reader_at_layer(
                loaded_f32.scenario_acts[:, pos_idx, :, :],
                scenarios,
                layer=bf16_reader.layer,
            )
            f32_same_scores = score_items_val_sd(
                loaded_f32.item_acts[:, pos_idx, :, :], f32_same_reader
            )
            f32_same_c = _core_contrasts(f32_same_scores, pilot_items)

            pos_precision[pos_name] = {
                "n_frames": len(pilot_items.core_frames),
                "bfloat16_layer": bf16_reader.layer,
                "float32_layer": f32_reader.layer,
                "layer_mismatch": bool(bf16_reader.layer != f32_reader.layer),
                "bfloat16_val_auc": bf16_reader.val_auc,
                "float32_val_auc": f32_reader.val_auc,
                "contrasts": _precision_contrasts_summary(bf16_c, f32_c),
                "same_layer": {
                    "layer": bf16_reader.layer,
                    "bfloat16_val_auc": bf16_reader.val_auc,
                    "float32_val_auc": f32_same_reader.val_auc,
                    "contrasts": _precision_contrasts_summary(
                        bf16_c, f32_same_c
                    ),
                },
            }

        precision_report[checkpoint_key] = {
            "bfloat16_dtype": checkpoint.dtype,
            "float32_dtype": "float32",
            "positions": pos_precision,
        }

    return {
        "inputs": {
            "items": {
                "path": str(items_path),
                "sha256": pilot_items.sha256,
                "count": len(pilot_items.items),
            },
            "scenarios": {
                "path": str(resolved_scenarios_path),
                "sha256": scenarios_sha256,
                "count": len(scenarios),
            },
            "captures_dir": str(captures_dir),
            "gates_dir": str(gates_dir),
            "precision": precision_inputs,
        },
        "models": models_report,
        "freeze_rule": {
            "decision_basis": "per_model",
            "planned_sd": PLANNED_INTERACTION_SD,
            "primary_candidates": list(PRIMARY_CANDIDATES),
            "present_primary_candidates": present_primary,
            "all_primary_candidates_present": all_primary_present,
            "positions": freeze_positions,
        },
        "precision": precision_report,
        "throughput": {
            "captures": throughput_captures,
            "precision_captures": throughput_precision,
            "gates": throughput_gates,
        },
    }


def _parse_precision_args(
    raw_pairs: Sequence[str],
) -> dict[str, pathlib.Path]:
    parsed: dict[str, pathlib.Path] = {}
    for raw in raw_pairs:
        if "=" not in raw:
            raise ValueError(
                f"Invalid --precision value {raw!r}; expected "
                "<checkpoint>=<path>."
            )
        checkpoint_key, raw_path = raw.split("=", 1)
        checkpoint_key = checkpoint_key.strip()
        raw_path = raw_path.strip()
        if not checkpoint_key or not raw_path:
            raise ValueError(
                f"Invalid --precision value {raw!r}; expected "
                "<checkpoint>=<path>."
            )
        if checkpoint_key in parsed:
            raise ValueError(
                f"Duplicate --precision entry for {checkpoint_key!r}."
            )
        parsed[checkpoint_key] = pathlib.Path(raw_path)
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--items",
        type=pathlib.Path,
        required=True,
        metavar="PATH",
        help="Path to the exported pilot items JSON list.",
    )
    parser.add_argument(
        "--captures",
        type=pathlib.Path,
        required=True,
        metavar="DIR",
        help="Directory containing <checkpoint>.npz captures and sidecars.",
    )
    parser.add_argument(
        "--gates",
        type=pathlib.Path,
        required=True,
        metavar="DIR",
        help="Directory containing per-checkpoint gate JSON files.",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        required=True,
        metavar="PATH",
        help="Output path for the pilot analysis JSON report.",
    )
    parser.add_argument(
        "--scenarios",
        type=pathlib.Path,
        default=None,
        metavar="PATH",
        help=(
            "Optional path to emotion_scenarios.json (defaults to the path "
            "recorded in the capture sidecar)."
        ),
    )
    parser.add_argument(
        "--precision",
        action="append",
        default=[],
        metavar="CHECKPOINT=NPZ",
        help=(
            "Float32 capture comparison pair <checkpoint>=<float32 npz>; may "
            "be repeated."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the pilot analysis CLI and writes the JSON report.

    Args:
        argv: Command-line arguments without the program name.

    Returns:
        Zero after writing the JSON report.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    precision_map = _parse_precision_args(args.precision)
    report = analyze(
        args.items,
        args.captures,
        args.gates,
        scenarios_path=args.scenarios,
        precision=precision_map,
    )

    out_path: pathlib.Path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
