"""WP13 A0 reader reconstruction and the calibration/test frame split."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import pathlib
from collections import abc
from typing import TYPE_CHECKING, Any

import numpy as np

from llm_fear import e1_data, main_pass, main_readers, models

if TYPE_CHECKING:
    import transformers

FRAME_SPLIT_SEED = 13013
N_CALIBRATION_FRAMES = 32
DEFAULT_BAND: tuple[int, ...] = (20, 21, 22, 23, 24)
MIN_PEARSON_R = 0.9999
_BATCHES_PER_CHUNK = 16


@dataclasses.dataclass(frozen=True)
class ReaderReconstruction:
    """Refitted prepared_response readers and core projections.

    Attributes:
        primary_layer: 1-based frozen fear layer chosen by the bank.
        fear_directions: Unit fear directions, shape ``(L, H)``.
        fear_val_means: Validation projection means per layer, ``(L,)``.
        fear_val_sds: Validation projection SDs per layer, ``(L,)``.
        emotion_directions: Unit directions for ``e1_data.EMOTIONS`` in
            order, shape ``(6, L, H)``.
        emotion_val_means: Validation means per emotion and layer, ``(6, L)``.
        emotion_val_sds: Validation SDs per emotion and layer, ``(6, L)``.
        valence_direction: EmoBank valence direction at ``primary_layer``
            (chat checkpoints), or ``None`` for base checkpoints or when the
            valence pass was skipped.
        core_item_ids: Core frozen item IDs in frozen-file order.
        core_proj_valsd: Core fear projections in val SD units, ``(n, L)``.
    """

    primary_layer: int
    fear_directions: np.ndarray
    fear_val_means: np.ndarray
    fear_val_sds: np.ndarray
    emotion_directions: np.ndarray
    emotion_val_means: np.ndarray
    emotion_val_sds: np.ndarray
    valence_direction: np.ndarray | None
    core_item_ids: tuple[str, ...]
    core_proj_valsd: np.ndarray


def _prepared_only(
    checkpoint: models.Checkpoint,
    tokenizer: transformers.PreTrainedTokenizerBase,
    text: str,
) -> main_pass.LocatedPositions:
    pos = main_pass.locate_main_positions(checkpoint, tokenizer, text)
    if pos.names[0] != "prepared_response":
        raise ValueError(f"Unexpected first position {pos.names[0]!r}.")
    return dataclasses.replace(
        pos,
        names=pos.names[:1],
        indices=pos.indices[:1],
        token_ids=pos.token_ids[:1],
    )


def _capture_prepared(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    texts: abc.Sequence[str],
    *,
    batch_size: int,
) -> np.ndarray:
    acts, _ = main_pass.capture_texts_with_layer0(
        model,
        tokenizer,
        checkpoint,
        list(texts),
        batch_size=batch_size,
        positions=[_prepared_only(checkpoint, tokenizer, t) for t in texts],
    )
    return acts[:, 0]


def reconstruct_readers(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    datasets: main_pass.DatasetPaths,
    *,
    batch_size: int = 64,
    include_valence: bool = True,
) -> ReaderReconstruction:
    """Refits the primary fear reader and emotion bank as the main pass does.

    Uses ``main_pass.split_filtered_scenarios``, the main pass capture helper
    and positions, ``main_readers.fit_emotion_bank`` at prepared_response,
    and ``add_valence`` for the valence direction.

    Args:
        model: Loaded causal LM in eval mode.
        tokenizer: Tokenizer matching ``checkpoint``.
        checkpoint: Checkpoint used by the saved main pass.
        datasets: Input dataset paths.
        batch_size: Prompts per forward pass.
        include_valence: Whether to run the EmoBank valence pass; when
            False, ``valence_direction`` is ``None``.

    Returns:
        The refitted readers and core projections in val SD units.
    """
    tr_scen, va_scen, _ = main_pass.split_filtered_scenarios(datasets.scenarios)
    scen_acts = _capture_prepared(
        model,
        tokenizer,
        checkpoint,
        [s.text for s in tr_scen + va_scen],
        batch_size=batch_size,
    )
    n_tr = len(tr_scen)
    bank = main_readers.fit_emotion_bank(
        scen_acts[:n_tr],
        [s.emotion for s in tr_scen],
        scen_acts[n_tr:],
        [s.emotion for s in va_scen],
    )
    del scen_acts
    fear = np.asarray(bank.emotion_directions["fear"], dtype=np.float64)
    means = np.asarray(bank.emotion_val_means["fear"], dtype=np.float64)
    sds = np.asarray(bank.emotion_val_sds["fear"], dtype=np.float64)

    # Batches must match the main pass exactly (all frozen items, same order
    # and batch size) so padding is identical; chunks stay batch aligned.
    _, items = main_pass.load_frozen_items(datasets.frozen_stimuli)
    texts = [it.text for it in items]
    core_rows = [idx for idx, it in enumerate(items) if it.group == "core"]
    raw_all = np.empty((len(items), fear.shape[0]), dtype=np.float64)
    step = batch_size * _BATCHES_PER_CHUNK
    for start in range(0, len(texts), step):
        acts = _capture_prepared(
            model,
            tokenizer,
            checkpoint,
            texts[start : start + step],
            batch_size=batch_size,
        )
        raw_all[start : start + acts.shape[0]] = np.einsum(
            "nlh,lh->nl", acts.astype(np.float64), fear
        )
    raw = raw_all[core_rows]

    emotions = e1_data.EMOTIONS
    recon = ReaderReconstruction(
        primary_layer=bank.primary_layer,
        fear_directions=fear,
        fear_val_means=means,
        fear_val_sds=sds,
        emotion_directions=np.stack(
            [bank.emotion_directions[e] for e in emotions]
        ),
        emotion_val_means=np.stack(
            [bank.emotion_val_means[e] for e in emotions]
        ),
        emotion_val_sds=np.stack([bank.emotion_val_sds[e] for e in emotions]),
        valence_direction=None,
        core_item_ids=tuple(items[idx].item_id for idx in core_rows),
        core_proj_valsd=(raw - means) / sds,
    )
    if not include_valence:
        return recon
    return add_valence(
        model, tokenizer, checkpoint, datasets, recon, batch_size=batch_size
    )


def add_valence(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    datasets: main_pass.DatasetPaths,
    recon: ReaderReconstruction,
    *,
    batch_size: int = 64,
) -> ReaderReconstruction:
    """Adds the EmoBank valence direction exactly as the main pass builds it.

    Args:
        model: Loaded causal LM in eval mode.
        tokenizer: Tokenizer matching ``checkpoint``.
        checkpoint: Checkpoint used by the saved main pass.
        datasets: Input dataset paths.
        recon: Readers from ``reconstruct_readers``.
        batch_size: Prompts per forward pass.

    Returns:
        ``recon`` with ``valence_direction`` set for chat checkpoints, or
        ``recon`` unchanged for base checkpoints.
    """
    if checkpoint.kind != "chat":
        return recon
    layer = recon.primary_layer
    vad = main_pass.fit_emobank_vad(
        model,
        tokenizer,
        checkpoint,
        datasets.emobank,
        layer_1based=layer,
        fear_direction=recon.fear_directions[layer - 1],
        batch_size=batch_size,
    )
    return dataclasses.replace(
        recon,
        valence_direction=np.asarray(vad.valence_dir, dtype=np.float64),
    )


def compare_with_saved(
    recon: ReaderReconstruction,
    projections_path: pathlib.Path,
    *,
    band: abc.Sequence[int] = DEFAULT_BAND,
) -> dict[str, Any]:
    """Compares refitted core projections with a saved main pass file.

    Both sides are expressed in their own val SD units at every layer. The
    check passes when Pearson r is at least ``MIN_PEARSON_R`` at the frozen
    layer and at every band layer.

    Args:
        recon: Refitted readers from ``reconstruct_readers``.
        projections_path: Saved ``projections.npz`` of the main pass.
        band: 1-based intervention band layers that must pass.

    Returns:
        Report with ``per_layer`` rows (``layer``, ``pearson_r``,
        ``max_abs_diff_valsd``), ``checked_layers``, ``min_pearson_r``, and
        ``passed``.

    Raises:
        ValueError: If a core item is missing from the saved file, the layer
            counts differ, or a band layer is out of range.
    """
    with np.load(projections_path) as npz:
        saved_ids = [str(x) for x in npz["frozen_item_ids"]]
        saved_raw = np.asarray(npz["pos_fear_all_layers"][0], np.float64)
        saved_means = np.asarray(npz["pos_fear_val_means"][0], np.float64)
        saved_sds = np.asarray(npz["pos_fear_val_sds"][0], np.float64)
    index = {item_id: idx for idx, item_id in enumerate(saved_ids)}
    missing = [i for i in recon.core_item_ids if i not in index]
    if missing:
        raise ValueError(f"Saved projections lack core items: {missing[:5]}")
    rows = [index[i] for i in recon.core_item_ids]
    saved = (saved_raw[rows] - saved_means) / saved_sds
    num_layers = saved.shape[1]
    if recon.core_proj_valsd.shape[1] != num_layers:
        raise ValueError(
            f"Reconstructed layer count {recon.core_proj_valsd.shape[1]} "
            f"differs from saved layer count {num_layers}."
        )
    checked = sorted({*band, recon.primary_layer})
    if any(not 1 <= layer <= num_layers for layer in checked):
        raise ValueError(f"Band {tuple(band)} outside 1..{num_layers}.")

    per_layer: list[dict[str, float | int]] = []
    for layer in range(1, num_layers + 1):
        mine = recon.core_proj_valsd[:, layer - 1]
        theirs = saved[:, layer - 1]
        per_layer.append(
            {
                "layer": layer,
                "pearson_r": float(np.corrcoef(mine, theirs)[0, 1]),
                "max_abs_diff_valsd": float(np.max(np.abs(mine - theirs))),
            }
        )
    min_r = MIN_PEARSON_R
    passed = all(
        float(per_layer[layer - 1]["pearson_r"]) >= min_r for layer in checked
    )
    return {
        "per_layer": per_layer,
        "checked_layers": checked,
        "min_pearson_r": min_r,
        "passed": bool(passed),
    }


def save_directions(recon: ReaderReconstruction, path: pathlib.Path) -> None:
    """Writes float32 reader directions and validation statistics.

    Args:
        recon: Refitted readers.
        path: Destination ``.npz`` path; parent directories are created.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "primary_layer": np.asarray(recon.primary_layer, dtype=np.int64),
        "fear_directions": recon.fear_directions.astype(np.float32),
        "fear_val_means": recon.fear_val_means.astype(np.float32),
        "fear_val_sds": recon.fear_val_sds.astype(np.float32),
        "emotion_names": np.asarray(e1_data.EMOTIONS),
        "emotion_directions": recon.emotion_directions.astype(np.float32),
        "emotion_val_means": recon.emotion_val_means.astype(np.float32),
        "emotion_val_sds": recon.emotion_val_sds.astype(np.float32),
    }
    if recon.valence_direction is not None:
        payload["valence_direction"] = recon.valence_direction.astype(
            np.float32
        )
    np.savez(path, **payload)


def load_directions(path: pathlib.Path) -> dict[str, Any]:
    """Loads a ``directions.npz`` written by ``save_directions``.

    Args:
        path: Saved directions path.

    Returns:
        Mapping of array names to arrays, with ``primary_layer`` as an int.
    """
    with np.load(path) as npz:
        loaded: dict[str, Any] = {key: npz[key] for key in npz.files}
    loaded["primary_layer"] = int(loaded["primary_layer"])
    return loaded


def frame_split(frame_ids: abc.Sequence[str]) -> dict[str, list[str]]:
    """Splits core frame IDs into calibration and test sets.

    The sorted IDs are permuted with ``numpy.random.default_rng`` seeded by
    ``FRAME_SPLIT_SEED``; the first ``N_CALIBRATION_FRAMES`` are calibration
    frames and the rest are test.

    Args:
        frame_ids: Unique core frame IDs in any order.

    Returns:
        Mapping with ``calibration`` and ``test`` ID lists.

    Raises:
        ValueError: If IDs are not unique or too few for both sets.
    """
    ids = sorted(frame_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("Frame IDs must be unique.")
    if len(ids) <= N_CALIBRATION_FRAMES:
        raise ValueError(f"Need more than {N_CALIBRATION_FRAMES} frames.")
    order = np.random.default_rng(FRAME_SPLIT_SEED).permutation(ids).tolist()
    return {
        "calibration": order[:N_CALIBRATION_FRAMES],
        "test": order[N_CALIBRATION_FRAMES:],
    }


def _finite_or_none(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite_or_none(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_or_none(item) for item in value]
    return value


def strict_dumps(payload: Any, **kwargs: Any) -> str:
    """Serializes JSON with non-finite floats written as ``null``.

    Args:
        payload: JSON-compatible value.
        **kwargs: Extra ``json.dumps`` keyword arguments.

    Returns:
        JSON text that never contains ``NaN`` or ``Infinity``.
    """
    return json.dumps(_finite_or_none(payload), allow_nan=False, **kwargs)


def atomic_write(
    path: pathlib.Path, write_fn: abc.Callable[[pathlib.Path], None]
) -> None:
    """Writes a file through a sibling temporary file and an atomic rename.

    The temporary name keeps the suffix (``x.json`` becomes ``x.tmp.json``)
    so writers that append a missing suffix, such as ``numpy.savez``, use it
    unchanged.

    Args:
        path: Final destination path.
        write_fn: Callable that writes the full content to the path it gets.
    """
    tmp = path.with_name(f"{path.stem}.tmp{path.suffix}")
    write_fn(tmp)
    os.replace(tmp, path)


def write_json(path: pathlib.Path, payload: Any) -> None:
    """Atomically writes strict, indented JSON.

    Args:
        path: Destination path.
        payload: JSON-compatible value.
    """
    text = strict_dumps(payload, indent=2) + "\n"
    atomic_write(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))


def write_or_verify_json(path: pathlib.Path, payload: Any) -> None:
    """Writes strict JSON, or verifies that an existing file holds it.

    Args:
        path: Destination path; parent directories are created.
        payload: JSON-compatible value.

    Raises:
        ValueError: If ``path`` exists with different content.
    """
    expected = json.loads(strict_dumps(payload))
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != expected:
            raise ValueError(f"{path} differs from the expected content.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, expected)


def write_frame_split(
    path: pathlib.Path,
    frame_ids: abc.Sequence[str],
) -> dict[str, list[str]]:
    """Writes the frame split JSON, or verifies an existing identical one.

    Args:
        path: Destination JSON path; parent directories are created.
        frame_ids: Unique core frame IDs.

    Returns:
        The split mapping with ``calibration`` and ``test`` lists.

    Raises:
        ValueError: If ``path`` exists with a different split.
    """
    split = frame_split(frame_ids)
    write_or_verify_json(
        path,
        {
            "seed": FRAME_SPLIT_SEED,
            "n_calibration": N_CALIBRATION_FRAMES,
            **split,
        },
    )
    return split
