"""WP16 exploratory checks on the Stage 1 setup (post hoc, not registered).

Three readout-level checks on the 120 Stage 1 test frames and the WP15 B3a
identification contexts, all reported as exploratory functional measures:

(a) Directional ablation (Arditi et al. 2024 style) of the unit fear
    direction from every residual-stream write (embeddings, attention and MLP
    outputs) at every layer and token position, against seeded random unit
    directions under the same ablation.
(b) Dose: the ratio of the Stage 1 steering vector norm to the mean
    residual-stream norm in the steering band, and a readout-only sweep of
    ``k``.
(c) Identification-test controls: no-injection and random-direction injection
    trials at the registered strength, giving false-positive rates, chance
    level, and answer bias.

The ``export-inputs`` subcommand copies only the fear keys of a Stage 1
directory (so the GPU runtime needs a few MB), and ``run`` writes
``summary.json``, ``readouts.npz``, ``b3a.npz``, and per-stage files under
``data/wp16/<model>/`` with stage-level resume.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import pathlib
import time
from collections import abc
from typing import TYPE_CHECKING, Any

import numpy as np

from llm_fear import (
    interventions,
    loading,
    main_pass,
    models,
    prompts,
    stimuli,
    wp13_analysis,
    wp13_pilot,
    wp13_readers,
    wp13_readout,
    wp13_stage1,
    wp15_runner,
    wp15_stimuli,
)

if TYPE_CHECKING:
    import torch
    import transformers

SEED_SPAWN_PREFIX = 16
ABLATION_RANDOM_STREAM = "wp16_ablation_random"
B3A_RANDOM_STREAM = "wp16_b3a_random"
DEFAULT_N_RANDOM = 20
DEFAULT_DOSE_KS: tuple[float, ...] = (
    -3.0,
    -2.0,
    -1.0,
    -0.5,
    0.5,
    1.0,
    2.0,
    3.0,
)
DEFAULT_OUT_ROOT = pathlib.Path("data/wp16")
ABSTAIN_OPTION = "Nothing"
_SUPPORTED_MODEL_TYPES = frozenset(("qwen3", "qwen2", "llama"))
_CELLS = wp13_readout.READOUT_CELLS
_NORM_KINDS: tuple[str, ...] = ("last", "all_but_first")


def seeded_unit_directions(n: int, hidden: int, stream: str) -> np.ndarray:
    """Draws ``n`` isotropic unit directions from a named WP16 seed stream.

    The seed comes from ``wp13_readers.derive_named_seed`` with the Stage 1
    root seed and ``SEED_SPAWN_PREFIX``, so each stream is reproducible and
    independent of the Stage 1 streams.

    Args:
        n: Number of directions.
        hidden: Hidden size.
        stream: Stable stream name, e.g. ``ABLATION_RANDOM_STREAM``.

    Returns:
        Float64 array of shape ``(n, hidden)`` with unit-norm rows.
    """
    seed = wp13_readers.derive_named_seed(
        wp13_stage1.ROOT_SEED, SEED_SPAWN_PREFIX, stream
    )
    return interventions.norm_matched_random_directions(n, hidden, seed=seed)


def _edit_first(output: Any, edit: abc.Callable[[Any], Any]) -> Any:
    if isinstance(output, tuple):
        return (edit(output[0]), *output[1:])
    return edit(output)


@contextlib.contextmanager
def directional_ablation(
    model: transformers.PreTrainedModel, direction: np.ndarray
) -> abc.Iterator[None]:
    """Projects a unit direction out of every residual-stream write.

    Hooks the token-embedding output and the attention and MLP outputs of
    every decoder layer, at every token position, so that no residual-stream
    activation (layer inputs, mid-layer sums, and layer outputs) keeps a
    component along ``direction``. This is the directional ablation of
    Arditi et al. (2024) for pre-norm decoders whose sublayer outputs are added
    to the residual stream unnormalized.

    Args:
        model: Loaded causal LM of a supported architecture.
        direction: Vector of shape ``(hidden,)``; normalized internally.

    Yields:
        None while the hooks are registered; every hook is removed on exit.

    Raises:
        ValueError: If the architecture is unsupported, or ``direction`` has
            the wrong shape or a zero or non-finite norm.
    """
    import torch

    model_type = getattr(model.config, "model_type", None)
    if model_type not in _SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"Directional ablation supports {sorted(_SUPPORTED_MODEL_TYPES)}, "
            f"got {model_type!r}."
        )
    hidden = int(model.config.hidden_size)
    vec = np.asarray(direction, dtype=np.float64)
    if vec.shape != (hidden,):
        raise ValueError(
            f"direction has shape {vec.shape}, expected ({hidden},)."
        )
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm):
        raise ValueError("direction has a non-finite norm.")
    if norm == 0.0:
        raise ValueError("direction has zero norm.")
    unit_cpu = torch.tensor(vec / norm, dtype=torch.float32)
    cache: dict[torch.device, torch.Tensor] = {}

    def ablate(hidden_states: torch.Tensor) -> torch.Tensor:
        device = hidden_states.device
        if device not in cache:
            cache[device] = unit_cpu.to(device)
        unit = cache[device]
        h32 = hidden_states.to(torch.float32)
        proj = h32 @ unit
        return (h32 - proj[..., None] * unit).to(hidden_states.dtype)

    def hook(_mod: Any, _inputs: Any, output: Any) -> Any:
        return _edit_first(output, ablate)

    _, layers_module = main_pass.get_backbone_and_layers(model)
    modules = [model.get_input_embeddings()]
    for layer in layers_module:
        modules += [layer.self_attn, layer.mlp]
    with contextlib.ExitStack() as stack:
        for module in modules:
            stack.callback(module.register_forward_hook(hook).remove)
        yield


def residual_norms(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    messages: abc.Sequence[str],
    *,
    layers: abc.Sequence[int],
    batch_size: int,
) -> dict[str, dict[int, float]]:
    """Mean L2 norm of decoder-layer outputs on rendered prompts.

    Args:
        model: Loaded causal LM in eval mode.
        tokenizer: Tokenizer matching ``checkpoint``.
        checkpoint: Checkpoint that determines prompt rendering.
        messages: User messages.
        layers: 1-based decoder layers (outputs, before the final norm).
        batch_size: Prompts per left-padded forward pass.

    Returns:
        ``{"last": {layer: mean}, "all_but_first": {layer: mean}}``: the mean
        norm at the final prompt position (where Stage 1 adds its steering
        vector), and the token-pooled mean over every prompt token except the
        first.
    """
    import torch

    device = loading.input_device(model)
    sums = {kind: dict.fromkeys(layers, 0.0) for kind in _NORM_KINDS}
    counts = dict.fromkeys(_NORM_KINDS, 0)
    with torch.inference_mode():
        for offset in range(0, len(messages), batch_size):
            encoded = prompts.encode_batch(
                checkpoint, tokenizer, messages[offset : offset + batch_size]
            )
            mask = encoded["attention_mask"].bool()
            out = model(
                input_ids=encoded["input_ids"].to(device),
                attention_mask=encoded["attention_mask"].to(device),
                position_ids=wp13_readout._position_ids(
                    encoded["attention_mask"]
                ).to(device),
                use_cache=False,
                output_hidden_states=True,
                logits_to_keep=1,
            )
            later = mask & (mask.long().cumsum(dim=-1) > 1)
            counts["last"] += int(mask.shape[0])
            counts["all_but_first"] += int(later.sum())
            for layer in layers:
                norms = torch.linalg.vector_norm(
                    out.hidden_states[layer].to(torch.float32), dim=-1
                ).cpu()
                sums["last"][layer] += float(norms[:, -1].double().sum())
                sums["all_but_first"][layer] += float(
                    norms[later].double().sum()
                )
    return {
        kind: {layer: sums[kind][layer] / counts[kind] for layer in layers}
        for kind in _NORM_KINDS
    }


def steering_norm_ratios(
    directions: np.ndarray,
    val_sds: np.ndarray,
    *,
    band: abc.Sequence[int],
    k: float,
    mean_norms: abc.Mapping[int, float],
) -> dict[int, float]:
    """Ratio of ``||k * val_sd[l] * w[l]||`` to the mean residual norm.

    Args:
        directions: Per-layer directions ``(L, H)``; row ``l - 1`` is layer
            ``l``.
        val_sds: Per-layer validation SDs ``(L,)``.
        band: 1-based steered layers.
        k: Steering level in validation SD units.
        mean_norms: Mean residual-stream norm per band layer.

    Returns:
        Mapping from each band layer to the norm ratio.
    """
    dirs = np.asarray(directions, dtype=np.float64)
    sds = np.asarray(val_sds, dtype=np.float64)
    return {
        layer: float(
            abs(k)
            * sds[layer - 1]
            * np.linalg.norm(dirs[layer - 1])
            / mean_norms[layer]
        )
        for layer in band
    }


def grid_measures(readouts: np.ndarray, n_frames: int) -> dict[str, Any]:
    """Cell means, interaction, and four-cell mean of forced-choice readouts.

    Readouts are averaged over orders per item, as in the Stage 1 analysis,
    and the interaction is that analysis's ``(SD - SP) - (OD - OP)``.

    Args:
        readouts: Array ``(n_frames * 4, n_orders)`` in frame-major
            ``READOUT_CELLS`` order.
        n_frames: Number of frames.

    Returns:
        ``{"cells": {cell: mean}, "interaction": mean, "four_cell": mean}``.
    """
    grid = wp13_pilot.cell_grid(np.asarray(readouts), n_frames).mean(axis=2)
    return {
        "cells": {
            cell: float(grid[:, idx].mean()) for idx, cell in enumerate(_CELLS)
        },
        "interaction": float(wp13_analysis._interaction(grid).mean()),
        "four_cell": float(grid.mean()),
    }


def grid_effects(
    base: np.ndarray, cond: np.ndarray, n_frames: int
) -> dict[str, Any]:
    """Condition minus baseline for every ``grid_measures`` value.

    Args:
        base: Baseline readouts ``(n_frames * 4, n_orders)``.
        cond: Condition readouts of the same shape.
        n_frames: Number of frames.

    Returns:
        Same structure as ``grid_measures`` holding ``cond - base``.
    """
    b = grid_measures(base, n_frames)
    c = grid_measures(cond, n_frames)
    return {
        "cells": {cell: c["cells"][cell] - b["cells"][cell] for cell in _CELLS},
        "interaction": c["interaction"] - b["interaction"],
        "four_cell": c["four_cell"] - b["four_cell"],
    }


def random_comparison(
    fear: float, randoms: abc.Sequence[float], *, center: float = 0.0
) -> dict[str, Any]:
    """Places a fear-direction value in its random-direction distribution.

    Args:
        fear: Value for the fear direction.
        randoms: Values for the random directions.
        center: Reference value the rank p measures distance from: ``0`` for
            changes against the baseline, the baseline value itself for a
            level such as gate accuracy.

    Returns:
        Fear value, random mean, SD (ddof 1), min, max, count, ``z`` (or
        ``None`` for zero SD), ``center``, and the two-sided rank p
        ``(1 + #{|random - center| >= |fear - center|}) / (n + 1)``.
    """
    arr = np.asarray(randoms, dtype=np.float64)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    distance = abs(float(fear) - center)
    return {
        "fear": float(fear),
        "n_random": int(arr.size),
        "random_mean": mean,
        "random_sd": sd,
        "random_min": float(arr.min()),
        "random_max": float(arr.max()),
        "z": (float(fear) - mean) / sd if sd > 0.0 else None,
        "center": float(center),
        "p_rank_two_sided": float(
            (1 + np.sum(np.abs(arr - center) >= distance)) / (arr.size + 1)
        ),
    }


def _target_rates(
    summary: abc.Mapping[str, Any], target: str, options: abc.Sequence[str]
) -> dict[str, Any]:
    rates = summary[target]["choice_rate"]
    return {
        "fear_rate": float(rates["Fear"]),
        "any_emotion_rate": float(
            sum(rates[opt] for opt in options if opt != ABSTAIN_OPTION)
        ),
        "choice_rate": {opt: float(rates[opt]) for opt in options},
        "mean_prob": {
            opt: float(summary[target]["mean_prob"][opt]) for opt in options
        },
    }


def identification_summary(
    results: abc.Mapping[str, abc.Mapping[str, Any]],
    options: abc.Sequence[str],
) -> dict[str, Any]:
    """False-positive rates, chance level, and answer bias for B3a trials.

    Args:
        results: ``run_b3a_condition`` summaries keyed by condition name:
            ``baseline`` (no injection), optional ``fear``, and ``randomNN``.
        options: Option labels, including ``ABSTAIN_OPTION``.

    Returns:
        Chance levels, no-injection rates and order bias (first order minus
        second order choice rate per option), random-injection rate
        summaries, and the fear-injection rates set against the random ones.
    """
    targets = wp15_stimuli.B3A_TARGETS
    n_emotions = sum(1 for opt in options if opt != ABSTAIN_OPTION)
    base = results["baseline"]
    first, second = list(base["per_order"])[:2]
    no_injection: dict[str, Any] = {
        target: _target_rates(base, target, options) for target in targets
    }
    no_injection["order_bias"] = {
        target: {
            opt: float(
                base["per_order"][first][target]["choice_rate"][opt]
                - base["per_order"][second][target]["choice_rate"][opt]
            )
            for opt in options
        }
        for target in targets
    }
    no_injection["order_bias_definition"] = f"{first} minus {second}"

    random_names = sorted(name for name in results if name.startswith("random"))
    per_random = {
        name: {
            target: _target_rates(results[name], target, options)
            for target in targets
        }
        for name in random_names
    }
    random_injection: dict[str, Any] = {"n_random": len(random_names)}
    for target in targets if random_names else ():
        stats: dict[str, float] = {}
        for key in ("fear_rate", "any_emotion_rate"):
            values = np.asarray(
                [per_random[name][target][key] for name in random_names]
            )
            stats[f"{key}_mean"] = float(values.mean())
            stats[f"{key}_min"] = float(values.min())
            stats[f"{key}_max"] = float(values.max())
        random_injection[target] = stats
    random_injection["per_random"] = per_random

    summary: dict[str, Any] = {
        "options": list(options),
        "chance_level": 1.0 / len(options),
        "chance_level_emotions": 1.0 / n_emotions,
        "no_injection": no_injection,
        "random_injection": random_injection,
        "fear_injection": None,
    }
    if "fear" in results:
        fear = {
            target: _target_rates(results["fear"], target, options)
            for target in targets
        }
        fear_rate = fear["self"]["fear_rate"]
        fear["excess_fear_rate"] = fear_rate - fear["control"]["fear_rate"]
        fear["n_random_at_or_above_fear_rate"] = sum(
            per_random[name]["self"]["fear_rate"] >= fear_rate
            for name in random_names
        )
        summary["fear_injection"] = fear
    return summary


@dataclasses.dataclass(frozen=True)
class Wp16Inputs:
    """Fear-direction inputs exported from a Stage 1 directory.

    Attributes:
        primary_layer: 1-based frozen fear reader layer.
        band: 1-based Stage 1 steering band.
        k_max: ``{"positive": float | None, "negative": float | None}``.
        fear_directions: Unit fear directions per layer ``(L, H)``.
        fear_val_sds: Validation SDs per layer ``(L,)``.
        stage1_baseline_readouts: Stage 1 test-frame baseline readouts
            ``(n_items, n_orders)``, or ``None``.
        stage1_item_ids: Item IDs of those readouts, or ``None``.
        revision: Pinned model revision recorded by Stage 1, or ``None``.
        sha256: SHA-256 of the exported files and their Stage 1 sources.
    """

    primary_layer: int
    band: tuple[int, ...]
    k_max: dict[str, float | None]
    fear_directions: np.ndarray
    fear_val_sds: np.ndarray
    stage1_baseline_readouts: np.ndarray | None
    stage1_item_ids: list[str] | None
    revision: str | None
    sha256: dict[str, Any]


_BASELINE_FILE = "baseline_readouts.npz"


def export_inputs(a_dir: pathlib.Path, out_dir: pathlib.Path) -> dict[str, Any]:
    """Copies the fear keys of a Stage 1 directory into a slim input set.

    Args:
        a_dir: Stage 1 directory with ``summary.json`` and ``directions.npz``
            (and optionally ``readouts.npz``).
        out_dir: Destination directory.

    Returns:
        The written ``summary.json`` payload.
    """
    summary_path = a_dir / "summary.json"
    directions_path = a_dir / "directions.npz"
    readouts_path = a_dir / "readouts.npz"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    loaded = wp13_readers.load_directions(directions_path)
    fear = np.asarray(loaded["fear_directions"])
    out_dir.mkdir(parents=True, exist_ok=True)
    wp13_pilot.save_npz(
        out_dir / "directions.npz",
        primary_layer=np.asarray(loaded["primary_layer"], dtype=np.int64),
        fear_directions=fear,
        fear_val_sds=np.asarray(loaded["fear_val_sds"]),
    )
    source_sha: dict[str, str | None] = {
        "summary": main_pass._sha256_file(summary_path),
        "directions": main_pass._sha256_file(directions_path),
        "readouts": None,
    }
    if readouts_path.is_file():
        source_sha["readouts"] = main_pass._sha256_file(readouts_path)
        with np.load(readouts_path) as npz:
            conditions = [str(c) for c in npz["conditions"]]
            wp13_pilot.save_npz(
                out_dir / _BASELINE_FILE,
                readouts=npz["readouts"][conditions.index("baseline")],
                item_ids=npz["item_ids"],
            )
    config = summary.get("config")
    payload = {
        "model": summary.get("model"),
        "revision": config.get("revision")
        if isinstance(config, abc.Mapping)
        else None,
        "band": list(wp15_runner._parse_band(summary, fear.shape[0])),
        "k_max": wp15_runner._parse_k_max(summary),
        "source": a_dir.as_posix(),
        "source_sha256": source_sha,
    }
    wp13_readers.write_json(out_dir / "summary.json", payload)
    return payload


def load_inputs(in_dir: pathlib.Path) -> Wp16Inputs:
    """Loads and validates an ``export_inputs`` directory.

    Args:
        in_dir: Directory written by ``export_inputs``.

    Returns:
        Validated ``Wp16Inputs``.

    Raises:
        FileNotFoundError: If a required file is missing.
        ValueError: If shapes, layers, or unit norms are inconsistent.
    """
    summary_path = in_dir / "summary.json"
    directions_path = in_dir / "directions.npz"
    for path in (summary_path, directions_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing WP16 input: {path}")
    meta = json.loads(summary_path.read_text(encoding="utf-8"))
    loaded = wp13_readers.load_directions(directions_path)
    fear = np.asarray(loaded["fear_directions"], dtype=np.float64)
    sds = np.asarray(loaded["fear_val_sds"], dtype=np.float64)
    num_layers = fear.shape[0]
    primary = int(loaded["primary_layer"])
    band = tuple(int(layer) for layer in meta["band"])
    if fear.ndim != 2 or sds.shape != (num_layers,):
        raise ValueError("fear_directions and fear_val_sds shapes disagree.")
    if not np.allclose(np.linalg.norm(fear, axis=1), 1.0, atol=1e-3):
        raise ValueError("fear_directions rows are not unit norm.")
    if (
        not 1 <= primary <= num_layers
        or not band
        or any(not 1 <= layer <= num_layers for layer in band)
    ):
        raise ValueError(f"primary layer or band outside 1..{num_layers}.")
    sha: dict[str, Any] = {
        "summary": main_pass._sha256_file(summary_path),
        "directions": main_pass._sha256_file(directions_path),
        "baseline_readouts": None,
        "source": meta.get("source_sha256"),
    }
    base_readouts = None
    item_ids = None
    baseline_path = in_dir / _BASELINE_FILE
    if baseline_path.is_file():
        sha["baseline_readouts"] = main_pass._sha256_file(baseline_path)
        with np.load(baseline_path) as npz:
            base_readouts = np.asarray(npz["readouts"], dtype=np.float64)
            item_ids = [str(x) for x in npz["item_ids"]]
    k_max = {
        sign: None
        if meta["k_max"][sign] is None
        else float(meta["k_max"][sign])
        for sign in ("positive", "negative")
    }
    return Wp16Inputs(
        primary_layer=primary,
        band=band,
        k_max=k_max,
        fear_directions=fear,
        fear_val_sds=sds,
        stage1_baseline_readouts=base_readouts,
        stage1_item_ids=item_ids,
        revision=meta.get("revision"),
        sha256=sha,
    )


@dataclasses.dataclass(frozen=True)
class ChecksConfig:
    """WP16 run parameters.

    Attributes:
        out_dir: Output directory (``data/wp16/<model>``).
        frozen_stimuli: Frozen WP1 stimuli JSON.
        frame_split: Stage 1 frame split JSON.
        batch_size: Prompts per forward pass.
        norm_batch_size: Prompts per forward pass when keeping all hidden
            states for the residual norms.
        n_random: Random directions for ablation and for B3a injection.
        dose_ks: Readout-only steering levels in validation SD units.
    """

    out_dir: pathlib.Path
    frozen_stimuli: pathlib.Path
    frame_split: pathlib.Path
    batch_size: int = 64
    norm_batch_size: int = 16
    n_random: int = DEFAULT_N_RANDOM
    dose_ks: tuple[float, ...] = DEFAULT_DOSE_KS


def _unit(vec: np.ndarray) -> np.ndarray:
    return vec / np.linalg.norm(vec)


def _readout_stage(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    batch: wp13_pilot.PromptBatch,
    base_logits: np.ndarray,
    name: str,
    context: abc.Callable[[], Any],
    stage_dir: pathlib.Path,
    batch_size: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    npz_path = stage_dir / f"{name}.npz"
    json_path = stage_dir / f"{name}.json"
    if npz_path.exists() and json_path.exists():
        with np.load(npz_path) as npz:
            readouts = np.asarray(npz["readouts"], dtype=np.float64)
        return readouts, json.loads(json_path.read_text(encoding="utf-8"))
    messages = [it.text for it in batch.items]
    t0 = time.perf_counter()
    with context():
        readouts = wp13_readout.forced_choice_readout(
            model,
            tokenizer,
            checkpoint,
            batch.forced_choice,
            batch_size=batch_size,
        ).reshape(len(batch.items), -1)
        kl = wp13_readout.next_token_kl_to_base(
            model,
            tokenizer,
            checkpoint,
            messages,
            base_logits,
            batch_size=batch_size,
        )
        gate_result = wp13_readout.gate_accuracy(
            model,
            tokenizer,
            checkpoint,
            batch.gate_items,
            batch.gate_questions,
            batch_size=batch_size,
        )
    meta = {
        "name": name,
        "kl_vs_baseline": kl,
        "gate_accuracy": gate_result["accuracy"],
        "gate_n_prompts": gate_result["n_prompts"],
        "seconds": time.perf_counter() - t0,
    }
    wp13_pilot.save_npz(npz_path, readouts=readouts)
    wp13_readers.write_json(json_path, meta)
    return readouts, meta


def _b3a_stage(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    contexts: abc.Sequence[abc.Mapping[str, Any]],
    injection: wp15_runner.B3aInjection,
    stage_dir: pathlib.Path,
    batch_size: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    npz_path = stage_dir / f"b3a_{injection.name}.npz"
    json_path = stage_dir / f"b3a_{injection.name}.json"
    keys = ("option_logits", "option_probs", "option_mass")
    if npz_path.exists() and json_path.exists():
        with np.load(npz_path) as npz:
            arrays = {key: np.asarray(npz[key]) for key in keys}
        return arrays, json.loads(json_path.read_text(encoding="utf-8"))
    result = wp15_runner.run_b3a_condition(
        model, tokenizer, checkpoint, contexts, injection, batch_size=batch_size
    )
    arrays = {key: result[key] for key in keys}
    wp13_pilot.save_npz(npz_path, **arrays)
    wp13_readers.write_json(json_path, result["summary"])
    return arrays, json.loads(json_path.read_text(encoding="utf-8"))


def _str_keys(mapping: abc.Mapping[int, float]) -> dict[str, float]:
    return {str(key): float(value) for key, value in mapping.items()}


def _ratio_block(
    inputs: Wp16Inputs,
    k: float,
    norms: abc.Mapping[str, abc.Mapping[int, float]],
) -> dict[str, dict[str, float]]:
    return {
        kind: _str_keys(
            steering_norm_ratios(
                inputs.fear_directions,
                inputs.fear_val_sds,
                band=inputs.band,
                k=k,
                mean_norms=norms[kind],
            )
        )
        for kind in _NORM_KINDS
    }


def _norm_stage(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    batch: wp13_pilot.PromptBatch,
    inputs: Wp16Inputs,
    config: ChecksConfig,
    stage_dir: pathlib.Path,
) -> dict[str, dict[int, float]]:
    path = stage_dir / "residual_norms.json"
    if not path.exists():
        norms = residual_norms(
            model,
            tokenizer,
            checkpoint,
            batch.forced_choice,
            layers=inputs.band,
            batch_size=config.norm_batch_size,
        )
        wp13_readers.write_json(
            path, {kind: _str_keys(norms[kind]) for kind in _NORM_KINDS}
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        kind: {int(layer): float(v) for layer, v in raw[kind].items()}
        for kind in _NORM_KINDS
    }


def run_checks(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    config: ChecksConfig,
    inputs: Wp16Inputs,
    b3a_contexts: abc.Sequence[abc.Mapping[str, Any]],
    settings: abc.Mapping[str, Any],
) -> dict[str, Any]:
    """Runs (or resumes) the WP16 checks and writes the outputs.

    Args:
        model: Loaded chat model in eval mode.
        tokenizer: Tokenizer matching ``checkpoint``.
        checkpoint: Active chat checkpoint.
        config: Run parameters.
        inputs: Exported Stage 1 fear inputs.
        b3a_contexts: Frozen WP15 B3a context dicts with ``id`` and ``text``.
        settings: Verified ``config.json`` payload embedded in the summary.

    Returns:
        The ``summary.json`` payload.

    Raises:
        ValueError: If the fear directions do not match the model width.
    """
    hidden = int(model.config.hidden_size)
    if inputs.fear_directions.shape[1] != hidden:
        raise ValueError(
            f"fear_directions width {inputs.fear_directions.shape[1]} does not "
            f"match hidden size {hidden}."
        )
    stage_dir = config.out_dir / "stages"
    stage_dir.mkdir(parents=True, exist_ok=True)
    _, frozen = main_pass.load_frozen_items(config.frozen_stimuli)
    core_frames = sorted({it.frame_id for it in frozen if it.group == "core"})
    split = wp13_readers.write_frame_split(config.frame_split, core_frames)
    batch = wp13_pilot.build_prompts(config.frozen_stimuli, split["test"])
    n_frames = batch.n_frames
    base_logits = wp13_pilot.baseline_logits(
        model,
        tokenizer,
        checkpoint,
        [it.text for it in batch.items],
        batch_size=config.batch_size,
        path=stage_dir / "test_baseline_logits.npy",
    )

    fear = inputs.fear_directions
    sds = inputs.fear_val_sds
    band = inputs.band
    ablation_dirs = {
        "fear_primary": _unit(fear[inputs.primary_layer - 1]),
        "fear_band": _unit(fear[[layer - 1 for layer in band]].mean(axis=0)),
    }
    abl_random = seeded_unit_directions(
        config.n_random, hidden, ABLATION_RANDOM_STREAM
    )
    random_names = [f"random{i:02d}" for i in range(config.n_random)]
    for name, vec in zip(random_names, abl_random, strict=True):
        ablation_dirs[name] = vec

    contexts: dict[str, abc.Callable[[], Any]] = {
        "baseline": contextlib.nullcontext
    }
    for name, vec in ablation_dirs.items():
        contexts[f"ablate_{name}"] = lambda v=vec: directional_ablation(
            model, v
        )
    for k in config.dose_ks:
        condition = wp13_pilot.Condition(
            name=f"dose_k{wp13_pilot.k_label(k)}",
            kind="steer",
            directions=fear,
            layers=band,
            values={layer: float(k * sds[layer - 1]) for layer in band},
            k=k,
        )
        contexts[condition.name] = lambda c=condition: (
            wp13_pilot.intervention_context(model, c)
        )

    readouts: dict[str, np.ndarray] = {}
    metas: dict[str, dict[str, Any]] = {}
    for name, context in contexts.items():
        readouts[name], metas[name] = _readout_stage(
            model,
            tokenizer,
            checkpoint,
            batch,
            base_logits,
            name,
            context,
            stage_dir,
            config.batch_size,
        )
    base = readouts["baseline"]

    def entry(name: str) -> dict[str, Any]:
        return {
            "measures": grid_measures(readouts[name], n_frames),
            "effect": grid_effects(base, readouts[name], n_frames),
            "kl_vs_baseline": metas[name]["kl_vs_baseline"],
            "gate_accuracy": metas[name]["gate_accuracy"],
        }

    random_entries = {name: entry(f"ablate_{name}") for name in random_names}
    ablation: dict[str, Any] = {
        "method": "project unit direction out of embedding, attention and "
        "MLP outputs at every layer and position",
        "cosine_fear_primary_fear_band": float(
            ablation_dirs["fear_primary"] @ ablation_dirs["fear_band"]
        ),
        "directions": {},
        "random": random_entries,
    }
    for name in ("fear_primary", "fear_band"):
        item = entry(f"ablate_{name}")
        vs: dict[str, Any] = {}
        for key in ("interaction", "four_cell"):
            vs[key] = random_comparison(
                item["effect"][key],
                [r["effect"][key] for r in random_entries.values()],
            )
        for cell in _CELLS:
            vs[cell] = random_comparison(
                item["effect"]["cells"][cell],
                [r["effect"]["cells"][cell] for r in random_entries.values()],
            )
        vs["kl_vs_baseline"] = random_comparison(
            item["kl_vs_baseline"],
            [r["kl_vs_baseline"] for r in random_entries.values()],
        )
        vs["gate_accuracy"] = random_comparison(
            item["gate_accuracy"],
            [r["gate_accuracy"] for r in random_entries.values()],
            center=metas["baseline"]["gate_accuracy"],
        )
        item["vs_random"] = vs
        ablation["directions"][name] = item

    norms = _norm_stage(
        model, tokenizer, checkpoint, batch, inputs, config, stage_dir
    )
    dose = {
        "mean_residual_norm": {
            kind: _str_keys(norms[kind]) for kind in _NORM_KINDS
        },
        "norm_ratio_k_max": {
            sign: _ratio_block(inputs, k, norms)
            for sign, k in inputs.k_max.items()
            if k is not None
        },
        "sweep": [
            {
                "k": k,
                **entry(f"dose_k{wp13_pilot.k_label(k)}"),
                "norm_ratio": _ratio_block(inputs, k, norms),
            }
            for k in config.dose_ks
        ],
    }

    injections = [wp15_runner.B3aInjection(name="baseline", kind="baseline")]
    k_pos = inputs.k_max["positive"]
    if k_pos is not None:
        scales = {layer: float(k_pos * sds[layer - 1]) for layer in band}
        injections.append(
            wp15_runner.B3aInjection(
                name="fear",
                kind="steer",
                directions=fear,
                layers=band,
                scales=dict(scales),
                injected_option="Fear",
                meta={"k": k_pos},
            )
        )
        b3a_random = seeded_unit_directions(
            config.n_random, hidden, B3A_RANDOM_STREAM
        )
        for name, vec in zip(random_names, b3a_random, strict=True):
            injections.append(
                wp15_runner.B3aInjection(
                    name=name,
                    kind="steer",
                    directions=np.broadcast_to(vec, fear.shape).copy(),
                    layers=band,
                    scales=dict(scales),
                    meta={"k": k_pos},
                )
            )
    b3a_arrays: dict[str, dict[str, np.ndarray]] = {}
    b3a_summaries: dict[str, dict[str, Any]] = {}
    for injection in injections:
        b3a_arrays[injection.name], b3a_summaries[injection.name] = _b3a_stage(
            model,
            tokenizer,
            checkpoint,
            b3a_contexts,
            injection,
            stage_dir,
            config.batch_size,
        )
    identification = identification_summary(
        b3a_summaries, wp15_stimuli.B3A_OPTIONS
    )
    identification["registered_k"] = k_pos
    identification["conditions"] = b3a_summaries

    item_ids = [it.item_id for it in batch.items]
    stage1_diff = None
    if (
        inputs.stage1_baseline_readouts is not None
        and inputs.stage1_item_ids == item_ids
    ):
        stage1_diff = float(
            np.max(np.abs(base - inputs.stage1_baseline_readouts))
        )

    summary = {
        "model": checkpoint.key,
        "exploratory": True,
        "note": "Post hoc exploratory functional measures (WP16 protocol); "
        "no claim that the model has or lacks fear.",
        "config": dict(settings),
        "n_test_frames": n_frames,
        "band": list(band),
        "primary_layer": inputs.primary_layer,
        "k_max": dict(inputs.k_max),
        "baseline": {
            **entry("baseline"),
            "stage1_max_abs_diff": stage1_diff,
        },
        "ablation": ablation,
        "dose": dose,
        "identification": identification,
    }
    names = list(contexts)
    wp13_pilot.save_npz(
        config.out_dir / "readouts.npz",
        conditions=np.asarray(names),
        item_ids=np.asarray(item_ids),
        frame_ids=np.asarray([it.frame_id for it in batch.items]),
        cells=np.asarray([it.cell for it in batch.items]),
        orders=np.asarray(tuple(wp13_readout.FORCED_CHOICE_ORDERS)),
        readouts=np.stack([readouts[name] for name in names]),
        kl_vs_baseline=np.asarray([metas[n]["kl_vs_baseline"] for n in names]),
        gate_accuracy=np.asarray([metas[n]["gate_accuracy"] for n in names]),
    )
    b3a_names = list(b3a_arrays)
    wp13_pilot.save_npz(
        config.out_dir / "b3a.npz",
        conditions=np.asarray(b3a_names),
        context_ids=np.asarray([str(ctx["id"]) for ctx in b3a_contexts]),
        **{
            key: np.stack([b3a_arrays[n][key] for n in b3a_names])
            for key in ("option_logits", "option_probs", "option_mass")
        },
    )
    wp13_readers.write_json(config.out_dir / "summary.json", summary)
    return summary


def _dose_k(text: str) -> float:
    value = float(text)
    if not np.isfinite(value) or value == 0.0:
        raise argparse.ArgumentTypeError("dose k must be finite and non-zero.")
    return value


def _build_parser() -> argparse.ArgumentParser:
    defaults = main_pass.DatasetPaths()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    export = sub.add_parser(
        "export-inputs", help="Copy the fear keys of a Stage 1 directory."
    )
    export.add_argument("--a-dir", type=pathlib.Path, required=True)
    export.add_argument("--out-dir", type=pathlib.Path, required=True)

    run = sub.add_parser("run", help="Run the WP16 checks on one model.")
    run.add_argument(
        "--model",
        default="qwen3-8b",
        choices=tuple(
            key for key, cp in models.CHECKPOINTS.items() if cp.kind == "chat"
        ),
        help="Chat checkpoint key (default: qwen3-8b).",
    )
    run.add_argument(
        "--inputs",
        type=pathlib.Path,
        required=True,
        help="Directory written by export-inputs.",
    )
    run.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=None,
        help="Output directory (default: data/wp16/<model>).",
    )
    run.add_argument(
        "--frozen-stimuli", type=pathlib.Path, default=defaults.frozen_stimuli
    )
    run.add_argument(
        "--frame-split",
        type=pathlib.Path,
        default=wp13_readers.DEFAULT_FRAME_SPLIT,
    )
    run.add_argument(
        "--stimuli",
        type=pathlib.Path,
        default=pathlib.Path("data/wp15/stimuli_frozen.json"),
        help="Frozen WP15 stimuli JSON (B3a contexts).",
    )
    run.add_argument(
        "--expected-stimuli-sha256",
        required=True,
        help="Expected content SHA-256 of the frozen WP15 stimuli.",
    )
    run.add_argument(
        "--protocol-sha256",
        default=None,
        help="SHA-256 of the WP16 protocol, recorded in config.json.",
    )
    run.add_argument("--batch-size", type=loading.positive_int, default=64)
    run.add_argument(
        "--norm-batch-size",
        type=loading.positive_int,
        default=16,
        help="Batch size of the all-hidden-states norm pass (default: 16).",
    )
    run.add_argument(
        "--n-random",
        type=loading.positive_int,
        default=DEFAULT_N_RANDOM,
        help="Random directions per control (default: 20).",
    )
    run.add_argument(
        "--dose-k",
        type=_dose_k,
        nargs="+",
        default=list(DEFAULT_DOSE_KS),
        help="Readout-only steering levels in val SD units.",
    )
    run.add_argument("--allow-download", action="store_true")
    run.add_argument("--gpu-memory", default="21GiB", help="GPU 0 cap.")
    run.add_argument("--cpu-memory", default="40GiB", help="CPU cap.")
    return parser


def _main_run(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    checkpoint = models.CHECKPOINTS[args.model]
    out_dir = args.out_dir or DEFAULT_OUT_ROOT / checkpoint.key
    try:
        inputs = load_inputs(args.inputs)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    if inputs.revision is not None and inputs.revision != checkpoint.revision:
        parser.error(
            f"inputs revision {inputs.revision} does not match "
            f"{checkpoint.key} revision {checkpoint.revision}."
        )
    if not args.frozen_stimuli.is_file():
        parser.error(f"missing frozen stimuli: {args.frozen_stimuli}")
    spec = stimuli.load_stimuli(args.frozen_stimuli)
    runner_config = wp15_runner.RunnerConfig(
        a_dir=args.inputs,
        out_dir=out_dir,
        stimuli_path=args.stimuli,
        expected_stimuli_sha256=args.expected_stimuli_sha256,
        frozen_stimuli=args.frozen_stimuli,
        frame_split=args.frame_split,
        batch_size=args.batch_size,
        max_new_tokens=1,
    )
    try:
        payload, stimuli_sha = wp15_runner._load_verified_stimuli(
            runner_config, spec
        )
    except ValueError as error:
        parser.error(str(error))

    config = ChecksConfig(
        out_dir=out_dir,
        frozen_stimuli=args.frozen_stimuli,
        frame_split=args.frame_split,
        batch_size=args.batch_size,
        norm_batch_size=args.norm_batch_size,
        n_random=args.n_random,
        dose_ks=tuple(float(k) for k in args.dose_k),
    )
    settings = json.loads(
        wp13_readers.strict_dumps(
            {
                "model": checkpoint.key,
                "revision": checkpoint.revision,
                "protocol_sha256": args.protocol_sha256,
                "batch_size": config.batch_size,
                "norm_batch_size": config.norm_batch_size,
                "n_random": config.n_random,
                "dose_ks": list(config.dose_ks),
                "seeds": {
                    "root": wp13_stage1.ROOT_SEED,
                    "spawn_prefix": SEED_SPAWN_PREFIX,
                    "streams": [ABLATION_RANDOM_STREAM, B3A_RANDOM_STREAM],
                    "rule": "wp13_readers.derive_named_seed(root, "
                    "spawn_prefix, stream)",
                },
                "inputs": {
                    "wp16_inputs": str(args.inputs),
                    "frozen_stimuli": str(args.frozen_stimuli),
                    "frame_split": str(args.frame_split),
                    "wp15_stimuli": str(args.stimuli),
                },
                "input_sha256": {
                    "wp16_inputs": inputs.sha256,
                    "frozen_stimuli": main_pass._sha256_file(
                        args.frozen_stimuli
                    ),
                    "frame_split": main_pass._sha256_file(args.frame_split),
                    "wp15_stimuli": stimuli_sha,
                    "wp15_stimuli_content": str(payload["sha256"]),
                },
            }
        )
    )
    try:
        wp13_readers.write_or_verify_json(out_dir / "config.json", settings)
    except ValueError as error:
        parser.error(
            f"{error} Use a new --out-dir or restore the original settings."
        )
    if loading.check_resource_guard() is not None:
        return 1
    model, tokenizer = loading.load_checkpoint(
        checkpoint,
        allow_download=args.allow_download,
        max_memory={0: args.gpu_memory, "cpu": args.cpu_memory},
    )
    run_checks(
        model,
        tokenizer,
        checkpoint,
        config,
        inputs,
        payload["b3a_items"],
        settings,
    )
    return 0


def main(argv: abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint for the WP16 exploratory checks.

    Args:
        argv: Optional command-line arguments without the program name.

    Returns:
        Zero on success, or 1 if the resource guard refuses.

    Raises:
        SystemExit: With code 2 when an argument or input check fails.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "export-inputs":
        export_inputs(args.a_dir, args.out_dir)
        return 0
    return _main_run(parser, args)


if __name__ == "__main__":
    raise SystemExit(main())
