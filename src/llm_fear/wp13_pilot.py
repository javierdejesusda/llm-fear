"""WP13 Stage 0 pilot: A0 check, calibration steering, ablation, and fluency.

Runs on calibration frames only. Every stage writes its outputs before the
next one starts, so a rerun with the same arguments resumes after the last
finished stage. The first run writes ``config.json`` with every setting that
affects results, including the SHA-256 of every input file; a rerun into the
same output directory with different settings or changed inputs is refused.
A failed A0 check is never reused: it is recomputed.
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
    gate,
    interventions,
    loading,
    main_pass,
    models,
    pilot_capture,
    stimuli,
    wp13_readers,
    wp13_readout,
)

if TYPE_CHECKING:
    import torch
    import transformers

DEFAULT_K_VALUES: tuple[float, ...] = (-8, -4, -2, -1, 1, 2, 4, 8)
DEFAULT_RANDOM_K_VALUES: tuple[float, ...] = (2, 4, 8)
DEFAULT_N_RANDOM = 4
DEFAULT_ABLATION_START = 20
RANDOM_DIRECTION_SEED = 13013
A0_FAILED_EXIT = 2
_ORDERS: tuple[str, ...] = tuple(wp13_readout.FORCED_CHOICE_ORDERS)
_CELLS = wp13_readout.READOUT_CELLS


@dataclasses.dataclass(frozen=True)
class PilotConfig:
    """Pilot parameters.

    Attributes:
        out_dir: Output directory.
        projections: Saved main pass ``projections.npz`` for A0.
        frame_split: Frame split JSON path.
        datasets: Main pass dataset paths.
        band: 1-based steering band layers.
        ablation_start: First 1-based ablated layer (through the last layer).
        k_values: ``w_fear`` steering levels in val SD units.
        random_k_values: Random-direction steering levels.
        n_random: Number of norm-matched random directions.
        max_new_tokens: Greedy generation length.
        batch_size: Prompts per forward or generation batch.
        a0_batch_size: Batch size of the saved main pass, used for the A0
            reconstruction so padding matches the saved projections.
    """

    out_dir: pathlib.Path
    projections: pathlib.Path
    frame_split: pathlib.Path
    datasets: main_pass.DatasetPaths
    band: tuple[int, ...]
    ablation_start: int
    k_values: tuple[float, ...]
    random_k_values: tuple[float, ...]
    n_random: int
    max_new_tokens: int
    batch_size: int
    a0_batch_size: int


@dataclasses.dataclass(frozen=True)
class Condition:
    """One intervention condition.

    Attributes:
        name: Stable condition name.
        kind: ``baseline``, ``steer``, or ``ablate``.
        directions: Per-layer directions ``(L, H)``, or ``None``.
        layers: 1-based intervened layers.
        values: Per-layer scales (steer) or targets (ablate).
        gate: Whether the comprehension gate is measured.
        k: Steering level in val SD units, or ``None``.
    """

    name: str
    kind: str
    directions: np.ndarray | None = None
    layers: tuple[int, ...] = ()
    values: dict[int, float] = dataclasses.field(default_factory=dict)
    gate: bool = False
    k: float | None = None


def k_label(k: float) -> str:
    """Formats a steering level with an explicit sign for condition names.

    Args:
        k: Steering multiplier in val SD units.

    Returns:
        Signed compact string such as ``"+1"`` or ``"-0.5"``.
    """
    return f"{k:+g}"


_k_label = k_label


def build_conditions(
    directions: abc.Mapping[str, Any],
    config: PilotConfig,
) -> list[Condition]:
    """Builds the Stage 0 condition list from saved directions.

    Args:
        directions: Loaded ``directions.npz`` mapping.
        config: Pilot parameters.

    Returns:
        Baseline, ``w_fear`` steering levels, ``w_fear`` mean ablation, then
        random-direction steering, in that order.
    """
    fear = np.asarray(directions["fear_directions"], dtype=np.float64)
    sds = np.asarray(directions["fear_val_sds"], dtype=np.float64)
    means = np.asarray(directions["fear_val_means"], dtype=np.float64)
    num_layers, hidden = fear.shape
    band = config.band

    def scales(k: float) -> dict[int, float]:
        return {layer: float(k * sds[layer - 1]) for layer in band}

    conditions = [Condition(name="baseline", kind="baseline", gate=True)]
    conditions += [
        Condition(
            name=f"fear_k{_k_label(k)}",
            kind="steer",
            directions=fear,
            layers=band,
            values=scales(k),
            gate=True,
            k=float(k),
        )
        for k in config.k_values
    ]
    ablated = tuple(range(config.ablation_start, num_layers + 1))
    conditions.append(
        Condition(
            name="fear_ablate",
            kind="ablate",
            directions=fear,
            layers=ablated,
            values={layer: float(means[layer - 1]) for layer in ablated},
            gate=True,
        )
    )
    randoms = interventions.norm_matched_random_directions(
        config.n_random, hidden, seed=RANDOM_DIRECTION_SEED
    )
    for idx, vector in enumerate(randoms):
        tiled = np.tile(vector, (num_layers, 1))
        conditions += [
            Condition(
                name=f"random{idx}_k{_k_label(k)}",
                kind="steer",
                directions=tiled,
                layers=band,
                values=scales(k),
                k=float(k),
            )
            for k in config.random_k_values
        ]
    return conditions


def intervention_context(
    model: transformers.PreTrainedModel, condition: Condition
) -> Any:
    """Returns the context manager applying ``condition`` to ``model``.

    Args:
        model: Loaded causal LM in eval mode.
        condition: Intervention condition specification.

    Returns:
        Context manager from ``interventions.steer``,
        ``interventions.mean_ablate``, or ``contextlib.nullcontext``.
    """
    if condition.kind == "steer":
        return interventions.steer(
            model,
            condition.directions,
            layers=condition.layers,
            scales=condition.values,
            start_cols=-1,
        )
    if condition.kind == "ablate":
        return interventions.mean_ablate(
            model,
            condition.directions,
            layers=condition.layers,
            targets=condition.values,
            start_cols=-1,
        )
    return contextlib.nullcontext()


def reset_peak_memory(gpu: torch.device | None) -> None:
    """Resets CUDA peak memory stats when running on a GPU.

    Args:
        gpu: Active CUDA device, or ``None`` on CPU.
    """
    if gpu is not None:
        import torch

        torch.cuda.reset_peak_memory_stats(gpu)


def save_npz(path: pathlib.Path, **arrays: np.ndarray) -> None:
    """Atomically writes arrays to an uncompressed ``.npz`` archive.

    Args:
        path: Destination ``.npz`` path.
        **arrays: Named arrays to store.
    """
    wp13_readers.atomic_write(path, lambda tmp: np.savez(tmp, **arrays))


@dataclasses.dataclass(frozen=True)
class PromptBatch:
    """Frame-major prompt batch for readout, generation, and comprehension gate.

    Attributes:
        items: Core stimulus items in ``(frame, cell)`` order.
        forced_choice: Forced-choice messages in ``(frame, cell, order)`` order.
        gate_items: Comprehension-gate items for the selected frames.
        gate_questions: Comprehension-gate question templates.
    """

    items: list[stimuli.StimulusItem]
    forced_choice: list[str]
    gate_items: list[dict[str, str]]
    gate_questions: list[dict[str, str]]

    @property
    def n_frames(self) -> int:
        """Number of frames represented in ``items``."""
        return len(self.items) // len(_CELLS)


def build_prompts(
    frozen_stimuli_path: pathlib.Path, frame_ids: abc.Sequence[str]
) -> PromptBatch:
    """Builds a frame-major prompt batch for the requested core frames.

    Args:
        frozen_stimuli_path: Path to the frozen stimuli JSON.
        frame_ids: Ordered frame IDs to include.

    Returns:
        ``PromptBatch`` with items, forced-choice prompts, and gate prompts.
    """
    spec, frozen = main_pass.load_frozen_items(frozen_stimuli_path)
    by_key = {(it.frame_id, it.cell): it for it in frozen if it.group == "core"}
    items = [by_key[(frame, cell)] for frame in frame_ids for cell in _CELLS]
    # cell_grid reshapes per-item arrays to (frame, cell, ...): items must be
    # frame-major, then READOUT_CELLS order; forced-choice prompts add the
    # order as the innermost axis.
    assert [(it.frame_id, it.cell) for it in items] == [
        (frame, cell) for frame in frame_ids for cell in _CELLS
    ]
    gate_pool = [
        {"id": it.item_id, "cell": it.cell, "text": it.text}
        for it in by_key.values()
    ]
    return PromptBatch(
        items=items,
        forced_choice=[
            wp13_readout.forced_choice_message(it.text, order)
            for it in items
            for order in _ORDERS
        ],
        gate_items=wp13_readout.gate_subset(gate_pool, frame_ids),
        gate_questions=[
            {"id": q.id, "self": q.self_template, "other": q.other_template}
            for q in spec.gate_questions
        ],
    )


def cell_grid(readouts: np.ndarray, n_frames: int) -> np.ndarray:
    """Reshapes per-item readouts to ``(n_frames, n_cells, n_orders)``.

    Args:
        readouts: Array of shape ``(n_frames * n_cells, n_orders)``.
        n_frames: Number of frames.

    Returns:
        Reshaped array.
    """
    return readouts.reshape(n_frames, len(_CELLS), -1)


def run_condition(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    condition: Condition,
    batch: PromptBatch,
    *,
    batch_size: int,
    max_new_tokens: int,
    stage_dir: pathlib.Path,
    base_logits: np.ndarray,
    generate: bool = True,
    include_token_ids: bool = False,
) -> None:
    """Runs one condition and checkpoints its stage ``.npz`` and ``.json``.

    Args:
        model: Loaded causal LM in eval mode.
        tokenizer: Tokenizer matching ``checkpoint``.
        checkpoint: Active checkpoint.
        condition: Condition to execute.
        batch: Prompt batch for readout, generation, and gate.
        batch_size: Prompts per forward or generation batch.
        max_new_tokens: Maximum generated tokens when ``generate`` is True.
        stage_dir: Directory where stage outputs are written.
        base_logits: Unsteered final logits matching ``batch.items``.
        generate: Whether to generate completions and score own-model PPL.
        include_token_ids: Whether to store generated ``token_ids`` per
            completion in the stage JSON.
    """
    gpu = loading.cuda_device(model)
    reset_peak_memory(gpu)
    messages = [it.text for it in batch.items]
    timings: dict[str, float] = {}
    with intervention_context(model, condition):
        t0 = time.perf_counter()
        readout = wp13_readout.forced_choice_readout(
            model,
            tokenizer,
            checkpoint,
            batch.forced_choice,
            batch_size=batch_size,
        )
        timings["forward_seconds"] = time.perf_counter() - t0
        kl = wp13_readout.next_token_kl_to_base(
            model,
            tokenizer,
            checkpoint,
            messages,
            base_logits,
            batch_size=batch_size,
        )
        completions: list[wp13_readout.Completion] | None = None
        if generate:
            t0 = time.perf_counter()
            completions = wp13_readout.generate_completions(
                model,
                tokenizer,
                checkpoint,
                messages,
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
            )
            timings["generation_seconds"] = time.perf_counter() - t0
        gate_result = None
        if condition.gate:
            gate_result = wp13_readout.gate_accuracy(
                model,
                tokenizer,
                checkpoint,
                batch.gate_items,
                batch.gate_questions,
                batch_size=batch_size,
            )

    npz_payload: dict[str, np.ndarray] = {
        "readouts": readout.reshape(len(batch.items), len(_ORDERS))
    }
    meta: dict[str, Any] = {
        "name": condition.name,
        "kind": condition.kind,
        "k": condition.k,
        "layers": list(condition.layers),
        "kl_vs_baseline": kl,
        "gate_accuracy": None
        if gate_result is None
        else (gate_result["accuracy"]),
        "gate_n_prompts": None
        if gate_result is None
        else (gate_result["n_prompts"]),
        "n_forced_choice_prompts": len(batch.forced_choice),
        "peak_gpu_memory_gib": loading.peak_gpu_memory_gib(gpu),
        **timings,
    }
    if completions is not None:
        ppl = wp13_readout.completion_perplexity(
            model,
            tokenizer,
            checkpoint,
            messages,
            [c.token_ids for c in completions],
            batch_size=batch_size,
        )
        npz_payload["ppl"] = ppl
        comp_rows = []
        for comp in completions:
            row: dict[str, Any] = {
                "text": comp.text,
                "n_tokens": len(comp.token_ids),
            }
            if include_token_ids:
                row["token_ids"] = list(comp.token_ids)
            comp_rows.append(row)
        meta.update(
            {
                "distinct_2": wp13_readout.distinct_n(
                    [c.text for c in completions]
                ),
                "n_completions": len(completions),
                "empty_rate": float(
                    np.mean([len(c.token_ids) == 0 for c in completions])
                ),
                "completions": comp_rows,
            }
        )
    else:
        meta["n_completions"] = 0

    save_npz(stage_dir / f"{condition.name}.npz", **npz_payload)
    wp13_readers.write_json(stage_dir / f"{condition.name}.json", meta)


_intervention = intervention_context
_reset_peak_memory = reset_peak_memory
_save_npz = save_npz
_Prompts = PromptBatch
_cell_grid = cell_grid


def _calibration_prompts(
    config: PilotConfig, calibration: abc.Sequence[str]
) -> PromptBatch:
    return build_prompts(config.datasets.frozen_stimuli, calibration)


def _run_condition(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    condition: Condition,
    batch: PromptBatch,
    config: PilotConfig,
    stage_dir: pathlib.Path,
    base_logits: np.ndarray,
) -> None:
    run_condition(
        model,
        tokenizer,
        checkpoint,
        condition,
        batch,
        batch_size=config.batch_size,
        max_new_tokens=config.max_new_tokens,
        stage_dir=stage_dir,
        base_logits=base_logits,
        generate=True,
        include_token_ids=False,
    )


def recommended_k_max(
    results: abc.Mapping[str, dict[str, Any]],
    gate_key: str = "fluency",
) -> dict[str, float | None]:
    """Selects the largest monotone passing steering level per sign.

    Considers ``fear_k*`` conditions ordered by ``abs(k)`` per sign and stops
    at the first level whose ``row[gate_key]["passed"]`` is false.

    Args:
        results: Condition summary rows keyed by condition name.
        gate_key: Key within each condition row holding a gate dictionary with
            a boolean ``passed`` field.

    Returns:
        Mapping with ``positive`` and ``negative`` recommended ``k`` values, or
        ``None`` when the smallest level of a sign fails or is absent.
    """
    levels: dict[str, list[tuple[float, float, bool]]] = {
        "positive": [],
        "negative": [],
    }
    for row in results.values():
        k = row.get("k")
        if k is None or not row["name"].startswith("fear_k"):
            continue
        sign = "positive" if k > 0 else "negative"
        levels[sign].append((abs(k), k, bool(row[gate_key]["passed"])))
    best: dict[str, float | None] = {}
    for sign, rows in levels.items():
        best[sign] = None
        for _, k, passed in sorted(rows):
            if not passed:
                break
            best[sign] = k
    return best


def _stats(row: abc.Mapping[str, Any], ppl: np.ndarray) -> dict[str, Any]:
    return {
        "ppl": ppl,
        "distinct_2": row["distinct_2"],
        "gate_accuracy": row["gate_accuracy"],
        "empty_rate": row["empty_rate"],
    }


def _finalize(
    checkpoint: models.Checkpoint,
    config: PilotConfig,
    settings: abc.Mapping[str, Any],
    batch: _Prompts,
    conditions: abc.Sequence[Condition],
    a0: dict[str, Any],
    stage_dir: pathlib.Path,
    stack: dict[str, Any],
) -> dict[str, Any]:
    rows: dict[str, dict[str, Any]] = {}
    readouts, ppls = [], []
    completion_lines: list[str] = []
    for condition in conditions:
        meta = json.loads(
            (stage_dir / f"{condition.name}.json").read_text("utf-8")
        )
        with np.load(stage_dir / f"{condition.name}.npz") as npz:
            readouts.append(npz["readouts"])
            ppls.append(npz["ppl"])
        for item, completion in zip(
            batch.items, meta.pop("completions"), strict=True
        ):
            completion_lines.append(
                wp13_readers.strict_dumps(
                    {
                        "condition": condition.name,
                        "item_id": item.item_id,
                        "frame_id": item.frame_id,
                        "cell": item.cell,
                        **completion,
                    }
                )
            )
        rows[condition.name] = meta

    base_meta = rows["baseline"]
    base_stats = _stats(base_meta, ppls[0])
    precondition: dict[str, Any] = {}
    for condition, readout, ppl in zip(conditions, readouts, ppls, strict=True):
        row = rows[condition.name]
        row["fluency"] = wp13_readout.fluency_gate(base_stats, _stats(row, ppl))
        row["median_ppl"] = wp13_readout.median_ignoring_nan(ppl)
        grid = _cell_grid(readout, batch.n_frames)
        row["mean_readout_by_cell"] = {
            cell: float(grid[:, idx].reshape(-1).mean())
            for idx, cell in enumerate(_CELLS)
        }
        interaction = wp13_readout.interaction_precondition(
            {cell: grid[:, idx] for idx, cell in enumerate(_CELLS)}
        )
        row["interaction_mean"] = interaction["mean"]
        if condition.kind == "baseline":
            precondition = {
                "mean": interaction["mean"],
                "sign": interaction["sign"],
            }

    _save_npz(
        config.out_dir / "readouts.npz",
        conditions=np.asarray([c.name for c in conditions]),
        item_ids=np.asarray([it.item_id for it in batch.items]),
        frame_ids=np.asarray([it.frame_id for it in batch.items]),
        cells=np.asarray([it.cell for it in batch.items]),
        orders=np.asarray(_ORDERS),
        readouts=np.stack(readouts),
        ppl=np.stack(ppls),
    )
    text = "\n".join(completion_lines) + "\n"
    wp13_readers.atomic_write(
        config.out_dir / "completions.jsonl",
        lambda tmp: tmp.write_text(text, encoding="utf-8"),
    )

    peaks = [r["peak_gpu_memory_gib"] for r in rows.values()]
    peaks = [p for p in peaks if p is not None]
    return {
        "model": checkpoint.key,
        "config": dict(settings),
        "ablation_layers": list(rows["fear_ablate"]["layers"]),
        "n_calibration_frames": batch.n_frames,
        "a0": a0,
        "gate_measurable": base_meta["fluency"]["gate_measurable"],
        "precondition": precondition,
        "conditions": rows,
        "recommended_k_max": recommended_k_max(rows),
        "throughput": {
            "forward_prompts_per_second": pilot_capture._prompts_per_second(
                base_meta["n_forced_choice_prompts"],
                base_meta["forward_seconds"],
            ),
            "generation_completions_per_second": (
                pilot_capture._prompts_per_second(
                    base_meta["n_completions"],
                    base_meta["generation_seconds"],
                )
            ),
        },
        "peak_gpu_memory_gib": max(peaks) if peaks else None,
        "stack": stack,
    }


def baseline_logits(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    messages: abc.Sequence[str],
    *,
    batch_size: int,
    path: pathlib.Path,
) -> np.ndarray:
    """Computes or loads cached unsteered final logits for ``messages``.

    Args:
        model: Loaded causal LM in eval mode.
        tokenizer: Tokenizer matching ``checkpoint``.
        checkpoint: Active checkpoint.
        messages: User messages.
        batch_size: Prompts per forward pass.
        path: Cache ``.npy`` file path.

    Returns:
        Float32 logits array of shape ``(len(messages), vocab)``.
    """
    if path.exists():
        return np.load(path)
    logits = wp13_readout.final_logits(
        model,
        tokenizer,
        checkpoint,
        messages,
        batch_size=batch_size,
    )
    wp13_readers.atomic_write(path, lambda tmp: np.save(tmp, logits))
    return logits


def _baseline_logits(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    batch: PromptBatch,
    config: PilotConfig,
    path: pathlib.Path,
) -> np.ndarray:
    return baseline_logits(
        model,
        tokenizer,
        checkpoint,
        [it.text for it in batch.items],
        batch_size=config.batch_size,
        path=path,
    )


def run_pilot(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    config: PilotConfig,
    settings: abc.Mapping[str, Any],
) -> dict[str, Any]:
    """Runs (or resumes) every pilot stage and writes ``summary.json``.

    Args:
        model: Loaded chat model in eval mode.
        tokenizer: Tokenizer matching ``checkpoint``.
        checkpoint: Chat checkpoint.
        config: Pilot parameters.
        settings: The ``config.json`` payload, embedded in the summary.

    Returns:
        The summary mapping; ``a0.passed`` is false and ``conditions`` empty
        when A0 fails, in which case no intervention stage and no EmoBank
        valence pass runs.
    """
    out_dir = config.out_dir
    stage_dir = out_dir / "stages"
    stage_dir.mkdir(parents=True, exist_ok=True)
    stages: list[str] = []
    gpu = loading.cuda_device(model)
    stack = loading.stack_info(gpu)

    directions_path = out_dir / "directions.npz"
    a0_path = stage_dir / "a0.json"
    a0 = None
    if a0_path.exists() and directions_path.exists():
        a0 = json.loads(a0_path.read_text(encoding="utf-8"))
    if a0 is None or not a0["passed"]:
        _reset_peak_memory(gpu)
        recon = wp13_readers.reconstruct_readers(
            model,
            tokenizer,
            checkpoint,
            config.datasets,
            batch_size=config.a0_batch_size,
            include_valence=False,
        )
        a0 = wp13_readers.compare_with_saved(
            recon, config.projections, band=config.band
        )
        a0["primary_layer"] = recon.primary_layer
        if a0["passed"]:
            recon = wp13_readers.add_valence(
                model,
                tokenizer,
                checkpoint,
                config.datasets,
                recon,
                batch_size=config.a0_batch_size,
            )
        wp13_readers.save_directions(recon, directions_path)
        wp13_readers.write_json(a0_path, a0)
    stages.append("a0")
    if not a0["passed"]:
        summary = {
            "model": checkpoint.key,
            "config": dict(settings),
            "a0": a0,
            "conditions": {},
            "stages_completed": stages,
            "stack": stack,
        }
        wp13_readers.write_json(out_dir / "summary.json", summary)
        return summary

    _, frozen = main_pass.load_frozen_items(config.datasets.frozen_stimuli)
    core_frames = sorted({it.frame_id for it in frozen if it.group == "core"})
    split = wp13_readers.write_frame_split(config.frame_split, core_frames)
    stages.append("frame_split")

    batch = _calibration_prompts(config, split["calibration"])
    conditions = build_conditions(
        wp13_readers.load_directions(directions_path), config
    )
    base_logits = None
    for condition in conditions:
        if not (stage_dir / f"{condition.name}.json").exists():
            if base_logits is None:
                base_logits = _baseline_logits(
                    model,
                    tokenizer,
                    checkpoint,
                    batch,
                    config,
                    stage_dir / "baseline_logits.npy",
                )
            _run_condition(
                model,
                tokenizer,
                checkpoint,
                condition,
                batch,
                config,
                stage_dir,
                base_logits,
            )
        stages.append(condition.name)

    summary = _finalize(
        checkpoint, config, settings, batch, conditions, a0, stage_dir, stack
    )
    summary["stages_completed"] = stages
    wp13_readers.write_json(out_dir / "summary.json", summary)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    defaults = main_pass.DatasetPaths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="qwen3-8b",
        choices=tuple(
            key for key, cp in models.CHECKPOINTS.items() if cp.kind == "chat"
        ),
        help="Chat checkpoint key (default: qwen3-8b).",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path("data/wp13/pilot"),
        help="Output directory (default: data/wp13/pilot).",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow downloading the pinned HF checkpoint.",
    )
    parser.add_argument("--gpu-memory", default="21GiB", help="GPU 0 cap.")
    parser.add_argument("--cpu-memory", default="40GiB", help="CPU cap.")
    parser.add_argument(
        "--batch-size",
        type=loading.positive_int,
        default=64,
        help="Prompts per forward or generation batch (default: 64).",
    )
    parser.add_argument(
        "--projections",
        type=pathlib.Path,
        default=None,
        help="Saved projections.npz (default: data/main_pass/<model>/).",
    )
    parser.add_argument(
        "--frame-split",
        type=pathlib.Path,
        default=pathlib.Path("data/wp13/frame_split.json"),
        help="Frame split JSON (default: data/wp13/frame_split.json).",
    )
    parser.add_argument(
        "--scenarios", type=pathlib.Path, default=defaults.scenarios
    )
    parser.add_argument(
        "--frozen-stimuli", type=pathlib.Path, default=defaults.frozen_stimuli
    )
    parser.add_argument(
        "--emobank", type=pathlib.Path, default=defaults.emobank
    )
    parser.add_argument(
        "--band",
        type=int,
        nargs="+",
        default=list(wp13_readers.DEFAULT_BAND),
        help="1-based steering band layers (default: 20 21 22 23 24).",
    )
    parser.add_argument(
        "--ablation-start",
        type=loading.positive_int,
        default=DEFAULT_ABLATION_START,
        help="First ablated layer, through the last (default: 20).",
    )
    parser.add_argument(
        "--k-values",
        type=float,
        nargs="+",
        default=list(DEFAULT_K_VALUES),
        help="w_fear steering levels in val SD units.",
    )
    parser.add_argument(
        "--random-k-values",
        type=float,
        nargs="+",
        default=list(DEFAULT_RANDOM_K_VALUES),
        help="Random-direction steering levels in val SD units.",
    )
    parser.add_argument(
        "--n-random",
        type=loading.positive_int,
        default=DEFAULT_N_RANDOM,
        help="Number of norm-matched random directions (default: 4).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=loading.positive_int,
        default=96,
        help="Greedy generation length (default: 96).",
    )
    return parser


def _k_values_error(values: abc.Sequence[float]) -> str | None:
    if any(k == 0 for k in values):
        return "k = 0 is not allowed (zero is the baseline)."
    labels = [_k_label(k) for k in values]
    if len(set(labels)) != len(labels):
        return f"duplicate k values {list(values)} (condition labels {labels})."
    return None


def _config_payload(
    config: PilotConfig,
    checkpoint: models.Checkpoint,
    inputs: abc.Mapping[str, pathlib.Path],
) -> dict[str, Any]:
    spec = stimuli.load_stimuli(config.datasets.frozen_stimuli)
    payload = {
        "model": checkpoint.key,
        "revision": checkpoint.revision,
        "band": list(config.band),
        "ablation_start": config.ablation_start,
        "k_values": [float(k) for k in config.k_values],
        "random_k_values": [float(k) for k in config.random_k_values],
        "n_random": config.n_random,
        "max_new_tokens": config.max_new_tokens,
        "batch_size": config.batch_size,
        "a0_batch_size": config.a0_batch_size,
        "gate_prompts_per_frame": len(wp13_readout.GATE_CELLS)
        * len(spec.gate_questions)
        * len(gate.ORDERS),
        "seeds": {
            "frame_split": wp13_readers.FRAME_SPLIT_SEED,
            "random_directions": RANDOM_DIRECTION_SEED,
        },
        "inputs": {
            **{key: str(path) for key, path in inputs.items()},
            "frame_split": str(config.frame_split),
        },
        "input_sha256": {
            key: main_pass._sha256_file(path) for key, path in inputs.items()
        },
    }
    return json.loads(wp13_readers.strict_dumps(payload))


def main(argv: abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint for the WP13 Stage 0 pilot.

    Every input check runs before the weights load: k values, input files,
    the main pass ``summary.json`` next to the projections, layer ranges, the
    ``config.json`` of an existing output directory, and the resource guard.

    Args:
        argv: Optional command-line arguments without the program name.

    Returns:
        Zero on success, 1 when the resource guard refuses, or
        ``A0_FAILED_EXIT`` when the A0 check fails.

    Raises:
        SystemExit: With code 2 when an input check fails.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    for flag, values in (
        ("--k-values", args.k_values),
        ("--random-k-values", args.random_k_values),
    ):
        error = _k_values_error(values)
        if error is not None:
            parser.error(f"{flag}: {error}")
    checkpoint = models.CHECKPOINTS[args.model]
    projections = (
        args.projections
        or pathlib.Path("data/main_pass") / checkpoint.key / "projections.npz"
    )
    main_summary_path = projections.parent / "summary.json"
    inputs = {
        "scenarios": args.scenarios,
        "frozen_stimuli": args.frozen_stimuli,
        "emobank": args.emobank,
        "projections": projections,
        "main_pass_summary": main_summary_path,
    }
    missing = [
        f"{key} ({path})" for key, path in inputs.items() if not path.is_file()
    ]
    if missing:
        parser.error(f"missing input files: {', '.join(missing)}")
    main_summary = json.loads(main_summary_path.read_text(encoding="utf-8"))
    if not {"batch_size", "num_layers"} <= set(main_summary):
        parser.error(f"{main_summary_path} lacks batch_size or num_layers.")
    num_layers = int(main_summary["num_layers"])
    if any(not 1 <= layer <= num_layers for layer in args.band):
        parser.error(f"--band {args.band} outside 1..{num_layers}.")
    if not args.ablation_start <= num_layers:
        parser.error(
            f"--ablation-start {args.ablation_start} outside 1..{num_layers}."
        )
    config = PilotConfig(
        out_dir=args.out_dir,
        projections=projections,
        frame_split=args.frame_split,
        datasets=dataclasses.replace(
            main_pass.DatasetPaths(),
            scenarios=args.scenarios,
            frozen_stimuli=args.frozen_stimuli,
            emobank=args.emobank,
        ),
        band=tuple(args.band),
        ablation_start=args.ablation_start,
        k_values=tuple(args.k_values),
        random_k_values=tuple(args.random_k_values),
        n_random=args.n_random,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        a0_batch_size=int(main_summary["batch_size"]),
    )
    settings = _config_payload(config, checkpoint, inputs)
    try:
        wp13_readers.write_or_verify_json(
            config.out_dir / "config.json", settings
        )
    except ValueError as error:
        parser.error(
            f"{error} Use a new --out-dir or restore the original settings "
            "and inputs."
        )
    if loading.check_resource_guard() is not None:
        return 1
    model, tokenizer = loading.load_checkpoint(
        checkpoint,
        allow_download=args.allow_download,
        max_memory={0: args.gpu_memory, "cpu": args.cpu_memory},
    )
    summary = run_pilot(model, tokenizer, checkpoint, config, settings)
    return 0 if summary["a0"]["passed"] else A0_FAILED_EXIT


if __name__ == "__main__":
    raise SystemExit(main())
