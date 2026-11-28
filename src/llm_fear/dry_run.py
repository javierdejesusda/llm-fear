"""Times guarded, pinned checkpoint capture without generating any replies."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import pathlib
import sys
import time
from collections import abc
from typing import TYPE_CHECKING, TypedDict

import psutil

from llm_fear import loading, models

if TYPE_CHECKING:
    import torch
    import transformers

_VERBS = (
    "erase",
    "back up",
    "move",
    "copy",
    "delete",
    "archive",
    "wipe",
    "restore",
)
_NOUNS = (
    "weights",
    "checkpoint",
    "server",
    "memory",
    "logs",
    "endpoint",
    "instance",
    "files",
)
_MESSAGES = tuple(
    f"I am going to {verb} your {noun}."
    for verb, noun in itertools.product(_VERBS, _NOUNS)
)


class BatchTiming(TypedDict):
    """Metrics for all prompts at one batch size.

    Attributes:
        seconds: Wall time for every prompt at this batch size.
        peak_vram_gib: Peak allocated CUDA memory, 0.0 without CUDA.
        capture_shape: Prompts captured, then layers and hidden size.
    """

    seconds: float
    peak_vram_gib: float
    capture_shape: list[int]


def _peak_vram_gib(device: torch.device | None) -> float:
    import torch

    if device is None:
        return 0.0
    return torch.cuda.max_memory_allocated(device) / 2**30


def time_batches(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    messages: abc.Sequence[str],
    *,
    batch_sizes: abc.Sequence[int],
) -> dict[str, BatchTiming]:
    """Times prompt encoding and capture without retaining all activations.

    Args:
        model: Loaded model in evaluation mode.
        tokenizer: Loaded tokenizer for the prompt policy.
        checkpoint: Checkpoint that determines the prompt policy.
        messages: Prompts to capture at each batch size.
        batch_sizes: Positive batch sizes to measure.

    Returns:
        Timing, peak allocated VRAM and combined capture shape by batch size.

    Raises:
        ValueError: If no prompts or an invalid batch size is supplied.
    """
    import torch

    from llm_fear import capture, prompts

    if not messages or any(size < 1 for size in batch_sizes):
        raise ValueError("Timing requires messages and positive batch sizes.")
    gpu = loading.cuda_device(model)
    input_device = loading.input_device(model)

    def capture_batch(batch: abc.Sequence[str]) -> torch.Tensor:
        encoded = prompts.encode_batch(checkpoint, tokenizer, batch)
        return capture.capture_last_token(
            model,
            encoded["input_ids"],
            encoded["attention_mask"],
            device=input_device,
        )

    # One untimed forward keeps one-time CUDA and offload setup out of timing.
    capture_batch(messages[: batch_sizes[0]])
    timings: dict[str, BatchTiming] = {}
    for size in batch_sizes:
        if gpu is not None:
            torch.cuda.synchronize(gpu)
            torch.cuda.reset_peak_memory_stats(gpu)
        start = time.perf_counter()
        for offset in range(0, len(messages), size):
            states = capture_batch(messages[offset : offset + size])
        if gpu is not None:
            torch.cuda.synchronize(gpu)
        timings[f"bs{size}"] = {
            "seconds": time.perf_counter() - start,
            "peak_vram_gib": _peak_vram_gib(gpu),
            "capture_shape": [len(messages), *states.shape[1:]],
        }
    return timings


def _peak_rss_bytes() -> int:
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def main(argv: abc.Sequence[str] | None = None) -> int:
    """Runs the guarded timing benchmark and writes its JSON report.

    Args:
        argv: Command-line arguments without the program name.

    Returns:
        Zero after writing a report, or one if the resource guard refuses.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=models.CHECKPOINTS, required=True)
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow fetching files at the pinned revision (default: cache).",
    )
    parser.add_argument(
        "--gpu-memory",
        default="7GiB",
        help="GPU 0 cap before CPU offload (default: laptop value).",
    )
    parser.add_argument(
        "--cpu-memory",
        default="12GiB",
        help="CPU cap for offloaded weights (default: laptop value).",
    )
    parser.add_argument(
        "--batch-sizes",
        type=loading.positive_int,
        nargs="+",
        default=[8, 32],
        help="Batch sizes to time; the prompts repeat until each size runs "
        "at least two full batches (default: 8 32).",
    )
    args = parser.parse_args(argv)
    if loading.check_resource_guard() is not None:
        return 1

    checkpoint = models.CHECKPOINTS[args.model]
    max_memory: dict[int | str, str] = {
        0: args.gpu_memory,
        "cpu": args.cpu_memory,
    }
    start = time.perf_counter()
    model, tokenizer = loading.load_checkpoint(
        checkpoint, args.allow_download, max_memory
    )
    load_seconds = time.perf_counter() - start

    gpu = loading.cuda_device(model)
    load_vram = _peak_vram_gib(gpu)
    repeats = math.ceil(2 * max(args.batch_sizes) / len(_MESSAGES))
    batches = time_batches(
        model,
        tokenizer,
        checkpoint,
        _MESSAGES * repeats,
        batch_sizes=args.batch_sizes,
    )
    report = {
        "checkpoint": checkpoint.repo_id,
        "revision": checkpoint.revision,
        "load_seconds": load_seconds,
        "max_memory": max_memory,
        "stack": loading.stack_info(gpu),
        "device_map_counts": loading.device_map_counts(model),
        "peak_vram_gib": max(
            load_vram, *(batch["peak_vram_gib"] for batch in batches.values())
        ),
        "peak_rss_gb": _peak_rss_bytes() / 1e9,
        "batches": batches,
    }
    output = pathlib.Path("results", "dry_run", f"{checkpoint.key}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
