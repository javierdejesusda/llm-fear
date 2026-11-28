"""Times guarded, pinned checkpoint capture without generating any replies."""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import pathlib
import sys
import time
from collections import abc
from typing import TYPE_CHECKING, TypedDict

import psutil

from llm_fear import models, resources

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


def _load_checkpoint(
    checkpoint: models.Checkpoint,
    allow_download: bool,
    max_memory: dict[int | str, str],
) -> tuple[transformers.PreTrainedModel, transformers.PreTrainedTokenizerBase]:
    """Loads a checkpoint at its pinned revision, offloading past the caps.

    This is the only path that can fetch files, and it does so only when
    `allow_download` is true.

    Args:
        checkpoint: Registry entry with the repo id and pinned revision.
        allow_download: Whether missing files may be downloaded.
        max_memory: Accelerate memory caps for GPU 0 and the CPU.

    Returns:
        The model in eval mode and its tokenizer.
    """
    import torch
    import transformers

    options = {
        "revision": checkpoint.revision,
        "local_files_only": not allow_download,
    }
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        checkpoint.repo_id, **options
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        checkpoint.repo_id,
        dtype=getattr(torch, checkpoint.dtype),
        device_map="auto",
        # Accelerate rewrites the caps in place; the report keeps the input.
        max_memory=dict(max_memory),
        **options,
    )
    return model.eval(), tokenizer


def _cuda_device(model: transformers.PreTrainedModel) -> torch.device | None:
    """Returns the CUDA device that runs the forwards, if any.

    Args:
        model: A model, possibly dispatched by accelerate.

    Returns:
        The first CUDA device in the device map, or None on CPU.
    """
    import torch

    # The input embeddings can be offloaded even when CUDA runs the forwards.
    for placement in getattr(model, "hf_device_map", {}).values():
        if isinstance(placement, int):
            return torch.device("cuda", placement)
        if str(placement).startswith("cuda"):
            return torch.device(placement)
    return model.device if model.device.type == "cuda" else None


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
    batch_sizes: abc.Sequence[int] = (8, 32),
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
    gpu = _cuda_device(model)
    input_device = model.get_input_embeddings().weight.device
    if input_device.type == "meta":
        input_device = gpu or torch.device("cpu")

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


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive integer")
    return value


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
        type=_positive_int,
        nargs="+",
        default=[8, 32],
        help="Batch sizes to time; the prompts repeat until each size runs "
        "at least two full batches (default: 8 32).",
    )
    args = parser.parse_args(argv)
    try:
        reason = resources.guard_failure(*resources.probe_resources())
    except resources.ResourceProbeError as error:
        reason = str(error)
    if reason is not None:
        print(f"Resource guard refused the dry run: {reason}", file=sys.stderr)
        return 1

    checkpoint = models.CHECKPOINTS[args.model]
    max_memory: dict[int | str, str] = {
        0: args.gpu_memory,
        "cpu": args.cpu_memory,
    }
    start = time.perf_counter()
    model, tokenizer = _load_checkpoint(
        checkpoint, args.allow_download, max_memory
    )
    load_seconds = time.perf_counter() - start

    # First imported inside the timed load, as before; these only bind names.
    import torch
    import transformers

    placements = getattr(model, "hf_device_map", {"": model.device})
    gpu = _cuda_device(model)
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
        "stack": {
            "gpu": None if gpu is None else torch.cuda.get_device_name(gpu),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
        },
        "device_map_counts": dict(
            collections.Counter(map(str, placements.values()))
        ),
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
