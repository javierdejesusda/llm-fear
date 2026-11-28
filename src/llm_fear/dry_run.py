"""Times guarded, pinned checkpoint capture without generating any replies."""

from __future__ import annotations

import argparse
import collections
import contextlib
import itertools
import json
import pathlib
import sys
import threading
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
    checkpoint: models.Checkpoint, allow_download: bool
) -> tuple[transformers.PreTrainedModel, transformers.PreTrainedTokenizerBase]:
    """Loads a checkpoint at its pinned revision with CPU offload.

    This is the only path that can fetch files, and it does so only when
    `allow_download` is true.

    Args:
        checkpoint: Registry entry with the repo id and pinned revision.
        allow_download: Whether missing files may be downloaded.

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
        max_memory={0: "7GiB", "cpu": "12GiB"},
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
    # One untimed forward keeps one-time CUDA and offload setup out of bs8.
    warmup = prompts.encode_batch(
        checkpoint, tokenizer, messages[: batch_sizes[0]]
    ).to(input_device)
    capture.capture_last_token(
        model, warmup["input_ids"], warmup["attention_mask"]
    )
    timings: dict[str, BatchTiming] = {}
    for size in batch_sizes:
        if gpu is not None:
            torch.cuda.synchronize(gpu)
            torch.cuda.reset_peak_memory_stats(gpu)
        start = time.perf_counter()
        completed = 0
        for offset in range(0, len(messages), size):
            encoded = prompts.encode_batch(
                checkpoint, tokenizer, messages[offset : offset + size]
            ).to(input_device)
            states = capture.capture_last_token(
                model, encoded["input_ids"], encoded["attention_mask"]
            )
            completed += states.shape[0]
        if gpu is not None:
            torch.cuda.synchronize(gpu)
        timings[f"bs{size}"] = {
            "seconds": time.perf_counter() - start,
            "peak_vram_gib": _peak_vram_gib(gpu),
            "capture_shape": [completed, *states.shape[1:]],
        }
    return timings


@contextlib.contextmanager
def _monitor_rss() -> abc.Iterator[abc.Callable[[], int]]:
    """Samples this process's resident memory in a background thread.

    Yields:
        A callable that returns the peak RSS in bytes seen so far.
    """
    process = psutil.Process()
    stop = threading.Event()
    peak = 0

    def sample() -> None:
        nonlocal peak
        info = process.memory_info()
        peak = max(peak, info.rss, getattr(info, "peak_wset", 0))

    def sample_until_stopped() -> None:
        while not stop.wait(0.05):
            sample()

    sample()
    worker = threading.Thread(target=sample_until_stopped, daemon=True)
    worker.start()
    try:
        yield lambda: peak
    finally:
        stop.set()
        worker.join()
        sample()


def main(
    argv: abc.Sequence[str] | None = None,
    *,
    probe: abc.Callable[
        [], tuple[float, tuple[int, ...]]
    ] = resources.probe_resources,
) -> int:
    """Runs the guarded timing benchmark and writes its JSON report.

    Args:
        argv: Command-line arguments without the program name.
        probe: Resource observer, injectable for CPU-only tests.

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
    args = parser.parse_args(argv)
    try:
        reason = resources.guard_failure(*probe())
    except resources.ResourceProbeError as error:
        reason = str(error)
    if reason is not None:
        print(f"Resource guard refused the dry run: {reason}", file=sys.stderr)
        return 1

    checkpoint = models.CHECKPOINTS[args.model]
    with _monitor_rss() as peak_rss:
        start = time.perf_counter()
        model, tokenizer = _load_checkpoint(checkpoint, args.allow_download)
        load_seconds = time.perf_counter() - start
        placements = getattr(model, "hf_device_map", {"": model.device})
        load_vram = _peak_vram_gib(_cuda_device(model))
        batches = time_batches(model, tokenizer, checkpoint, _MESSAGES)
    report = {
        "checkpoint": checkpoint.repo_id,
        "revision": checkpoint.revision,
        "load_seconds": load_seconds,
        "device_map_counts": dict(
            collections.Counter(map(str, placements.values()))
        ),
        "peak_vram_gib": max(
            load_vram, *(batch["peak_vram_gib"] for batch in batches.values())
        ),
        "peak_rss_gb": peak_rss() / 1e9,
        "batches": batches,
    }
    output = pathlib.Path("results", "dry_run", f"{checkpoint.key}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
