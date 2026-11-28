"""Shared checkpoint loading, device placement and guard helpers."""

from __future__ import annotations

import argparse
import collections
import sys
from typing import TYPE_CHECKING

from llm_fear import models, resources

if TYPE_CHECKING:
    import torch
    import transformers


def resolve_dtype(
    checkpoint: models.Checkpoint,
    dtype: torch.dtype | models.DType | str | None = None,
) -> torch.dtype:
    """Resolves a torch dtype override or falls back to the checkpoint policy.

    Args:
        checkpoint: Registry entry supplying the default dtype name.
        dtype: Explicit torch dtype, torch dtype name, or None for default.

    Returns:
        The resolved torch.dtype object.

    Raises:
        TypeError: If dtype is neither None, a string, nor a torch.dtype.
        ValueError: If a string dtype does not name a valid torch.dtype.
    """
    import torch

    if dtype is None:
        return getattr(torch, checkpoint.dtype)
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str):
        resolved = getattr(torch, dtype, None)
        if not isinstance(resolved, torch.dtype):
            raise ValueError(f"Unsupported dtype: {dtype!r}")
        return resolved
    raise TypeError(f"Unsupported dtype: {dtype!r}")


def load_checkpoint(
    checkpoint: models.Checkpoint,
    allow_download: bool,
    max_memory: dict[int | str, str],
    *,
    dtype: torch.dtype | models.DType | str | None = None,
) -> tuple[transformers.PreTrainedModel, transformers.PreTrainedTokenizerBase]:
    """Loads a checkpoint at its pinned revision, offloading past the caps.

    This is the only path that can fetch files, and it does so only when
    `allow_download` is true.

    Args:
        checkpoint: Registry entry with the repo id and pinned revision.
        allow_download: Whether missing files may be downloaded.
        max_memory: Accelerate memory caps for GPU 0 and the CPU.
        dtype: Optional torch dtype or dtype name overriding checkpoint.dtype.

    Returns:
        The model in eval mode and its tokenizer.

    Raises:
        TypeError: If dtype is neither None, a string, nor a torch.dtype.
        ValueError: If a string dtype does not name a valid torch.dtype.
    """
    import transformers

    resolved_dtype = resolve_dtype(checkpoint, dtype)
    options = {
        "revision": checkpoint.revision,
        "local_files_only": not allow_download,
    }
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        checkpoint.repo_id, **options
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        checkpoint.repo_id,
        dtype=resolved_dtype,
        device_map="auto",
        # Accelerate rewrites the caps in place; callers keep the input.
        max_memory=dict(max_memory),
        **options,
    )
    return model.eval(), tokenizer


def cuda_device(model: transformers.PreTrainedModel) -> torch.device | None:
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


def input_device(model: transformers.PreTrainedModel) -> torch.device:
    """Returns the device that receives input tensors for forwards.

    Args:
        model: A loaded model, possibly dispatched by accelerate.

    Returns:
        The embedding weight device, or the active CUDA/CPU device if meta.
    """
    import torch

    device = model.get_input_embeddings().weight.device
    if device.type == "meta":
        return cuda_device(model) or torch.device("cpu")
    return device


def device_map_counts(model: transformers.PreTrainedModel) -> dict[str, int]:
    """Counts modules placed on each device string.

    Args:
        model: A loaded model, possibly dispatched by accelerate.

    Returns:
        Mapping from device string to placed module count.
    """
    placements = getattr(model, "hf_device_map", {"": model.device})
    return dict(collections.Counter(map(str, placements.values())))


def stack_info(gpu: torch.device | None) -> dict[str, str | None]:
    """Collects GPU name and core library versions for a run report.

    Args:
        gpu: Active CUDA device, or None when running on CPU.

    Returns:
        Dictionary with gpu, torch, cuda and transformers version strings.
    """
    import torch
    import transformers

    return {
        "gpu": None if gpu is None else torch.cuda.get_device_name(gpu),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
    }


def loaded_dtype_name(
    model: transformers.PreTrainedModel,
    checkpoint: models.Checkpoint,
    dtype_override: str | None = None,
) -> str:
    """Returns the short dtype name actually loaded on the model.

    Args:
        model: Loaded model whose ``dtype`` attribute is inspected first.
        checkpoint: Registry entry supplying the fallback dtype name.
        dtype_override: Optional explicit dtype name used if the model exposes
            no ``dtype`` attribute.

    Returns:
        Short dtype name without any leading ``"torch."`` prefix.
    """
    model_dtype = getattr(model, "dtype", None)
    if model_dtype is not None:
        return str(model_dtype).removeprefix("torch.")
    return dtype_override or checkpoint.dtype


def peak_gpu_memory_gib(gpu: torch.device | None) -> float | None:
    """Returns peak allocated CUDA memory in GiB, or None on CPU.

    Args:
        gpu: Active CUDA device, or None when running on CPU.

    Returns:
        Peak allocated CUDA memory in GiB, or None when ``gpu`` is None.
    """
    if gpu is None:
        return None
    import torch

    return torch.cuda.max_memory_allocated(gpu) / 2**30


def positive_int(text: str) -> int:
    """Parses a strictly positive integer for argparse options.

    Args:
        text: Raw CLI argument string.

    Returns:
        Parsed integer greater than zero.

    Raises:
        argparse.ArgumentTypeError: If text is not a positive integer.
    """
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive integer")
    return value


def check_resource_guard() -> int | None:
    """Runs the admission guard and reports any refusal to stderr.

    Returns:
        Exit code 1 if refused, or None when resources pass the guard.
    """
    try:
        reason = resources.guard_failure(*resources.probe_resources())
    except resources.ResourceProbeError as error:
        reason = str(error)
    if reason is not None:
        print(f"Resource guard refused the dry run: {reason}", file=sys.stderr)
        return 1
    return None
