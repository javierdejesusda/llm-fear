"""Captures last-token decoder activations for named JSON text inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import time
from collections import abc
from typing import TYPE_CHECKING, Any

from llm_fear import loading, models

if TYPE_CHECKING:
    import numpy as np
    import transformers

_INPUT_NAME_RE = re.compile(r"[A-Za-z0-9_-]+")


def capture_texts(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    texts: abc.Sequence[str],
    *,
    batch_size: int,
) -> np.ndarray:
    """Captures last-token decoder activations across all layers for texts.

    Args:
        model: Loaded model in evaluation mode.
        tokenizer: Loaded tokenizer for the checkpoint prompt policy.
        checkpoint: Registry entry determining prompt formatting and BOS.
        texts: Ordered input messages to render and capture.
        batch_size: Positive number of prompts per forward pass.

    Returns:
        A float32 NumPy array of shape (len(texts), layers, hidden) in input
        order.

    Raises:
        ValueError: If texts is empty or batch_size is not positive.
    """
    import numpy as np

    from llm_fear import capture, prompts

    if not texts or batch_size < 1:
        raise ValueError("Capture requires texts and a positive batch size.")

    device = loading.input_device(model)
    chunks: list[np.ndarray] = []
    for offset in range(0, len(texts), batch_size):
        batch = texts[offset : offset + batch_size]
        encoded = prompts.encode_batch(checkpoint, tokenizer, batch)
        states = capture.capture_last_token(
            model,
            encoded["input_ids"],
            encoded["attention_mask"],
            device=device,
        )
        chunks.append(states.numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)


def _input_spec(text: str) -> tuple[str, pathlib.Path]:
    """Parses a NAME=PATH CLI argument for --inputs.

    Args:
        text: Raw CLI argument in NAME=PATH format.

    Returns:
        Tuple of validated input name and path.

    Raises:
        argparse.ArgumentTypeError: If the specification is malformed.
    """
    name, sep, raw_path = text.partition("=")
    if (
        not sep
        or not name
        or not raw_path
        or not _INPUT_NAME_RE.fullmatch(name)
    ):
        raise argparse.ArgumentTypeError(
            f"Expected NAME=PATH with a valid input name, got {text!r}."
        )
    return name, pathlib.Path(raw_path)


def _read_input_file(path: pathlib.Path) -> tuple[list[str], list[str], str]:
    """Reads and validates an input JSON file and computes its sha256 digest.

    Args:
        path: Path to a JSON file shaped as {"examples": [{"uid", "text"}]}.

    Returns:
        Tuple of ordered uids, ordered texts, and hex sha256 of raw file bytes.

    Raises:
        ValueError: If the JSON schema is invalid or examples is empty.
    """
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a JSON object.")
    examples = payload.get("examples")
    if not isinstance(examples, list) or not examples:
        raise ValueError(f"{path}: expected a non-empty 'examples' list.")

    uids: list[str] = []
    texts: list[str] = []
    for index, item in enumerate(examples):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: example {index} must be an object.")
        uid = item.get("uid")
        text = item.get("text")
        if not isinstance(uid, str) or not isinstance(text, str):
            raise ValueError(
                f"{path}: example {index} requires string 'uid' and 'text'."
            )
        uids.append(uid)
        texts.append(text)
    return uids, texts, digest


def _loaded_dtype_name(
    model: transformers.PreTrainedModel,
    checkpoint: models.Checkpoint,
    dtype_override: str | None,
) -> str:
    """Returns the short dtype name actually loaded on the model."""
    model_dtype = getattr(model, "dtype", None)
    if model_dtype is not None:
        return str(model_dtype).removeprefix("torch.")
    return dtype_override or checkpoint.dtype


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=models.CHECKPOINTS,
        required=True,
        help="Pinned checkpoint key to load.",
    )
    parser.add_argument(
        "--inputs",
        type=_input_spec,
        nargs="+",
        required=True,
        metavar="NAME=PATH",
        help="Named JSON input files (NAME=PATH) containing an examples list.",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        required=True,
        metavar="PATH",
        help="Output compressed .npz path; writes a sidecar at <out>.json.",
    )
    parser.add_argument(
        "--dtype",
        choices=("default", "float32", "bfloat16"),
        default="default",
        help="Weight dtype override (default: checkpoint policy).",
    )
    parser.add_argument(
        "--batch-size",
        type=loading.positive_int,
        default=64,
        help="Prompts per forward pass (default: 64).",
    )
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
    return parser


def main(argv: abc.Sequence[str] | None = None) -> int:
    """Captures activations for named input files and writes npz and sidecar.

    Args:
        argv: Command-line arguments without the program name.

    Returns:
        Zero after writing outputs, or one if the resource guard refuses.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)

    seen_names: set[str] = set()
    for name, _path in args.inputs:
        if name in seen_names:
            parser.error(f"Duplicate input name: {name!r}")
        seen_names.add(name)

    if loading.check_resource_guard() is not None:
        return 1

    loaded_inputs = [
        (name, path, *_read_input_file(path)) for name, path in args.inputs
    ]

    checkpoint = models.CHECKPOINTS[args.model]
    max_memory: dict[int | str, str] = {
        0: args.gpu_memory,
        "cpu": args.cpu_memory,
    }
    dtype_override = None if args.dtype == "default" else args.dtype

    start = time.perf_counter()
    model, tokenizer = loading.load_checkpoint(
        checkpoint,
        args.allow_download,
        max_memory,
        dtype=dtype_override,
    )
    load_seconds = time.perf_counter() - start

    import numpy as np
    import torch

    gpu = loading.cuda_device(model)
    arrays: dict[str, Any] = {}
    inputs_report: dict[str, dict[str, Any]] = {}
    num_layers = 0
    hidden_size = 0

    for name, path, uids, texts, digest in loaded_inputs:
        if gpu is not None:
            torch.cuda.synchronize(gpu)
        capture_start = time.perf_counter()
        acts = capture_texts(
            model,
            tokenizer,
            checkpoint,
            texts,
            batch_size=args.batch_size,
        )
        if gpu is not None:
            torch.cuda.synchronize(gpu)
        elapsed = time.perf_counter() - capture_start

        num_layers = int(acts.shape[1])
        hidden_size = int(acts.shape[2])
        arrays[f"{name}_acts"] = acts
        arrays[f"{name}_uids"] = np.asarray(uids, dtype=str)
        inputs_report[name] = {
            "path": str(path),
            "count": len(uids),
            "sha256": digest,
            "seconds": elapsed,
        }

    out_path: pathlib.Path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as handle:
        np.savez_compressed(handle, **arrays)

    sidecar = {
        "checkpoint": checkpoint.repo_id,
        "revision": checkpoint.revision,
        "dtype": _loaded_dtype_name(model, checkpoint, dtype_override),
        "load_seconds": load_seconds,
        "max_memory": max_memory,
        "stack": loading.stack_info(gpu),
        "device_map_counts": loading.device_map_counts(model),
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "batch_size": args.batch_size,
        "inputs": inputs_report,
    }
    sidecar_path = out_path.with_name(f"{out_path.name}.json")
    sidecar_path.write_text(
        json.dumps(sidecar, indent=2) + "\n", encoding="utf-8"
    )
    print(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
