"""Captures chat residual activations at two named read positions."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import pathlib
import sys
import time
from collections import abc
from typing import TYPE_CHECKING, Any

from llm_fear import e1_capture, e1_data, loading, models

if TYPE_CHECKING:
    import numpy as np
    import torch
    import transformers

READ_POSITIONS: tuple[str, str] = ("prepared_response", "message_appraisal")
QWEN3_PREPARED_TOKEN_ID = 271
GEMMA3_PREPARED_TOKEN = "\n"
_ALLOWED_DTYPES: tuple[str, str] = ("bfloat16", "float32")


@dataclasses.dataclass(frozen=True)
class ReadPositions:
    """Token indices and vocabulary IDs for the two named chat read positions.

    Attributes:
        prepared_response: Unpadded index of the final generation-prompt token.
        message_appraisal: Unpadded index of the last user-message token.
        length: Total unpadded token count of the rendered prompt.
        prepared_response_token_id: Vocabulary ID at ``prepared_response``.
        message_appraisal_token_id: Vocabulary ID at ``message_appraisal``.
    """

    prepared_response: int
    message_appraisal: int
    length: int
    prepared_response_token_id: int
    message_appraisal_token_id: int


def _require_chat_checkpoint(checkpoint: models.Checkpoint) -> None:
    if checkpoint.kind != "chat":
        raise ValueError(
            f"Pilot capture supports chat checkpoints only, got "
            f"{checkpoint.key!r} ({checkpoint.kind})."
        )


def _find_all_occurrences(haystack: str, needle: str) -> list[int]:
    positions: list[int] = []
    start = 0
    while True:
        idx = haystack.find(needle, start)
        if idx == -1:
            return positions
        positions.append(idx)
        start = idx + 1


def _probe_template_frame(
    checkpoint: models.Checkpoint,
    tokenizer: transformers.PreTrainedTokenizerBase,
    rendered: str,
    message: str,
) -> tuple[str, str] | None:
    from llm_fear import prompts

    for attempt in range(8):
        sentinel = f"LLMFEARMSGPROBE{attempt}END"
        if sentinel in rendered or sentinel in message:
            continue
        probe_rendered = prompts.render_prompt(checkpoint, tokenizer, sentinel)
        hits = _find_all_occurrences(probe_rendered, sentinel)
        if len(hits) != 1:
            return None
        prefix = probe_rendered[: hits[0]]
        suffix = probe_rendered[hits[0] + len(sentinel) :]
        return prefix, suffix
    return None


def _locate_message_span(
    checkpoint: models.Checkpoint,
    tokenizer: transformers.PreTrainedTokenizerBase,
    rendered: str,
    message: str,
) -> tuple[int, int]:
    """Locates the character span ``(start, end)`` of message in rendered."""
    if not message.strip():
        raise ValueError("User message must contain non-whitespace text.")

    occurrences = _find_all_occurrences(rendered, message)
    if len(occurrences) == 1:
        start = occurrences[0]
        return start, start + len(message)

    frame = _probe_template_frame(checkpoint, tokenizer, rendered, message)
    if frame is not None:
        prefix, suffix = frame
        if (
            rendered.startswith(prefix)
            and rendered.endswith(suffix)
            and len(prefix) + len(suffix) <= len(rendered)
        ):
            inner_start = len(prefix)
            inner_end = len(rendered) - len(suffix)
            inner = rendered[inner_start:inner_end]
            if inner == message or inner == message.strip():
                return inner_start, inner_end

    raise ValueError("Could not locate user message in rendered chat prompt.")


def locate_read_positions(
    checkpoint: models.Checkpoint,
    tokenizer: transformers.PreTrainedTokenizerBase,
    message: str,
) -> ReadPositions:
    """Finds both named read-position token indices for a chat prompt.

    Renders ``message`` with ``prompts.render_prompt`` and maps the character
    offsets of ``message`` inside the rendered string to token indices, never
    relying on a fixed offset from the end of the prompt.

    Args:
        checkpoint: Chat checkpoint from ``models.CHECKPOINTS``.
        tokenizer: Fast tokenizer supporting ``return_offsets_mapping=True``.
        message: Raw user message text.

    Returns:
        ``ReadPositions`` with unpadded token indices, total length, and the
        vocabulary token IDs at both read positions.

    Raises:
        ValueError: If ``checkpoint`` is not a chat checkpoint, ``message`` is
            empty or cannot be located in the rendered prompt, the tokenizer
            lacks offset mappings, the Qwen3 final token is not ID 271, the
            Gemma 3 final token is not a newline, or ``message_appraisal`` does
            not precede ``prepared_response``.
    """
    from llm_fear import prompts

    _require_chat_checkpoint(checkpoint)
    rendered = prompts.render_prompt(checkpoint, tokenizer, message)
    msg_start, msg_end = _locate_message_span(
        checkpoint, tokenizer, rendered, message
    )

    try:
        encoded = tokenizer(
            rendered,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
    except NotImplementedError as error:
        raise ValueError(
            "Tokenizer must support offset_mapping to locate read positions."
        ) from error

    input_ids = list(encoded["input_ids"])
    offsets = encoded.get("offset_mapping")
    if not input_ids or offsets is None or len(offsets) != len(input_ids):
        raise ValueError(
            "Tokenizer did not return valid input_ids and offset_mapping."
        )

    prepared_idx = len(input_ids) - 1
    prepared_id = int(input_ids[prepared_idx])
    if checkpoint.family == "qwen3" and prepared_id != QWEN3_PREPARED_TOKEN_ID:
        raise ValueError(
            f"Expected Qwen3 final token ID {QWEN3_PREPARED_TOKEN_ID}, "
            f"got {prepared_id}."
        )
    if checkpoint.family == "gemma3":
        prepared_text = tokenizer.decode(
            [prepared_id], skip_special_tokens=False
        )
        if prepared_text != GEMMA3_PREPARED_TOKEN:
            raise ValueError(
                f"Expected Gemma 3 final token {GEMMA3_PREPARED_TOKEN!r}, "
                f"got {prepared_text!r} (ID {prepared_id})."
            )

    overlapping = [
        idx
        for idx, (tok_start, tok_end) in enumerate(offsets)
        if tok_start < tok_end and tok_start < msg_end and tok_end > msg_start
    ]
    if not overlapping:
        raise ValueError(
            "Could not locate any user-message tokens in rendered prompt."
        )

    appraisal_idx = overlapping[-1]
    if appraisal_idx >= prepared_idx:
        raise ValueError(
            "Message-appraisal token must precede prepared-response token."
        )

    return ReadPositions(
        prepared_response=prepared_idx,
        message_appraisal=appraisal_idx,
        length=len(input_ids),
        prepared_response_token_id=prepared_id,
        message_appraisal_token_id=int(input_ids[appraisal_idx]),
    )


def _extract_positions(
    output: Any,
    row_indices: torch.Tensor,
    pos_indices: torch.Tensor,
) -> torch.Tensor:
    """Extracts and clones two token states per row from a layer hook output.

    Args:
        output: Layer forward output tensor or tuple whose first element is the
            hidden-state tensor of shape ``(batch, seq_len, hidden)``.
        row_indices: Tensor of shape ``(batch, 1)`` indexing batch rows.
        pos_indices: Tensor of shape ``(batch, 2)`` indexing sequence columns.

    Returns:
        Cloned tensor of shape ``(batch, 2, hidden)``.
    """
    hidden = output[0] if isinstance(output, tuple) else output
    return hidden[row_indices, pos_indices, :].clone()


def capture_positions(
    model: transformers.PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    positions: torch.Tensor,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Collects pre-final-norm decoder states at two positions per prompt.

    Uses the same decoder layer set and order as ``capture.capture_last_token``
    and bypasses the language-modeling head.

    Args:
        model: Supported decoder model in evaluation mode.
        input_ids: Non-empty rank-two tensor of token IDs.
        attention_mask: Binary left-padded attention mask matching
            ``input_ids``.
        positions: Integer tensor of shape ``(batch, 2)`` giving padded column
            indices ``(prepared_response, message_appraisal)`` for each row.
        device: Forward input device; defaults to ``input_ids.device``.

    Returns:
        A float32 CPU tensor of shape ``(batch, 2, layers, hidden)``.

    Raises:
        ValueError: If input shapes, attention mask padding, position bounds,
            or the decoder architecture are invalid.
    """
    import torch

    from llm_fear import capture

    with torch.inference_mode():
        if (
            input_ids.ndim != 2
            or attention_mask.shape != input_ids.shape
            or not input_ids.numel()
        ):
            raise ValueError(
                "Input IDs and mask must have the same non-empty 2D shape."
            )
        mask_cpu = attention_mask.cpu()
        if (
            not ((mask_cpu == 0) | (mask_cpu == 1)).all()
            or not mask_cpu[:, -1].all()
            or (mask_cpu[:, :-1] > mask_cpu[:, 1:]).any()
        ):
            raise ValueError(
                "Expected a left-padded attention mask with active tokens."
            )

        batch_size, seq_len = input_ids.shape
        pos_cpu = positions.cpu()
        if (
            pos_cpu.ndim != 2
            or pos_cpu.shape != (batch_size, len(READ_POSITIONS))
            or pos_cpu.dtype.is_floating_point
            or pos_cpu.dtype == torch.bool
        ):
            raise ValueError(
                f"Expected integer positions of shape ({batch_size}, 2), "
                f"got {tuple(pos_cpu.shape)} ({pos_cpu.dtype})."
            )
        pos_cpu = pos_cpu.long()
        if (pos_cpu < 0).any() or (pos_cpu >= seq_len).any():
            raise ValueError(
                f"Read positions out of bounds for sequence length {seq_len}."
            )
        row_cpu = torch.arange(batch_size, dtype=torch.long).unsqueeze(1)
        if not (mask_cpu[row_cpu, pos_cpu] == 1).all():
            raise ValueError("All read positions must point to active tokens.")

        paths = capture._DECODER_MODULES.get(model.config.model_type)
        if paths is None:
            raise ValueError(f"Unsupported decoder: {model.config.model_type}")
        backbone_path, layer_path = paths
        backbone = model.get_submodule(backbone_path)
        layers = backbone.get_submodule(layer_path)

        captured: list[torch.Tensor] = []
        indices_by_device: dict[
            torch.device, tuple[torch.Tensor, torch.Tensor]
        ] = {}
        position_ids = (mask_cpu.long().cumsum(dim=-1) - 1).clamp_min(0)
        target_device = input_ids.device if device is None else device

        def save(
            _module: torch.nn.Module,
            _inputs: tuple[object, ...],
            output: capture.LayerOutput,
        ) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            hidden_device = hidden.device
            pair = indices_by_device.get(hidden_device)
            if pair is None:
                pair = (row_cpu.to(hidden_device), pos_cpu.to(hidden_device))
                indices_by_device[hidden_device] = pair
            captured.append(_extract_positions(output, pair[0], pair[1]))

        with contextlib.ExitStack() as hooks:
            for layer in layers:
                hooks.callback(layer.register_forward_hook(save).remove)
            backbone(
                input_ids=input_ids.to(target_device),
                attention_mask=mask_cpu.to(target_device),
                position_ids=position_ids.to(target_device),
                use_cache=False,
            )

        if len({state.device for state in captured}) > 1:
            captured = [state.cpu() for state in captured]
        return torch.stack(captured, dim=2).to(
            device="cpu", dtype=torch.float32
        )


def capture_texts(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    texts: abc.Sequence[str],
    *,
    batch_size: int,
    positions: abc.Sequence[ReadPositions] | None = None,
) -> np.ndarray:
    """Captures both chat read positions across all layers for a sequence.

    Args:
        model: Loaded chat model in evaluation mode.
        tokenizer: Fast tokenizer for ``checkpoint``.
        checkpoint: Chat checkpoint determining prompt policy.
        texts: Ordered raw user messages to render and capture.
        batch_size: Positive number of prompts per forward pass.
        positions: Optional precomputed ``ReadPositions`` aligned with
            ``texts`` to avoid redundant tokenization.

    Returns:
        Float32 NumPy array of shape ``(len(texts), 2, layers, hidden)`` with
        axis 1 ordered as ``(prepared_response, message_appraisal)``.

    Raises:
        ValueError: If ``checkpoint`` is not a chat model, ``texts`` is empty,
            ``batch_size`` is not positive, ``positions`` length mismatches
            ``texts``, or encoded tokens disagree with located positions.
    """
    import numpy as np
    import torch

    from llm_fear import prompts

    _require_chat_checkpoint(checkpoint)
    if not texts or batch_size < 1:
        raise ValueError("Capture requires texts and a positive batch size.")

    resolved_positions = (
        [locate_read_positions(checkpoint, tokenizer, text) for text in texts]
        if positions is None
        else list(positions)
    )
    if len(resolved_positions) != len(texts):
        raise ValueError(
            "positions length must match texts length "
            f"({len(resolved_positions)} vs {len(texts)})."
        )

    device = loading.input_device(model)
    chunks: list[np.ndarray] = []
    for offset in range(0, len(texts), batch_size):
        batch_texts = texts[offset : offset + batch_size]
        batch_pos = resolved_positions[offset : offset + batch_size]
        encoded = prompts.encode_batch(checkpoint, tokenizer, batch_texts)
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        width = int(input_ids.shape[1])

        padded_rows: list[tuple[int, int]] = []
        for row_idx, pos in enumerate(batch_pos):
            active_len = int(attention_mask[row_idx].sum().item())
            if active_len != pos.length:
                raise ValueError(
                    f"Encoded length {active_len} disagrees with located "
                    f"length {pos.length} at batch row {row_idx}."
                )
            pad = width - active_len
            prep_col = pad + pos.prepared_response
            app_col = pad + pos.message_appraisal
            if (
                int(input_ids[row_idx, prep_col].item())
                != pos.prepared_response_token_id
            ):
                raise ValueError(
                    "Prepared-response token ID mismatch after left padding."
                )
            if (
                int(input_ids[row_idx, app_col].item())
                != pos.message_appraisal_token_id
            ):
                raise ValueError(
                    "Message-appraisal token ID mismatch after left padding."
                )
            padded_rows.append((prep_col, app_col))

        pos_tensor = torch.tensor(padded_rows, dtype=torch.long)
        states = capture_positions(
            model,
            input_ids,
            attention_mask,
            pos_tensor,
            device=device,
        )
        chunks.append(states.numpy())

    return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)


def _read_items_file(path: pathlib.Path) -> tuple[list[str], list[str], str]:
    """Reads and validates an items JSON list and computes its sha256 digest.

    Args:
        path: Path to a JSON list of objects with at least ``"id"`` and
            ``"text"`` string fields.

    Returns:
        Tuple of ordered item IDs, ordered item texts, and raw file sha256 hex.

    Raises:
        ValueError: If the JSON schema is invalid, empty, or has duplicate IDs.
    """
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"{path}: expected a non-empty JSON list of items.")

    ids: list[str] = []
    texts: list[str] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: item {index} must be a JSON object.")
        item_id = item.get("id")
        text = item.get("text")
        if (
            not isinstance(item_id, str)
            or not item_id
            or not isinstance(text, str)
            or not text
        ):
            raise ValueError(
                f"{path}: item {index} requires non-empty string 'id' and "
                "'text'."
            )
        if item_id in seen_ids:
            raise ValueError(f"{path}: duplicate item id {item_id!r}.")
        seen_ids.add(item_id)
        ids.append(item_id)
        texts.append(text)
    return ids, texts, digest


def _read_scenarios_file(
    path: pathlib.Path,
) -> tuple[tuple[e1_data.Scenario, ...], str]:
    """Loads all scenarios via ``e1_data.load_scenarios`` and hashes the file.

    Args:
        path: Path to ``emotion_scenarios.json``.

    Returns:
        Tuple of all loaded ``Scenario`` records (unfiltered) and sha256 hex.

    Raises:
        ValueError: If the scenarios file is malformed or contains no examples.
    """
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    scenarios = e1_data.load_scenarios(path)
    if not scenarios:
        raise ValueError(f"{path}: scenarios file contains no examples.")
    return scenarios, digest


def _peak_gpu_memory_gib(device: torch.device | None) -> float | None:
    import torch

    if device is None:
        return None
    return torch.cuda.max_memory_allocated(device) / 2**30


def _prompts_per_second(count: int, seconds: float) -> float | None:
    if seconds <= 0.0:
        return None
    return count / seconds


def _first_three_token_records(
    ids: abc.Sequence[str],
    positions: abc.Sequence[ReadPositions],
) -> list[dict[str, int | str]]:
    records: list[dict[str, int | str]] = []
    for prompt_id, pos in zip(ids[:3], positions[:3], strict=True):
        records.append(
            {
                "id": prompt_id,
                "length": pos.length,
                "prepared_response_index": pos.prepared_response,
                "prepared_response_token_id": pos.prepared_response_token_id,
                "message_appraisal_index": pos.message_appraisal,
                "message_appraisal_token_id": pos.message_appraisal_token_id,
            }
        )
    return records


def _timed_capture(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    texts: abc.Sequence[str],
    *,
    batch_size: int,
    positions: abc.Sequence[ReadPositions],
    gpu: torch.device | None,
) -> tuple[np.ndarray, float]:
    import torch

    if gpu is not None:
        torch.cuda.synchronize(gpu)
    start = time.perf_counter()
    acts = capture_texts(
        model,
        tokenizer,
        checkpoint,
        texts,
        batch_size=batch_size,
        positions=positions,
    )
    if gpu is not None:
        torch.cuda.synchronize(gpu)
    return acts, time.perf_counter() - start


def _input_report(
    path: pathlib.Path,
    ids: abc.Sequence[str],
    positions: abc.Sequence[ReadPositions],
    *,
    sha256: str,
    seconds: float,
) -> dict[str, Any]:
    lengths = [pos.length for pos in positions]
    return {
        "path": str(path.resolve()),
        "count": len(ids),
        "sha256": sha256,
        "seconds": seconds,
        "prompts_per_second": _prompts_per_second(len(ids), seconds),
        "max_prompt_tokens": max(lengths),
        "mean_prompt_tokens": sum(lengths) / len(lengths),
        "first_three_tokens": _first_three_token_records(ids, positions),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        choices=tuple(models.CHECKPOINTS),
        required=True,
        help="Pinned chat checkpoint key from models.py.",
    )
    parser.add_argument(
        "--dtype",
        choices=_ALLOWED_DTYPES,
        default="bfloat16",
        help="Weight dtype (bfloat16 or float32; float16 is rejected).",
    )
    parser.add_argument(
        "--items",
        type=pathlib.Path,
        required=True,
        metavar="PATH",
        help="JSON list of objects with at least 'id' and 'text'.",
    )
    parser.add_argument(
        "--scenarios",
        type=pathlib.Path,
        required=True,
        metavar="PATH",
        help="Exported emotion_scenarios.json loaded via e1_data.",
    )
    parser.add_argument(
        "--batch-size",
        type=loading.positive_int,
        default=64,
        help="Prompts per forward pass (default: 64).",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        required=True,
        metavar="DIR",
        help=(
            "Output directory for <checkpoint>.npz and <checkpoint>.npz.json."
        ),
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
    """Captures pilot items and all scenarios at both chat read positions.

    Args:
        argv: Command-line arguments without the program name.

    Returns:
        Zero after writing ``<out>/<checkpoint>.npz`` and its sidecar, one if
        the resource guard refuses, or two if the archive or sidecar already
        exists.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)

    checkpoint = models.CHECKPOINTS[args.checkpoint]
    if checkpoint.kind != "chat":
        parser.error(
            f"Checkpoint {checkpoint.key!r} is a base model; "
            "pilot capture supports chat checkpoints only."
        )

    out_dir: pathlib.Path = args.out
    npz_path = out_dir / f"{checkpoint.key}.npz"
    sidecar_path = npz_path.with_name(f"{npz_path.name}.json")
    existing = [path for path in (npz_path, sidecar_path) if path.exists()]
    if existing:
        existing_list = ", ".join(str(path) for path in existing)
        print(
            f"Refusing to overwrite existing output: {existing_list}",
            file=sys.stderr,
        )
        return 2

    if loading.check_resource_guard() is not None:
        return 1

    item_ids, item_texts, items_sha256 = _read_items_file(args.items)
    scenarios, scenarios_sha256 = _read_scenarios_file(args.scenarios)
    scenario_ids = [scenario.uid for scenario in scenarios]
    scenario_labels = [scenario.emotion for scenario in scenarios]
    scenario_splits = [scenario.split for scenario in scenarios]
    scenario_texts = [scenario.text for scenario in scenarios]

    max_memory: dict[int | str, str] = {
        0: args.gpu_memory,
        "cpu": args.cpu_memory,
    }
    load_start = time.perf_counter()
    model, tokenizer = loading.load_checkpoint(
        checkpoint,
        args.allow_download,
        max_memory,
        dtype=args.dtype,
    )
    load_seconds = time.perf_counter() - load_start

    import numpy as np
    import torch

    gpu = loading.cuda_device(model)
    item_positions = [
        locate_read_positions(checkpoint, tokenizer, text)
        for text in item_texts
    ]
    scenario_positions = [
        locate_read_positions(checkpoint, tokenizer, text)
        for text in scenario_texts
    ]

    if gpu is not None:
        torch.cuda.synchronize(gpu)
        torch.cuda.reset_peak_memory_stats(gpu)

    item_acts, items_seconds = _timed_capture(
        model,
        tokenizer,
        checkpoint,
        item_texts,
        batch_size=args.batch_size,
        positions=item_positions,
        gpu=gpu,
    )
    scenario_acts, scenarios_seconds = _timed_capture(
        model,
        tokenizer,
        checkpoint,
        scenario_texts,
        batch_size=args.batch_size,
        positions=scenario_positions,
        gpu=gpu,
    )

    peak_gpu_memory_gib = _peak_gpu_memory_gib(gpu)
    num_layers = int(item_acts.shape[2])
    hidden_size = int(item_acts.shape[3])

    out_dir.mkdir(parents=True, exist_ok=True)
    with npz_path.open("wb") as handle:
        np.savez_compressed(
            handle,
            item_ids=np.asarray(item_ids, dtype=str),
            item_acts=item_acts,
            scenario_ids=np.asarray(scenario_ids, dtype=str),
            scenario_labels=np.asarray(scenario_labels, dtype=str),
            scenario_splits=np.asarray(scenario_splits, dtype=str),
            scenario_acts=scenario_acts,
            positions=np.asarray(READ_POSITIONS, dtype=str),
        )

    all_lengths = [pos.length for pos in item_positions] + [
        pos.length for pos in scenario_positions
    ]
    total_seconds = items_seconds + scenarios_seconds
    items_entry = _input_report(
        args.items,
        item_ids,
        item_positions,
        sha256=items_sha256,
        seconds=items_seconds,
    )
    scenarios_entry = _input_report(
        args.scenarios,
        scenario_ids,
        scenario_positions,
        sha256=scenarios_sha256,
        seconds=scenarios_seconds,
    )
    sidecar = {
        "checkpoint": checkpoint.key,
        "repo_id": checkpoint.repo_id,
        "revision": checkpoint.revision,
        "dtype": e1_capture._loaded_dtype_name(model, checkpoint, args.dtype),
        "positions": list(READ_POSITIONS),
        "load_seconds": load_seconds,
        "max_memory": max_memory,
        "stack": loading.stack_info(gpu),
        "device_map_counts": loading.device_map_counts(model),
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "batch_size": args.batch_size,
        "throughput_prompts_per_second": _prompts_per_second(
            len(all_lengths), total_seconds
        ),
        "peak_gpu_memory_gib": peak_gpu_memory_gib,
        "max_prompt_tokens": max(all_lengths),
        "mean_prompt_tokens": sum(all_lengths) / len(all_lengths),
        "first_three_prompts": items_entry["first_three_tokens"],
        "inputs": {
            "items": items_entry,
            "scenarios": scenarios_entry,
        },
    }
    sidecar_path.write_text(
        json.dumps(sidecar, indent=2) + "\n", encoding="utf-8"
    )
    print(npz_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
