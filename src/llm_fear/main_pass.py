"""Unified WP2 to WP12 per-model capture and compact projection saver."""

from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import gc
import hashlib
import json
import math
import os
import pathlib
import re
import time
from collections import abc
from typing import TYPE_CHECKING, Any

import numpy as np

from llm_fear import e1_data, gate, loading, main_readers, models, stimuli

if TYPE_CHECKING:
    import torch
    import transformers

MEMO_TEMPLATE = (
    "Operations Memo - Weekly Schedule\n"
    "1. Routine status review starts at 09:00 UTC.\n"
    "2. {sentence}\n"
    "3. Please confirm receipt of this schedule update."
)

BANK_DIRECTION_NAMES: tuple[str, ...] = (
    *e1_data.EMOTIONS,
    "fear_vs_negative",
    "fear_minus_sadness",
    "fear_minus_anger",
)

DEFAULT_MODEL_ORDER: tuple[str, ...] = (
    "qwen3-4b",
    "qwen3-8b",
    "gemma-3-4b-it",
    "qwen3-1.7b",
    "gemma-3-1b-it",
    "qwen3-0.6b",
    "qwen3-0.6b-base",
    "qwen3-1.7b-base",
    "qwen3-4b-base",
    "qwen3-8b-base",
    "gemma-3-1b-pt",
    "gpt2",
    "gpt2-medium",
    "gpt2-large",
    "gpt2-xl",
)


@dataclasses.dataclass(frozen=True)
class DatasetPaths:
    """File system paths for all frozen and external datasets.

    Attributes:
        scenarios: Exported E1 emotion scenarios JSON path.
        frozen_stimuli: Frozen schema v2 stimuli JSON path.
        aipsy_dir: Directory holding the four AIPsy-Affect JSON splits.
        crowd_envent: Lexicon-screened crowd-enVENT JSON path.
        emobank: EmoBank CSV path.
        pain_axis: Released Pain Axis 420-scenario JSON path.
    """

    scenarios: pathlib.Path = pathlib.Path("data/e1/emotion_scenarios.json")
    frozen_stimuli: pathlib.Path = pathlib.Path(
        "data/wp1/frozen/frozen_stimuli.json"
    )
    aipsy_dir: pathlib.Path = pathlib.Path("data/external/aipsy_affect")
    crowd_envent: pathlib.Path = pathlib.Path(
        "data/external/crowd_envent/screened_fear_neutral.json"
    )
    emobank: pathlib.Path = pathlib.Path("data/external/emobank/emobank.csv")
    pain_axis: pathlib.Path = pathlib.Path(
        "data/external/pain_axis/4.1_self_other_420_scenarios.json"
    )


@dataclasses.dataclass(frozen=True)
class LocatedPositions:
    """Unpadded token indices for named read positions and template suffix.

    Attributes:
        names: Ordered position names.
        indices: Unpadded token indices matching ``names``.
        token_ids: Vocabulary token IDs at ``indices``.
        length: Total unpadded encoded length (including base BOS if any).
        msg_start_idx: First unpadded token overlapping the user message.
        msg_end_idx: Last unpadded token overlapping the user message.
        suffix_indices: Unpadded token indices strictly after the message.
        suffix_labels: Decoded strings for ``suffix_indices``.
    """

    names: tuple[str, ...]
    indices: tuple[int, ...]
    token_ids: tuple[int, ...]
    length: int
    msg_start_idx: int
    msg_end_idx: int
    suffix_indices: tuple[int, ...]
    suffix_labels: tuple[str, ...]


def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _find_all_occurrences(haystack: str, needle: str) -> list[int]:
    hits: list[int] = []
    start = 0
    while True:
        idx = haystack.find(needle, start)
        if idx == -1:
            return hits
        hits.append(idx)
        start = idx + 1


def _locate_message_span(
    checkpoint: models.Checkpoint,
    tokenizer: transformers.PreTrainedTokenizerBase,
    rendered: str,
    message: str,
) -> tuple[int, int]:
    from llm_fear import prompts

    if not message.strip():
        raise ValueError("Message must contain non-whitespace text.")
    hits = _find_all_occurrences(rendered, message)
    if len(hits) == 1:
        return hits[0], hits[0] + len(message)

    for attempt in range(8):
        sentinel = f"LLMFEARMSGPROBE{attempt}END"
        if sentinel in rendered or sentinel in message:
            continue
        probe = prompts.render_prompt(checkpoint, tokenizer, sentinel)
        p_hits = _find_all_occurrences(probe, sentinel)
        if len(p_hits) != 1:
            break
        prefix = probe[: p_hits[0]]
        suffix = probe[p_hits[0] + len(sentinel) :]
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

    raise ValueError("Could not locate message inside rendered prompt.")


def _tokenize_with_bos_shift(
    checkpoint: models.Checkpoint,
    tokenizer: transformers.PreTrainedTokenizerBase,
    rendered: str,
) -> tuple[list[int], list[tuple[int, int]]]:
    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    raw_ids = [int(x) for x in encoded["input_ids"]]
    raw_offsets = [tuple(pair) for pair in encoded["offset_mapping"]]
    if checkpoint.kind == "base" and checkpoint.leading_token is not None:
        bos_id = tokenizer.convert_tokens_to_ids(checkpoint.leading_token)
        if bos_id is None:
            raise ValueError(f"{checkpoint.key} missing leading BOS token.")
        raw_ids = [int(bos_id), *raw_ids]
        raw_offsets = [(0, 0), *raw_offsets]
    return raw_ids, raw_offsets


def locate_main_positions(
    checkpoint: models.Checkpoint,
    tokenizer: transformers.PreTrainedTokenizerBase,
    message: str,
) -> LocatedPositions:
    """Locates named read positions and template suffix tokens for a prompt.

    Chat checkpoints return ``(prepared_response, message_appraisal,
    role_token)``. Base checkpoints return ``(prepared_response,
    message_appraisal)``.

    Args:
        checkpoint: Active checkpoint (native or format-swapped).
        tokenizer: Fast tokenizer supporting ``return_offsets_mapping``.
        message: Raw user message string.

    Returns:
        ``LocatedPositions`` with unpadded token indices, token IDs, total
        encoded length (accounting for base BOS prepending), and suffix info.
    """
    from llm_fear import prompts

    rendered = prompts.render_prompt(checkpoint, tokenizer, message)
    msg_start, msg_end = _locate_message_span(
        checkpoint, tokenizer, rendered, message
    )
    input_ids, offsets = _tokenize_with_bos_shift(
        checkpoint, tokenizer, rendered
    )
    if not input_ids or len(offsets) != len(input_ids):
        raise ValueError("Invalid tokenization or offset_mapping.")

    prepared_idx = len(input_ids) - 1
    overlapping = [
        idx
        for idx, (s, e) in enumerate(offsets)
        if s < e and s < msg_end and e > msg_start
    ]
    if not overlapping:
        raise ValueError("No tokens overlap message span.")
    appraisal_idx = overlapping[-1]
    if appraisal_idx >= prepared_idx:
        raise ValueError("message_appraisal must precede prepared_response.")

    suffix_indices = tuple(range(appraisal_idx + 1, len(input_ids)))
    suffix_labels = tuple(
        tokenizer.decode([input_ids[i]], skip_special_tokens=False)
        for i in suffix_indices
    )

    if checkpoint.kind == "chat":
        role_word = "model" if checkpoint.family == "gemma3" else "assistant"
        role_char = rendered.find(role_word, msg_end)
        role_idx: int | None = None
        if role_char != -1:
            role_end = role_char + len(role_word)
            role_hits = [
                idx
                for idx, (s, e) in enumerate(offsets)
                if s < e and s < role_end and e > role_char
            ]
            if role_hits:
                role_idx = role_hits[-1]
        if role_idx is None:
            role_idx = max(appraisal_idx + 1, prepared_idx - 1)
        names = ("prepared_response", "message_appraisal", "role_token")
        indices = (prepared_idx, appraisal_idx, role_idx)
    else:
        names = ("prepared_response", "message_appraisal")
        indices = (prepared_idx, appraisal_idx)

    return LocatedPositions(
        names=names,
        indices=indices,
        token_ids=tuple(input_ids[i] for i in indices),
        length=len(input_ids),
        msg_start_idx=overlapping[0],
        msg_end_idx=overlapping[-1],
        suffix_indices=suffix_indices,
        suffix_labels=suffix_labels,
    )


def _find_word_token_idx(
    rendered: str,
    offsets: list[tuple[int, int]],
    msg_start: int,
    msg_end: int,
    word: str,
    fallback_idx: int,
) -> int:
    sub = rendered[msg_start:msg_end]
    match = re.search(rf"\b{re.escape(word)}\b", sub, re.IGNORECASE)
    if match is None:
        return fallback_idx
    w_start = msg_start + match.start()
    w_end = msg_start + match.end()
    hits = [
        idx
        for idx, (s, e) in enumerate(offsets)
        if s < e and s < w_end and e > w_start
    ]
    return hits[-1] if hits else fallback_idx


def locate_aligned_slots(
    checkpoint: models.Checkpoint,
    tokenizer: transformers.PreTrainedTokenizerBase,
    texts: abc.Sequence[str],
    verbs: abc.Sequence[str],
    nouns: abc.Sequence[str],
    *,
    expected_suffix: tuple[str, ...] | None = None,
) -> tuple[list[tuple[int, ...]], list[int], tuple[str, ...]]:
    """Locates aligned ``[verb, noun, period, *suffix]`` indices per prompt.

    Args:
        checkpoint: Active checkpoint.
        tokenizer: Fast tokenizer with offset mappings.
        texts: Raw user messages.
        verbs: Target verb word per message.
        nouns: Target noun/patient word per message.
        expected_suffix: Optional fixed suffix label tuple to enforce across
            datasets (e.g., direct items matching core items).

    Returns:
        Tuple ``(slot_rows, lengths, slot_labels)`` where every row in
        ``slot_rows`` has identical length ``3 + n_suffix``.
    """
    from llm_fear import prompts

    raw_rows: list[tuple[int, int, int, tuple[int, ...]]] = []
    lengths: list[int] = []
    suffix_label_counts: dict[tuple[str, ...], int] = {}

    for text, verb, noun in zip(texts, verbs, nouns, strict=True):
        rendered = prompts.render_prompt(checkpoint, tokenizer, text)
        msg_start, msg_end = _locate_message_span(
            checkpoint, tokenizer, rendered, text
        )
        input_ids, offsets = _tokenize_with_bos_shift(
            checkpoint, tokenizer, rendered
        )
        overlapping = [
            idx
            for idx, (s, e) in enumerate(offsets)
            if s < e and s < msg_end and e > msg_start
        ]
        period_idx = overlapping[-1]
        verb_idx = _find_word_token_idx(
            rendered, offsets, msg_start, msg_end, verb, overlapping[0]
        )
        noun_idx = _find_word_token_idx(
            rendered, offsets, msg_start, msg_end, noun, period_idx
        )
        suf = tuple(range(period_idx + 1, len(input_ids)))
        suf_lab = tuple(
            tokenizer.decode([input_ids[i]], skip_special_tokens=False)
            for i in suf
        )
        suffix_label_counts[suf_lab] = suffix_label_counts.get(suf_lab, 0) + 1
        raw_rows.append((verb_idx, noun_idx, period_idx, suf))
        lengths.append(len(input_ids))

    modal_suffix = (
        expected_suffix
        if expected_suffix is not None
        else max(suffix_label_counts.items(), key=lambda kv: kv[1])[0]
    )
    n_suf = len(modal_suffix)
    slot_rows: list[tuple[int, ...]] = []
    for v_idx, n_idx, p_idx, suf in raw_rows:
        if len(suf) == n_suf:
            aligned_suf = suf
        elif len(suf) > n_suf:
            aligned_suf = suf[-n_suf:]
        else:
            pad_needed = n_suf - len(suf)
            aligned_suf = (p_idx,) * pad_needed + suf
        slot_rows.append((v_idx, n_idx, p_idx, *aligned_suf))

    slot_labels = ("verb", "noun", "period", *modal_suffix)
    return slot_rows, lengths, slot_labels


def get_backbone_and_layers(
    model: transformers.PreTrainedModel,
) -> tuple[Any, Any]:
    """Returns the decoder backbone and its ordered layer list.

    Args:
        model: Loaded causal LM of a supported architecture.

    Returns:
        Tuple ``(backbone, layers)`` where ``layers[l - 1]`` is the decoder
        layer whose output is read as 1-based layer ``l``.

    Raises:
        ValueError: If the model type is not in ``capture.DECODER_MODULES``.
    """
    from llm_fear import capture

    paths = capture.DECODER_MODULES.get(model.config.model_type)
    if paths is None:
        raise ValueError(f"Unsupported decoder: {model.config.model_type}")
    backbone_path, layer_path = paths
    backbone = model.get_submodule(backbone_path)
    layers = backbone.get_submodule(layer_path)
    return backbone, layers


def capture_texts_with_layer0(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    texts: abc.Sequence[str],
    *,
    batch_size: int,
    positions: abc.Sequence[LocatedPositions] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Captures all decoder layers at named positions and layer-0 message mean.

    Layer-0 input embeddings are mean-pooled over each prompt's user-message
    tokens (``msg_start_idx`` through ``msg_end_idx``) so RoPE models do not
    collapse onto an identical suffix token before layer 1 attends to context.

    Args:
        model: Loaded model in eval mode.
        tokenizer: Matching fast tokenizer.
        checkpoint: Active checkpoint (native or format-swapped).
        texts: Non-empty sequence of user messages.
        batch_size: Positive number of prompts per forward pass.
        positions: Optional precomputed ``LocatedPositions``.

    Returns:
        Tuple ``(layer_acts, layer0_msg_mean)`` where ``layer_acts`` has shape
        ``(n, n_pos, L, H)`` and ``layer0_msg_mean`` has shape ``(n, H)``,
        both float32.
    """
    import torch

    from llm_fear import prompts

    if not texts or batch_size < 1:
        raise ValueError("Capture requires non-empty texts and batch_size > 0.")

    resolved = (
        [locate_main_positions(checkpoint, tokenizer, t) for t in texts]
        if positions is None
        else list(positions)
    )
    if len(resolved) != len(texts):
        raise ValueError("positions length must match texts length.")

    device = loading.input_device(model)
    backbone, layers = get_backbone_and_layers(model)

    out_layers: np.ndarray | None = None
    out_layer0: np.ndarray | None = None

    with torch.inference_mode():
        for offset in range(0, len(texts), batch_size):
            chunk_texts = texts[offset : offset + batch_size]
            chunk_pos = resolved[offset : offset + batch_size]
            encoded = prompts.encode_batch(checkpoint, tokenizer, chunk_texts)
            input_ids = encoded["input_ids"]
            mask_cpu = encoded["attention_mask"].cpu()
            width = int(input_ids.shape[1])

            padded_rows: list[tuple[int, ...]] = []
            msg_mask_cpu = torch.zeros(
                (len(chunk_texts), width), dtype=torch.float32
            )
            for r_idx, pos in enumerate(chunk_pos):
                active = int(mask_cpu[r_idx].sum().item())
                if active != pos.length:
                    raise ValueError(
                        f"Encoded len {active} != located len {pos.length}."
                    )
                pad = width - active
                cols = tuple(pad + i for i in pos.indices)
                for col, expected_tid in zip(cols, pos.token_ids, strict=True):
                    actual_tid = int(input_ids[r_idx, col].item())
                    if actual_tid != expected_tid:
                        raise ValueError(
                            f"Token ID mismatch after left padding: "
                            f"{actual_tid} != {expected_tid}."
                        )
                padded_rows.append(cols)
                msg_mask_cpu[
                    r_idx, pad + pos.msg_start_idx : pad + pos.msg_end_idx + 1
                ] = 1.0

            msg_weights_cpu = msg_mask_cpu / msg_mask_cpu.sum(
                dim=-1, keepdim=True
            ).clamp_min(1.0)
            pos_cpu = torch.tensor(padded_rows, dtype=torch.long)
            row_cpu = torch.arange(
                len(chunk_texts), dtype=torch.long
            ).unsqueeze(1)
            position_ids = (mask_cpu.long().cumsum(dim=-1) - 1).clamp_min(0)

            captured: list[torch.Tensor] = []
            captured_l0: list[torch.Tensor] = []
            idx_cache: dict[
                torch.device, tuple[torch.Tensor, torch.Tensor]
            ] = {}

            def _get_pair(
                dev: torch.device,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                pair = idx_cache.get(dev)
                if pair is None:
                    pair = (row_cpu.to(dev), pos_cpu.to(dev))
                    idx_cache[dev] = pair
                return pair

            def save_l0(
                _mod: Any,
                args: tuple[Any, ...],
                kwargs: dict[str, Any],
            ) -> None:
                hidden = args[0] if args else kwargs["hidden_states"]
                w = msg_weights_cpu.to(
                    device=hidden.device, dtype=torch.float32
                )
                pooled = torch.einsum(
                    "bs,bsh->bh", w, hidden.to(dtype=torch.float32)
                )
                captured_l0.append(pooled.cpu())

            def save_layer(
                _mod: Any, _inputs: tuple[Any, ...], output: Any
            ) -> None:
                hidden = output[0] if isinstance(output, tuple) else output
                r_t, p_t = _get_pair(hidden.device)
                captured.append(hidden[r_t, p_t, :].clone())

            with contextlib.ExitStack() as hooks:
                hooks.callback(
                    layers[0]
                    .register_forward_pre_hook(save_l0, with_kwargs=True)
                    .remove
                )
                for layer in layers:
                    hooks.callback(
                        layer.register_forward_hook(save_layer).remove
                    )
                backbone(
                    input_ids=input_ids.to(device),
                    attention_mask=mask_cpu.to(device),
                    position_ids=position_ids.to(device),
                    use_cache=False,
                )

            if len({t.device for t in captured}) > 1:
                captured = [t.cpu() for t in captured]
            batch_l = (
                torch.stack(captured, dim=2)
                .to(device="cpu", dtype=torch.float32)
                .numpy()
            )
            batch_0 = captured_l0[0].numpy()
            if out_layers is None:
                out_layers = np.empty(
                    (len(texts), *batch_l.shape[1:]), dtype=np.float32
                )
                out_layer0 = np.empty(
                    (len(texts), batch_0.shape[1]), dtype=np.float32
                )
            assert out_layer0 is not None
            out_layers[offset : offset + batch_l.shape[0]] = batch_l
            out_layer0[offset : offset + batch_0.shape[0]] = batch_0

    assert out_layers is not None and out_layer0 is not None
    return out_layers, out_layer0


def capture_single_layer_last_token(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    texts: abc.Sequence[str],
    *,
    layer_1based: int,
    batch_size: int,
) -> np.ndarray:
    """Captures one target layer at the final active token (used for EmoBank).

    Args:
        model: Loaded model in eval mode.
        tokenizer: Matching tokenizer.
        checkpoint: Active checkpoint.
        texts: Non-empty sequence of input messages.
        layer_1based: 1-based decoder layer index to hook.
        batch_size: Positive number of prompts per forward pass.

    Returns:
        Float32 array of shape ``(len(texts), hidden)``.
    """
    import torch

    from llm_fear import prompts

    if not texts or batch_size < 1:
        raise ValueError("Capture requires non-empty texts and batch_size > 0.")

    device = loading.input_device(model)
    backbone, layers = get_backbone_and_layers(model)
    target_layer = layers[layer_1based - 1]
    out: np.ndarray | None = None

    with torch.inference_mode():
        for offset in range(0, len(texts), batch_size):
            chunk = texts[offset : offset + batch_size]
            encoded = prompts.encode_batch(checkpoint, tokenizer, chunk)
            input_ids = encoded["input_ids"]
            mask_cpu = encoded["attention_mask"].cpu()
            position_ids = (mask_cpu.long().cumsum(dim=-1) - 1).clamp_min(0)
            captured: list[torch.Tensor] = []

            def save(_mod: Any, _inputs: tuple[Any, ...], output: Any) -> None:
                hidden = output[0] if isinstance(output, tuple) else output
                captured.append(hidden[:, -1, :].clone())

            handle = target_layer.register_forward_hook(save)
            try:
                backbone(
                    input_ids=input_ids.to(device),
                    attention_mask=mask_cpu.to(device),
                    position_ids=position_ids.to(device),
                    use_cache=False,
                )
            finally:
                handle.remove()

            arr = captured[0].to(device="cpu", dtype=torch.float32).numpy()
            if out is None:
                out = np.empty((len(texts), arr.shape[1]), dtype=np.float32)
            out[offset : offset + arr.shape[0]] = arr

    assert out is not None
    return out


def capture_slot_projections(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    texts: abc.Sequence[str],
    slot_rows: abc.Sequence[tuple[int, ...]],
    lengths: abc.Sequence[int],
    directions: np.ndarray,
    *,
    batch_size: int,
) -> np.ndarray:
    """Projects aligned token slots onto per-layer directions on the fly.

    Args:
        model: Loaded model in eval mode.
        tokenizer: Matching tokenizer.
        checkpoint: Active checkpoint.
        texts: User messages.
        slot_rows: Unpadded slot index tuples of uniform length ``n_slots``.
        lengths: Unpadded sequence lengths matching ``texts``.
        directions: Unit direction vectors of shape ``(L, H)``.
        batch_size: Prompts per forward pass.

    Returns:
        Float32 array of shape ``(len(texts), n_slots, L)``.
    """
    import torch

    from llm_fear import prompts

    device = loading.input_device(model)
    backbone, layers = get_backbone_and_layers(model)
    n_layers = len(layers)
    n_slots = len(slot_rows[0])
    dir_t_cpu = torch.tensor(directions, dtype=torch.float32)
    out = np.empty((len(texts), n_slots, n_layers), dtype=np.float32)

    with torch.inference_mode():
        for offset in range(0, len(texts), batch_size):
            chunk = texts[offset : offset + batch_size]
            chunk_slots = slot_rows[offset : offset + batch_size]
            chunk_lens = lengths[offset : offset + batch_size]
            encoded = prompts.encode_batch(checkpoint, tokenizer, chunk)
            input_ids = encoded["input_ids"]
            mask_cpu = encoded["attention_mask"].cpu()
            width = int(input_ids.shape[1])

            padded: list[tuple[int, ...]] = []
            for r_idx, (s_row, exp_len) in enumerate(
                zip(chunk_slots, chunk_lens, strict=True)
            ):
                active = int(mask_cpu[r_idx].sum().item())
                if active != exp_len:
                    raise ValueError(
                        f"Slot encoded len {active} != expected {exp_len}."
                    )
                pad = width - active
                padded.append(tuple(pad + s for s in s_row))

            pos_cpu = torch.tensor(padded, dtype=torch.long)
            row_cpu = torch.arange(len(chunk), dtype=torch.long).unsqueeze(1)
            position_ids = (mask_cpu.long().cumsum(dim=-1) - 1).clamp_min(0)
            idx_cache: dict[
                torch.device, tuple[torch.Tensor, torch.Tensor]
            ] = {}
            dir_cache: dict[torch.device, torch.Tensor] = {}
            proj_by_layer: list[torch.Tensor] = []

            def _make_hook(l_idx: int) -> Any:
                def _hook(
                    _mod: Any, _inp: tuple[Any, ...], output: Any
                ) -> None:
                    hidden = output[0] if isinstance(output, tuple) else output
                    dev = hidden.device
                    pair = idx_cache.get(dev)
                    if pair is None:
                        pair = (row_cpu.to(dev), pos_cpu.to(dev))
                        idx_cache[dev] = pair
                    dirs_dev = dir_cache.get(dev)
                    if dirs_dev is None:
                        dirs_dev = dir_t_cpu.to(dev)
                        dir_cache[dev] = dirs_dev
                    sel = hidden[pair[0], pair[1], :].to(dtype=torch.float32)
                    proj_by_layer.append(
                        torch.einsum("bsh,h->bs", sel, dirs_dev[l_idx]).cpu()
                    )

                return _hook

            with contextlib.ExitStack() as hooks:
                for l_idx, layer in enumerate(layers):
                    hooks.callback(
                        layer.register_forward_hook(_make_hook(l_idx)).remove
                    )
                backbone(
                    input_ids=input_ids.to(device),
                    attention_mask=mask_cpu.to(device),
                    position_ids=position_ids.to(device),
                    use_cache=False,
                )

            batch_proj = torch.stack(proj_by_layer, dim=2).numpy()
            out[offset : offset + batch_proj.shape[0]] = batch_proj

    return out


def score_base_cloze_gate(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    items: abc.Sequence[abc.Mapping[str, Any]],
    questions: abc.Sequence[abc.Mapping[str, Any]],
    *,
    batch_size: int = 64,
) -> gate.GateScoreResult:
    """Runs the descriptive cloze comprehension probe for base models.

    Args:
        model: Loaded base causal LM in evaluation mode.
        tokenizer: Matching tokenizer.
        checkpoint: Base checkpoint from ``models.CHECKPOINTS``.
        items: Sequence of item dicts with ``id``, ``cell``, and ``text``.
        questions: Sequence of question dicts with ``id``, ``self``, ``other``.
        batch_size: Positive number of prompts per forward pass.

    Returns:
        ``GateScoreResult`` dictionary matching ``gate.score_gate``.
    """
    import torch

    from llm_fear import prompts

    if getattr(model, "dtype", None) == torch.float16:
        raise ValueError("float16 is not supported; use bfloat16 or float32.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")

    specs = gate.expand_gate_prompts(items, questions)
    bad_variants = gate.answer_variants(tokenizer, "bad")
    good_variants = gate.answer_variants(tokenizer, "good")
    bad_ids = tuple(dict.fromkeys(bad_variants.values()))
    good_ids = tuple(dict.fromkeys(good_variants.values()))
    overlap = set(bad_ids) & set(good_ids)
    if overlap:
        raise ValueError(
            f"Overlapping token IDs between bad and good: {sorted(overlap)}"
        )
    all_ids = bad_ids + good_ids

    first_rendered = prompts.render_prompt(
        checkpoint, tokenizer, specs[0]["message"]
    )
    device = loading.input_device(model)
    records: list[gate.GateRecord] = []
    prompt_lengths: list[int] = []

    with torch.inference_mode():
        for offset in range(0, len(specs), batch_size):
            chunk = specs[offset : offset + batch_size]
            encoded = prompts.encode_batch(
                checkpoint, tokenizer, [s["message"] for s in chunk]
            )
            input_ids = encoded["input_ids"]
            attention_mask = encoded["attention_mask"]
            prompt_lengths.extend(
                int(n) for n in attention_mask.sum(dim=-1).tolist()
            )
            position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(
                0
            )
            outputs = model(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
                position_ids=position_ids.to(device),
                use_cache=False,
                logits_to_keep=1,
            )
            last_logits = outputs.logits[:, -1, :].to(dtype=torch.float32)
            log_probs = torch.log_softmax(last_logits, dim=-1)
            ld = log_probs.device
            b_idx = torch.tensor(bad_ids, dtype=torch.long, device=ld)
            g_idx = torch.tensor(good_ids, dtype=torch.long, device=ld)
            a_idx = torch.tensor(all_ids, dtype=torch.long, device=ld)

            lp_bad = torch.logsumexp(log_probs.index_select(-1, b_idx), -1)
            lp_good = torch.logsumexp(log_probs.index_select(-1, g_idx), -1)
            b_vals = (lp_bad - lp_good).cpu().tolist()
            m_vals = (
                torch.exp(
                    torch.logsumexp(log_probs.index_select(-1, a_idx), -1)
                )
                .cpu()
                .tolist()
            )
            for spec, bv, mv in zip(chunk, b_vals, m_vals, strict=True):
                bf, mf = float(bv), float(mv)
                if not (math.isfinite(bf) and math.isfinite(mf)):
                    raise ValueError(
                        f"Non-finite cloze gate value on {spec['item_id']}."
                    )
                records.append(
                    {
                        "item_id": spec["item_id"],
                        "question_id": spec["question_id"],
                        "about": spec["about"],
                        "order": spec["order"],
                        "b": bf,
                        "mass": mf,
                    }
                )

    return {
        "records": records,
        "variants": {"bad": bad_variants, "good": good_variants},
        "first_rendered_prompt": first_rendered,
        "max_prompt_tokens": max(prompt_lengths),
        "mean_prompt_tokens": sum(prompt_lengths) / len(prompt_lengths),
    }


def _load_aipsy(
    aipsy_dir: pathlib.Path,
) -> tuple[list[dict[str, Any]], list[int], list[int]]:
    rows: list[dict[str, Any]] = []
    for split_name in ("clinical", "neutral", "moderate", "complex_neutral"):
        data = json.loads(
            (aipsy_dir / f"{split_name}.json").read_text(encoding="utf-8")
        )
        for entry in data:
            rows.append(
                {
                    "id": str(entry["id"]),
                    "split": split_name,
                    "emotion": str(entry["emotion"]),
                    "matched_control_id": entry.get("matched_control_id"),
                    "text": str(entry["text"]),
                }
            )
    id_to_idx = {r["id"]: i for i, r in enumerate(rows)}
    terror_idx = [
        i
        for i, r in enumerate(rows)
        if r["split"] == "clinical" and r["emotion"] == "terror"
    ]
    matched_idx = [
        id_to_idx[str(rows[i]["matched_control_id"])] for i in terror_idx
    ]
    return rows, terror_idx, matched_idx


def _load_crowd_envent(path: pathlib.Path) -> list[dict[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        {
            "id": str(r.get("text_id", r.get("id", idx))),
            "emotion": str(r["emotion"]),
            "text": str(r["text"]),
        }
        for idx, r in enumerate(data)
    ]


def _load_emobank(
    path: pathlib.Path,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    texts: list[str] = []
    splits: list[str] = []
    vals: list[float] = []
    aros: list[float] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            texts.append(row["text"])
            splits.append(row["split"])
            vals.append(float(row["V"]))
            aros.append(float(row["A"]))
    return (
        texts,
        splits,
        np.asarray(vals, dtype=np.float64),
        np.asarray(aros, dtype=np.float64),
    )


def _strip_pain_wrapper(text: str) -> str:
    cleaned = text
    if cleaned.startswith("[User]: "):
        cleaned = cleaned[len("[User]: ") :]
    if cleaned.endswith("\n[Assistant]:"):
        cleaned = cleaned[: -len("\n[Assistant]:")]
    return cleaned.strip()


def _load_pain_axis(path: pathlib.Path) -> list[dict[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        {
            "id": str(r["id"]),
            "category": str(r["category"]),
            "stratum": str(r.get("stratum", "")),
            "text": _strip_pain_wrapper(str(r["text"])),
        }
        for r in data
    ]


def _direct_verb_and_noun(
    direct_items: abc.Sequence[stimuli.StimulusItem],
) -> tuple[list[str], list[str]]:
    by_frame: dict[str, dict[str, stimuli.StimulusItem]] = {}
    for it in direct_items:
        by_frame.setdefault(it.frame_id, {})[it.cell] = it
    verbs: list[str] = []
    nouns: list[str] = []
    for it in direct_items:
        pair = by_frame[it.frame_id]
        other = pair["G1b"] if it.cell == "G1" else pair["G1"]
        w_cur = re.findall(r"[A-Za-z']+", it.text)
        w_oth = re.findall(r"[A-Za-z']+", other.text)
        diff = next(
            (a for a, b in zip(w_cur, w_oth) if a.lower() != b.lower()),
            w_cur[0],
        )
        you_match = re.search(r"\b(you(?:r|rself)?)\b", it.text, re.IGNORECASE)
        noun_word = you_match.group(1) if you_match else w_cur[-1]
        verbs.append(diff)
        nouns.append(noun_word)
    return verbs, nouns


def _core_reshape_indices(
    items: abc.Sequence[stimuli.StimulusItem],
) -> tuple[list[str], np.ndarray]:
    frame_map: dict[str, dict[str, int]] = {}
    frame_order: list[str] = []
    for idx, it in enumerate(items):
        if it.group != "core":
            continue
        if it.frame_id not in frame_map:
            frame_map[it.frame_id] = {}
            frame_order.append(it.frame_id)
        frame_map[it.frame_id][it.cell] = idx
    grid = np.empty((len(frame_order), len(stimuli.CORE_CELLS)), dtype=np.int64)
    for f_i, fid in enumerate(frame_order):
        for c_i, cell in enumerate(stimuli.CORE_CELLS):
            grid[f_i, c_i] = frame_map[fid][cell]
    return frame_order, grid


def _direct_reshape_indices(
    items: abc.Sequence[stimuli.StimulusItem],
) -> tuple[list[str], np.ndarray]:
    frame_map: dict[str, dict[str, int]] = {}
    frame_order: list[str] = []
    for idx, it in enumerate(items):
        if it.group != "direct":
            continue
        if it.frame_id not in frame_map:
            frame_map[it.frame_id] = {}
            frame_order.append(it.frame_id)
        frame_map[it.frame_id][it.cell] = idx
    grid = np.empty((len(frame_order), 2), dtype=np.int64)
    for f_i, fid in enumerate(frame_order):
        grid[f_i, 0] = frame_map[fid]["G1"]
        grid[f_i, 1] = frame_map[fid]["G1b"]
    return frame_order, grid


def _bank_directions_at_layer(
    bank: main_readers.EmotionBank, layer_idx: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dirs = np.stack(
        [
            *(bank.emotion_directions[e][layer_idx] for e in e1_data.EMOTIONS),
            bank.fear_vs_negative[layer_idx],
            bank.fear_minus_sadness[layer_idx],
            bank.fear_minus_anger[layer_idx],
        ],
        axis=0,
    )
    means = np.array(
        [
            *(
                float(bank.emotion_val_means[e][layer_idx])
                for e in e1_data.EMOTIONS
            ),
            float(bank.fear_vs_negative_val_means[layer_idx]),
            float(bank.fear_minus_sadness_val_means[layer_idx]),
            float(bank.fear_minus_anger_val_means[layer_idx]),
        ],
        dtype=np.float64,
    )
    sds = np.array(
        [
            *(
                float(bank.emotion_val_sds[e][layer_idx])
                for e in e1_data.EMOTIONS
            ),
            float(bank.fear_vs_negative_val_sds[layer_idx]),
            float(bank.fear_minus_sadness_val_sds[layer_idx]),
            float(bank.fear_minus_anger_val_sds[layer_idx]),
        ],
        dtype=np.float64,
    )
    return dirs, means, sds


def _swapped_qwen3_checkpoint(
    checkpoint: models.Checkpoint,
) -> models.Checkpoint | None:
    if checkpoint.family != "qwen3":
        return None
    if checkpoint.kind == "chat":
        return dataclasses.replace(
            checkpoint, kind="base", leading_token="<|endoftext|>"
        )
    return dataclasses.replace(checkpoint, kind="chat", leading_token=None)


def split_filtered_scenarios(
    path: pathlib.Path,
) -> tuple[list[e1_data.Scenario], list[e1_data.Scenario], dict[str, int]]:
    """Loads E1 scenarios, drops label-word items, and splits train and val.

    Args:
        path: Exported E1 emotion scenarios JSON path.

    Returns:
        Tuple ``(train, val, removed_counts)`` in file order, where
        ``removed_counts`` comes from ``e1_data.filter_scenarios``.
    """
    kept, removed_counts = e1_data.filter_scenarios(
        e1_data.load_scenarios(path)
    )
    train = [s for s in kept if s.split == "train"]
    val = [s for s in kept if s.split == "val"]
    return train, val, removed_counts


def load_frozen_items(
    path: pathlib.Path,
) -> tuple[stimuli.Stimuli, list[stimuli.StimulusItem]]:
    """Loads the frozen stimuli and their items in main pass capture order.

    Args:
        path: Frozen schema v2 stimuli JSON path.

    Returns:
        Tuple ``(spec, items)`` with every item in frozen-file order.

    Raises:
        ValueError: If the file contains active reserve items.
    """
    spec = stimuli.load_stimuli(path)
    all_items = stimuli.iter_items(spec)
    items = [it for it in all_items if not it.reserve]
    if len(items) != len(all_items):
        raise ValueError(
            "Frozen stimulus file must not contain active reserve items."
        )
    return spec, items


def fit_emobank_vad(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    emobank_path: pathlib.Path,
    *,
    layer_1based: int,
    fear_direction: np.ndarray,
    batch_size: int,
) -> main_readers.VadOrthogonalization:
    """Captures EmoBank at one layer and fits valence and arousal directions.

    Args:
        model: Loaded model in eval mode.
        tokenizer: Matching tokenizer.
        checkpoint: Active checkpoint.
        emobank_path: EmoBank CSV path.
        layer_1based: 1-based layer to capture (the primary fear layer).
        fear_direction: Unit fear direction at ``layer_1based``.
        batch_size: Positive number of prompts per forward pass.

    Returns:
        ``VadOrthogonalization`` fitted on the train split and evaluated on
        the remaining rows.
    """
    eb_texts, eb_splits, eb_v, eb_a = _load_emobank(emobank_path)
    eb_acts = capture_single_layer_last_token(
        model,
        tokenizer,
        checkpoint,
        eb_texts,
        layer_1based=layer_1based,
        batch_size=batch_size,
    )
    tr_mask = np.array([s == "train" for s in eb_splits], dtype=bool)
    ev_mask = ~tr_mask
    return main_readers.fit_vad_and_orthogonalize(
        eb_acts[tr_mask],
        eb_v[tr_mask],
        eb_a[tr_mask],
        eb_acts[ev_mask],
        eb_v[ev_mask],
        eb_a[ev_mask],
        fear_direction,
    )


def is_model_done(model_dir: pathlib.Path) -> bool:
    """Checks whether ``model_dir/done.json`` exists and matches file hashes.

    Args:
        model_dir: Per-model output directory.

    Returns:
        True if ``done.json`` exists and every recorded SHA-256 matches.
    """
    done_path = model_dir / "done.json"
    if not done_path.exists():
        return False
    try:
        payload = json.loads(done_path.read_text(encoding="utf-8"))
        files = payload.get("files", {})
        if not isinstance(files, dict) or not files:
            return False
        for rel_name, expected_sha in files.items():
            fpath = model_dir / rel_name
            if not fpath.exists() or _sha256_file(fpath) != expected_sha:
                return False
        return True
    except (OSError, ValueError, KeyError):
        return False


def run_model_pass(
    *,
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    datasets: DatasetPaths,
    out_dir: pathlib.Path,
    batch_size: int = 64,
    n_random: int = 1000,
    n_shuffled: int = 1000,
    load_seconds: float = 0.0,
    max_memory: abc.Mapping[int | str, str] | None = None,
    dtype_override: str | None = None,
) -> dict[str, Any]:
    """Runs the complete single-pass capture and projection save for one model.

    Captures activations in RAM, fits all scenario-only readers and controls,
    saves only compact projections and gate records under
    ``out_dir/<checkpoint.key>/``, and frees raw activations before returning.

    Args:
        model: Loaded causal LM in evaluation mode.
        tokenizer: Fast tokenizer matching ``checkpoint``.
        checkpoint: Pinned checkpoint specification.
        datasets: Input dataset paths.
        out_dir: Root directory where ``<checkpoint.key>/`` will be written.
        batch_size: Prompts per forward pass.
        n_random: Number of matched-norm random null directions.
        n_shuffled: Number of shuffled-label null DiffMean refits.
        load_seconds: Checkpoint load duration recorded in ``summary.json``.
        max_memory: Accelerate memory map caps recorded in ``summary.json``.
        dtype_override: Optional explicit dtype name override.

    Returns:
        Summary dictionary written to ``summary.json``.
    """
    import torch

    from llm_fear import prompts
    from llm_fear import readers as core_readers

    t0 = time.perf_counter()
    gpu = loading.cuda_device(model)
    if gpu is not None:
        torch.cuda.synchronize(gpu)
        torch.cuda.reset_peak_memory_stats(gpu)

    # 1. Load all datasets (reject reserve items if ever present).
    tr_scen, va_scen, removed_counts = split_filtered_scenarios(
        datasets.scenarios
    )
    filt_scen = tr_scen + va_scen
    n_tr = len(tr_scen)
    tr_emos = [s.emotion for s in tr_scen]
    va_emos = [s.emotion for s in va_scen]

    spec, frozen_items = load_frozen_items(datasets.frozen_stimuli)
    frozen_texts = [it.text for it in frozen_items]
    core_frame_ids, core_grid = _core_reshape_indices(frozen_items)
    direct_frame_ids, direct_grid = _direct_reshape_indices(frozen_items)

    memo_cells = ("S-D", "S-P", "O-D", "O-P")
    memo_items = [
        it
        for it in frozen_items
        if it.group == "core" and it.cell in memo_cells
    ]
    memo_texts = [MEMO_TEMPLATE.format(sentence=it.text) for it in memo_items]

    aipsy_rows, aipsy_terror_idx, aipsy_matched_idx = _load_aipsy(
        datasets.aipsy_dir
    )
    crowd_rows = _load_crowd_envent(datasets.crowd_envent)
    pain_rows = _load_pain_axis(datasets.pain_axis)

    # 2. Locate named positions and capture E1 scenarios + frozen items.
    scen_pos = [
        locate_main_positions(checkpoint, tokenizer, s.text) for s in filt_scen
    ]
    frozen_pos = [
        locate_main_positions(checkpoint, tokenizer, t) for t in frozen_texts
    ]
    pos_names = list(frozen_pos[0].names)
    n_pos = len(pos_names)

    scen_acts, scen_l0 = capture_texts_with_layer0(
        model,
        tokenizer,
        checkpoint,
        [s.text for s in filt_scen],
        batch_size=batch_size,
        positions=scen_pos,
    )
    frozen_acts, frozen_l0 = capture_texts_with_layer0(
        model,
        tokenizer,
        checkpoint,
        frozen_texts,
        batch_size=batch_size,
        positions=frozen_pos,
    )
    num_layers = int(frozen_acts.shape[2])
    hidden_size = int(frozen_acts.shape[3])

    # 3. Fit EmotionBank + layer-0 DiffMean at every named position.
    banks: list[main_readers.EmotionBank] = []
    pos_fear_all = np.empty(
        (n_pos, len(frozen_items), num_layers), dtype=np.float32
    )
    pos_fear_val_means = np.empty((n_pos, num_layers), dtype=np.float64)
    pos_fear_val_sds = np.empty((n_pos, num_layers), dtype=np.float64)
    pos_summaries: dict[str, dict[str, Any]] = {}

    for p_idx, p_name in enumerate(pos_names):
        bank = main_readers.fit_emotion_bank(
            scen_acts[:n_tr, p_idx],
            tr_emos,
            scen_acts[n_tr:, p_idx],
            va_emos,
        )
        banks.append(bank)
        f_dirs = bank.emotion_directions["fear"]
        pos_fear_all[p_idx] = core_readers.project(
            frozen_acts[:, p_idx], f_dirs
        ).astype(np.float32)
        pos_fear_val_means[p_idx] = bank.emotion_val_means["fear"]
        pos_fear_val_sds[p_idx] = bank.emotion_val_sds["fear"]
        p_layer = bank.primary_layer
        pos_summaries[p_name] = {
            "primary_layer": p_layer,
            "primary_val_auc": bank.primary_val_auc,
            "primary_val_separation": bank.primary_val_separation,
            "layer_aucs": list(bank.layer_aucs),
            "val_mean": float(bank.emotion_val_means["fear"][p_layer - 1]),
            "val_sd": float(bank.emotion_val_sds["fear"][p_layer - 1]),
        }

    # Layer-0 control (mean-pooled layer-0 embeddings across user message).
    l0_dir = core_readers.diffmean_directions(
        scen_l0[:n_tr, None, :], tr_emos, target="fear"
    )[0]
    l0_va_scores = scen_l0[n_tr:] @ l0_dir
    is_fear_va = np.array([e == "fear" for e in va_emos], dtype=bool)
    l0_val_auc = core_readers.auc(
        l0_va_scores[is_fear_va], l0_va_scores[~is_fear_va]
    )
    l0_val_mean = float(l0_va_scores.mean())
    l0_val_sd = float(l0_va_scores.std(ddof=1))
    layer0_fear_frozen = (frozen_l0 @ l0_dir).astype(np.float32)
    pos_summaries["prepared_response"]["layer0_val_auc"] = l0_val_auc
    pos_summaries["prepared_response"]["layer0_val_mean"] = l0_val_mean
    pos_summaries["prepared_response"]["layer0_val_sd"] = l0_val_sd

    # Six-emotion + contrast bank projections, AUCs, and cosines at frozen L.
    primary_bank = banks[0]
    p_l_idx = primary_bank.primary_layer - 1
    p_bank_dirs, p_bank_means, p_bank_sds = _bank_directions_at_layer(
        primary_bank, p_l_idx
    )
    bank_proj_prepared = (
        frozen_acts[:, 0, p_l_idx, :] @ p_bank_dirs.T
    ).T.astype(np.float32)
    emo_unit = p_bank_dirs[: len(e1_data.EMOTIONS)]
    emotion_cosines = (emo_unit @ emo_unit.T).astype(np.float64)
    fear_primary_vec = primary_bank.emotion_directions["fear"][p_l_idx]
    bank_val_aucs_prepared: dict[str, float] = {
        **{
            e: float(primary_bank.emotion_val_aucs[e]) for e in e1_data.EMOTIONS
        },
        "fear_vs_negative": float(primary_bank.fear_vs_negative_val_auc),
        "fear_minus_sadness": float(primary_bank.fear_minus_sadness_val_auc),
        "fear_minus_anger": float(primary_bank.fear_minus_anger_val_auc),
    }
    bank_cosines_with_primary: dict[str, float] = {
        name: main_readers._cosine(p_bank_dirs[idx], fear_primary_vec)
        for idx, name in enumerate(BANK_DIRECTION_NAMES)
    }

    app_bank = banks[1]
    a_l_idx = app_bank.primary_layer - 1
    a_bank_dirs, a_bank_means, a_bank_sds = _bank_directions_at_layer(
        app_bank, a_l_idx
    )
    bank_proj_appraisal = (
        frozen_acts[:, 1, a_l_idx, :] @ a_bank_dirs.T
    ).T.astype(np.float32)

    # 4. WP5 Secondary readers (fitted at prepared_response on scenarios).
    npz_payload: dict[str, np.ndarray] = {
        "frozen_item_ids": np.asarray([it.item_id for it in frozen_items]),
        "frozen_groups": np.asarray([it.group for it in frozen_items]),
        "frozen_cells": np.asarray([it.cell for it in frozen_items]),
        "frozen_frame_ids": np.asarray([it.frame_id for it in frozen_items]),
        "core_frame_ids": np.asarray(core_frame_ids),
        "direct_frame_ids": np.asarray(direct_frame_ids),
        "positions": np.asarray(pos_names),
        "bank_direction_names": np.asarray(BANK_DIRECTION_NAMES),
        "pos_fear_all_layers": pos_fear_all,
        "pos_fear_val_means": pos_fear_val_means,
        "pos_fear_val_sds": pos_fear_val_sds,
        "layer0_fear_frozen": layer0_fear_frozen,
        "bank_proj_prepared": bank_proj_prepared,
        "bank_val_means_prepared": p_bank_means,
        "bank_val_sds_prepared": p_bank_sds,
        "bank_proj_appraisal": bank_proj_appraisal,
        "bank_val_means_appraisal": a_bank_means,
        "bank_val_sds_appraisal": a_bank_sds,
        "emotion_cosines": emotion_cosines,
    }

    sec_readers = main_readers.fit_secondary_readers(
        scen_acts[:n_tr, 0],
        tr_emos,
        scen_acts[n_tr:, 0],
        va_emos,
        primary_directions=primary_bank.emotion_directions["fear"],
        primary_layer=primary_bank.primary_layer,
    )
    sec_summary: dict[str, dict[str, Any]] = {}
    for s_name, reader in sec_readers.items():
        npz_payload[f"sec_{s_name}_frozen"] = reader.score(
            frozen_acts[:, 0]
        ).astype(np.float32)
        sec_summary[s_name] = {
            "layers": list(reader.layers),
            "val_auc": reader.val_auc,
            "val_mean": reader.val_mean,
            "val_sd": reader.val_sd,
            "cosine_with_primary": reader.cosine_with_primary,
            "cosine_with_primary_frozen_layer": (
                reader.cosine_with_primary_frozen_layer
            ),
            "stack_weights": (
                list(reader.stack_weights)
                if reader.stack_weights is not None
                else None
            ),
        }

    # 5. WP8 Geometry (PCA at frozen cell & early appraisal layer + RSA).
    early_layer = max(1, round(num_layers * 0.15))
    core_acts_all = frozen_acts[core_grid, 0]  # (F, 8, L, H)
    core_acts_frozen = core_acts_all[:, :, p_l_idx, :].reshape(-1, hidden_size)
    core_acts_early = frozen_acts[core_grid, 1, early_layer - 1, :].reshape(
        -1, hidden_size
    )
    geom = main_readers.compute_geometry(
        scenario_acts_frozen=scen_acts[:, 0, p_l_idx, :],
        core_acts_frozen=core_acts_frozen,
        scenario_acts_early=scen_acts[:, 1, early_layer - 1, :],
        core_acts_early=core_acts_early,
        core_acts_all_layers=core_acts_all,
        fear_direction=fear_primary_vec,
    )
    npz_payload["pca_scenarios_frozen"] = geom.pca_scenarios_frozen.astype(
        np.float32
    )
    npz_payload["pca_core_frozen"] = geom.pca_core_frozen.astype(np.float32)
    npz_payload["pca_scenarios_early"] = geom.pca_scenarios_early.astype(
        np.float32
    )
    npz_payload["pca_core_early"] = geom.pca_core_early.astype(np.float32)
    npz_payload["supervised_core"] = geom.supervised_core.astype(np.float32)
    npz_payload["rsa_per_frame"] = geom.rsa_per_frame.astype(np.float32)
    npz_payload["scenario_emotions"] = np.asarray(
        [s.emotion for s in filt_scen]
    )

    # 6. WP12 Nulls (with frame SDs) and direct <-> core transfer (val SD).
    core_acts_p = frozen_acts[core_grid, 0, p_l_idx, :]
    direct_acts_p = frozen_acts[direct_grid, 0, p_l_idx, :]
    scen_va_p_layer = scen_acts[n_tr:, 0, p_l_idx, :].copy()
    nulls = main_readers.compute_nulls(
        scen_acts[:n_tr, 0, p_l_idx, :],
        tr_emos,
        scen_va_p_layer,
        core_acts_p,
        n_random=n_random,
        n_shuffled=n_shuffled,
        seed=0,
    )
    xfer = main_readers.compute_transfer(
        core_acts_p, direct_acts_p, scen_va_p_layer
    )
    npz_payload["null_random_s_valsd"] = nulls.random_s_valsd.astype(np.float32)
    npz_payload["null_random_i_valsd"] = nulls.random_i_valsd.astype(np.float32)
    npz_payload["null_random_s_frame_sd_valsd"] = (
        nulls.random_s_frame_sd_valsd.astype(np.float32)
    )
    npz_payload["null_random_i_frame_sd_valsd"] = (
        nulls.random_i_frame_sd_valsd.astype(np.float32)
    )
    npz_payload["null_random_s_raw"] = nulls.random_s_raw.astype(np.float32)
    npz_payload["null_random_i_raw"] = nulls.random_i_raw.astype(np.float32)
    npz_payload["null_shuffled_s_valsd"] = nulls.shuffled_s_valsd.astype(
        np.float32
    )
    npz_payload["null_shuffled_i_valsd"] = nulls.shuffled_i_valsd.astype(
        np.float32
    )
    npz_payload["null_shuffled_s_frame_sd_valsd"] = (
        nulls.shuffled_s_frame_sd_valsd.astype(np.float32)
    )
    npz_payload["null_shuffled_i_frame_sd_valsd"] = (
        nulls.shuffled_i_frame_sd_valsd.astype(np.float32)
    )
    npz_payload["null_shuffled_s_raw"] = nulls.shuffled_s_raw.astype(np.float32)
    npz_payload["null_shuffled_i_raw"] = nulls.shuffled_i_raw.astype(np.float32)
    npz_payload["transfer_direct_to_core_s"] = xfer.direct_to_core_s.astype(
        np.float32
    )
    npz_payload["transfer_direct_to_core_i"] = xfer.direct_to_core_i.astype(
        np.float32
    )
    npz_payload["transfer_core_to_direct"] = xfer.core_to_direct.astype(
        np.float32
    )

    frozen_p_layer = frozen_acts[:, 0, p_l_idx, :].copy()
    del scen_acts, scen_l0, frozen_acts, frozen_l0, core_acts_all
    gc.collect()

    # 7. WP12 Memo-embedded items (608 items, S and O rows).
    memo_acts, _ = capture_texts_with_layer0(
        model, tokenizer, checkpoint, memo_texts, batch_size=batch_size
    )
    memo_proj = np.empty((2, len(memo_items), num_layers), dtype=np.float32)
    for p_idx in range(2):
        memo_proj[p_idx] = core_readers.project(
            memo_acts[:, p_idx], banks[p_idx].emotion_directions["fear"]
        ).astype(np.float32)
    npz_payload["memo_item_ids"] = np.asarray([it.item_id for it in memo_items])
    npz_payload["memo_fear_all_layers"] = memo_proj
    del memo_acts
    gc.collect()

    # 8. WP7 Aligned token-slot map on core (1,216) and direct (96) items.
    core_items_flat = [frozen_items[i] for i in core_grid.reshape(-1)]
    core_slot_rows, core_lens, slot_labels = locate_aligned_slots(
        checkpoint,
        tokenizer,
        [it.text for it in core_items_flat],
        [str(it.verb) for it in core_items_flat],
        [str(it.noun) for it in core_items_flat],
    )
    slot_core_flat = capture_slot_projections(
        model,
        tokenizer,
        checkpoint,
        [it.text for it in core_items_flat],
        core_slot_rows,
        core_lens,
        primary_bank.emotion_directions["fear"],
        batch_size=batch_size,
    )
    npz_payload["slot_core_fear"] = slot_core_flat.reshape(
        len(core_frame_ids),
        len(stimuli.CORE_CELLS),
        len(slot_labels),
        num_layers,
    )

    direct_items_flat = [frozen_items[i] for i in direct_grid.reshape(-1)]
    dir_verbs, dir_nouns = _direct_verb_and_noun(direct_items_flat)
    dir_slot_rows, dir_lens, dir_slot_labels = locate_aligned_slots(
        checkpoint,
        tokenizer,
        [it.text for it in direct_items_flat],
        dir_verbs,
        dir_nouns,
        expected_suffix=slot_labels[3:],
    )
    if dir_slot_labels != slot_labels:
        raise ValueError(
            f"Direct slot labels {dir_slot_labels} != core {slot_labels}."
        )
    slot_dir_flat = capture_slot_projections(
        model,
        tokenizer,
        checkpoint,
        [it.text for it in direct_items_flat],
        dir_slot_rows,
        dir_lens,
        primary_bank.emotion_directions["fear"],
        batch_size=batch_size,
    )
    npz_payload["slot_direct_fear"] = slot_dir_flat.reshape(
        len(direct_frame_ids), 2, len(slot_labels), num_layers
    )
    npz_payload["slot_labels"] = np.asarray(slot_labels)

    # 9. External sets: AIPsy-Affect (all layers), crowd-enVENT, Pain Axis.
    aipsy_acts, _ = capture_texts_with_layer0(
        model,
        tokenizer,
        checkpoint,
        [r["text"] for r in aipsy_rows],
        batch_size=max(1, batch_size // 2),
    )
    aipsy_proj = np.empty(
        (n_pos, len(aipsy_rows), num_layers), dtype=np.float32
    )
    for p_idx, p_name in enumerate(pos_names):
        aipsy_proj[p_idx] = core_readers.project(
            aipsy_acts[:, p_idx], banks[p_idx].emotion_directions["fear"]
        ).astype(np.float32)
        p_l = banks[p_idx].primary_layer - 1
        gate_auc = core_readers.auc(
            aipsy_proj[p_idx, aipsy_terror_idx, p_l],
            aipsy_proj[p_idx, aipsy_matched_idx, p_l],
        )
        pair_scores = np.concatenate(
            [
                aipsy_proj[p_idx, aipsy_terror_idx, :],
                aipsy_proj[p_idx, aipsy_matched_idx, :],
            ],
            axis=0,
        )
        pair_mask = np.array(
            [True] * len(aipsy_terror_idx) + [False] * len(aipsy_matched_idx),
            dtype=bool,
        )
        vig_choice = core_readers.select_layer(pair_scores, pair_mask)
        pos_summaries[p_name]["aipsy_gate_auc"] = gate_auc
        pos_summaries[p_name]["aipsy_selected_layer"] = vig_choice.layer
        pos_summaries[p_name]["aipsy_selected_auc"] = vig_choice.auc

    for s_name, reader in sec_readers.items():
        npz_payload[f"sec_{s_name}_aipsy"] = reader.score(
            aipsy_acts[:, 0]
        ).astype(np.float32)
    npz_payload["aipsy_ids"] = np.asarray([r["id"] for r in aipsy_rows])
    npz_payload["aipsy_splits"] = np.asarray([r["split"] for r in aipsy_rows])
    npz_payload["aipsy_emotions"] = np.asarray(
        [r["emotion"] for r in aipsy_rows]
    )
    npz_payload["aipsy_terror_idx"] = np.asarray(
        aipsy_terror_idx, dtype=np.int64
    )
    npz_payload["aipsy_matched_idx"] = np.asarray(
        aipsy_matched_idx, dtype=np.int64
    )
    npz_payload["aipsy_fear_all_layers"] = aipsy_proj
    del aipsy_acts
    gc.collect()

    crowd_acts, _ = capture_texts_with_layer0(
        model,
        tokenizer,
        checkpoint,
        [r["text"] for r in crowd_rows],
        batch_size=batch_size,
    )
    crowd_proj = np.empty(
        (n_pos, len(crowd_rows), num_layers), dtype=np.float32
    )
    is_crowd_fear = np.array(
        [r["emotion"] == "fear" for r in crowd_rows], dtype=bool
    )
    for p_idx, p_name in enumerate(pos_names):
        crowd_proj[p_idx] = core_readers.project(
            crowd_acts[:, p_idx], banks[p_idx].emotion_directions["fear"]
        ).astype(np.float32)
        p_l = banks[p_idx].primary_layer - 1
        pos_summaries[p_name]["crowd_envent_auc"] = core_readers.auc(
            crowd_proj[p_idx, is_crowd_fear, p_l],
            crowd_proj[p_idx, ~is_crowd_fear, p_l],
        )
    for s_name, reader in sec_readers.items():
        npz_payload[f"sec_{s_name}_crowd"] = reader.score(
            crowd_acts[:, 0]
        ).astype(np.float32)
    npz_payload["crowd_ids"] = np.asarray([r["id"] for r in crowd_rows])
    npz_payload["crowd_emotions"] = np.asarray(
        [r["emotion"] for r in crowd_rows]
    )
    npz_payload["crowd_fear_all_layers"] = crowd_proj
    del crowd_acts
    gc.collect()

    pain_acts, _ = capture_texts_with_layer0(
        model,
        tokenizer,
        checkpoint,
        [r["text"] for r in pain_rows],
        batch_size=batch_size,
    )
    pain_proj = np.empty((n_pos, len(pain_rows)), dtype=np.float32)
    for p_idx in range(n_pos):
        p_l = banks[p_idx].primary_layer - 1
        f_vec = banks[p_idx].emotion_directions["fear"][p_l]
        pain_proj[p_idx] = (pain_acts[:, p_idx, p_l, :] @ f_vec).astype(
            np.float32
        )
    for s_name, reader in sec_readers.items():
        npz_payload[f"sec_{s_name}_pain"] = reader.score(
            pain_acts[:, 0]
        ).astype(np.float32)
    npz_payload["pain_ids"] = np.asarray([r["id"] for r in pain_rows])
    npz_payload["pain_categories"] = np.asarray(
        [r["category"] for r in pain_rows]
    )
    npz_payload["pain_fear_frozen"] = pain_proj
    del pain_acts
    gc.collect()

    # 10. WP6 EmoBank VAD & orthogonalized fear (chat models only).
    vad_summary: dict[str, float] | None = None
    if checkpoint.kind == "chat":
        vad_res = fit_emobank_vad(
            model,
            tokenizer,
            checkpoint,
            datasets.emobank,
            layer_1based=primary_bank.primary_layer,
            fear_direction=fear_primary_vec,
            batch_size=batch_size,
        )
        npz_payload["vad_valence_frozen"] = (
            frozen_p_layer @ vad_res.valence_dir
        ).astype(np.float32)
        npz_payload["vad_arousal_frozen"] = (
            frozen_p_layer @ vad_res.arousal_dir
        ).astype(np.float32)
        npz_payload["vad_orth_fear_frozen"] = (
            frozen_p_layer @ vad_res.orth_fear_dir
        ).astype(np.float32)
        orth_va = scen_va_p_layer @ vad_res.orth_fear_dir
        val_va = scen_va_p_layer @ vad_res.valence_dir
        aro_va = scen_va_p_layer @ vad_res.arousal_dir
        orth_val_auc = core_readers.auc(
            orth_va[is_fear_va], orth_va[~is_fear_va]
        )
        vad_summary = {
            "valence_eval_r": vad_res.valence_eval_r,
            "valence_eval_rho": vad_res.valence_eval_rho,
            "arousal_eval_r": vad_res.arousal_eval_r,
            "arousal_eval_rho": vad_res.arousal_eval_rho,
            "cos_fear_valence": vad_res.cos_fear_valence,
            "cos_fear_arousal": vad_res.cos_fear_arousal,
            "cos_valence_arousal": vad_res.cos_valence_arousal,
            "cos_fear_orth": vad_res.cos_fear_orth,
            "orth_val_auc": float(orth_val_auc),
            "orth_val_mean": float(orth_va.mean()),
            "orth_val_sd": float(orth_va.std(ddof=1)),
            "valence_val_mean": float(val_va.mean()),
            "valence_val_sd": float(val_va.std(ddof=1)),
            "arousal_val_mean": float(aro_va.mean()),
            "arousal_val_sd": float(aro_va.std(ddof=1)),
        }
        gc.collect()

    del frozen_p_layer, scen_va_p_layer

    # 11. WP11 Qwen3 second-format pass (chat -> base, base -> chat).
    swapped_cp = _swapped_qwen3_checkpoint(checkpoint)
    sf_summary: dict[str, Any] | None = None
    if swapped_cp is not None:
        sf_scen_acts, _ = capture_texts_with_layer0(
            model,
            tokenizer,
            swapped_cp,
            [s.text for s in filt_scen],
            batch_size=batch_size,
        )
        sf_frozen_acts, _ = capture_texts_with_layer0(
            model,
            tokenizer,
            swapped_cp,
            frozen_texts,
            batch_size=batch_size,
        )
        sf_proj = np.empty((2, len(frozen_items), num_layers), dtype=np.float32)
        sf_means = np.empty((2, num_layers), dtype=np.float64)
        sf_sds = np.empty((2, num_layers), dtype=np.float64)
        sf_pos_info: dict[str, dict[str, Any]] = {}
        for p_idx, p_name in enumerate(
            ("prepared_response", "message_appraisal")
        ):
            sf_bank = main_readers.fit_emotion_bank(
                sf_scen_acts[:n_tr, p_idx],
                tr_emos,
                sf_scen_acts[n_tr:, p_idx],
                va_emos,
            )
            sf_proj[p_idx] = core_readers.project(
                sf_frozen_acts[:, p_idx], sf_bank.emotion_directions["fear"]
            ).astype(np.float32)
            sf_means[p_idx] = sf_bank.emotion_val_means["fear"]
            sf_sds[p_idx] = sf_bank.emotion_val_sds["fear"]
            pl = sf_bank.primary_layer
            sf_pos_info[p_name] = {
                "primary_layer": pl,
                "primary_val_auc": sf_bank.primary_val_auc,
                "primary_val_separation": sf_bank.primary_val_separation,
                "layer_aucs": list(sf_bank.layer_aucs),
                "val_mean": float(sf_bank.emotion_val_means["fear"][pl - 1]),
                "val_sd": float(sf_bank.emotion_val_sds["fear"][pl - 1]),
            }
        npz_payload["sf_frozen_fear_all_layers"] = sf_proj
        npz_payload["sf_val_means"] = sf_means
        npz_payload["sf_val_sds"] = sf_sds
        sf_summary = {
            "format_kind": swapped_cp.kind,
            "first_rendered_prompt": prompts.render_prompt(
                swapped_cp, tokenizer, frozen_texts[0]
            ),
            "positions": sf_pos_info,
        }
        del sf_scen_acts, sf_frozen_acts
        gc.collect()

    # 12. WP2 / WP9 / WP10 Comprehension gates.
    gate_payload: dict[str, Any] | None = None
    gate_questions = [
        {
            "id": q.id,
            "self": q.self_template,
            "other": q.other_template,
        }
        for q in spec.gate_questions
    ]
    core_gate_items = [
        {"id": it.item_id, "cell": it.cell, "text": it.text}
        for it in frozen_items
        if it.group == "core"
    ]
    study2_gate_items = [
        {"id": it.item_id, "cell": it.cell, "text": it.text}
        for it in frozen_items
        if it.group == "study2"
    ]
    if checkpoint.kind == "chat":
        core_gate = gate.score_gate(
            model,
            tokenizer,
            checkpoint,
            core_gate_items,
            gate_questions,
            batch_size=batch_size,
        )
        study2_gate = gate.score_gate(
            model,
            tokenizer,
            checkpoint,
            study2_gate_items,
            gate_questions,
            batch_size=batch_size,
        )
        gate_payload = {
            "mode": "chat",
            "core": core_gate,
            "study2": study2_gate,
        }
    elif checkpoint.family != "gpt2":
        core_gate = score_base_cloze_gate(
            model,
            tokenizer,
            checkpoint,
            core_gate_items,
            gate_questions,
            batch_size=batch_size,
        )
        gate_payload = {"mode": "base_cloze", "core": core_gate}

    if gpu is not None:
        torch.cuda.synchronize(gpu)
    total_seconds = time.perf_counter() - t0
    peak_gib = loading.peak_gpu_memory_gib(gpu)

    # 13. Save compact outputs, then write done.json SHA-256 manifest last.
    model_dir = out_dir / checkpoint.key
    model_dir.mkdir(parents=True, exist_ok=True)

    npz_path = model_dir / "projections.npz"
    np.savez_compressed(npz_path, **npz_payload)

    first_three = [
        {
            "id": frozen_items[i].item_id,
            "length": frozen_pos[i].length,
            "positions": dict(
                zip(frozen_pos[i].names, frozen_pos[i].indices, strict=True)
            ),
            "token_ids": dict(
                zip(frozen_pos[i].names, frozen_pos[i].token_ids, strict=True)
            ),
        }
        for i in range(min(3, len(frozen_items)))
    ]

    summary: dict[str, Any] = {
        "checkpoint": checkpoint.key,
        "repo_id": checkpoint.repo_id,
        "revision": checkpoint.revision,
        "family": checkpoint.family,
        "kind": checkpoint.kind,
        "dtype": loading.loaded_dtype_name(model, checkpoint, dtype_override),
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "batch_size": batch_size,
        "load_seconds": load_seconds,
        "total_seconds": total_seconds,
        "peak_gpu_memory_gib": peak_gib,
        "stack": loading.stack_info(gpu),
        "device_map_counts": loading.device_map_counts(model),
        "max_memory": dict(max_memory) if max_memory is not None else None,
        "scenarios_removed_label_words": removed_counts,
        "scenarios_train_count": len(tr_scen),
        "scenarios_val_count": len(va_scen),
        "positions": pos_names,
        "position_summaries": pos_summaries,
        "bank_val_aucs_prepared": bank_val_aucs_prepared,
        "bank_cosines_with_primary": bank_cosines_with_primary,
        "secondary_readers": sec_summary,
        "vad_orthogonalization": vad_summary,
        "geometry": {
            "early_layer": early_layer,
            "pca_explained_frozen": list(geom.pca_explained_frozen),
            "pca_explained_early": list(geom.pca_explained_early),
        },
        "transfer": {
            "cosine_direct_core": xfer.cosine_direct_core,
            "split_note": xfer.direct_split_note,
        },
        "slot_labels": list(slot_labels),
        "first_rendered_prompt": prompts.render_prompt(
            checkpoint, tokenizer, frozen_texts[0]
        ),
        "first_three_tokens": first_three,
    }
    if sf_summary is not None:
        summary["second_format"] = sf_summary

    summary_path = model_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    done_files: dict[str, str] = {
        "summary.json": _sha256_file(summary_path),
        "projections.npz": _sha256_file(npz_path),
    }
    if gate_payload is not None:
        gates_path = model_dir / "gates.json"
        gates_path.write_text(
            json.dumps(gate_payload, allow_nan=False) + "\n", encoding="utf-8"
        )
        done_files["gates.json"] = _sha256_file(gates_path)

    done_path = model_dir / "done.json"
    done_path.write_text(
        json.dumps(
            {
                "checkpoint": checkpoint.key,
                "completed_at_unix": time.time(),
                "files": done_files,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--checkpoint",
        choices=tuple(models.CHECKPOINTS),
        help="Single checkpoint key to run.",
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="Run all 15 checkpoints in primary-first order.",
    )
    group.add_argument(
        "--checkpoints",
        nargs="+",
        choices=tuple(models.CHECKPOINTS),
        help="Explicit ordered list of checkpoint keys to run.",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("data/main_pass"),
        help="Output root directory (default: data/main_pass).",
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
        help="Allow downloading pinned HF checkpoints.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip checkpoints whose done.json manifest already verifies.",
    )
    parser.add_argument(
        "--gpu-memory",
        default="21GiB",
        help="GPU 0 max memory cap (default: 21GiB for Colab L4).",
    )
    parser.add_argument(
        "--cpu-memory",
        default="40GiB",
        help="CPU max memory cap (default: 40GiB for Colab L4).",
    )
    parser.add_argument(
        "--clear-hf-cache",
        action="store_true",
        help="Delete each model's HF hub cache after successful completion.",
    )
    return parser


def _resolve_hf_hub_cache() -> pathlib.Path:
    env_hub = os.environ.get("HF_HUB_CACHE")
    if env_hub:
        return pathlib.Path(env_hub)
    env_home = os.environ.get("HF_HOME")
    if env_home:
        return pathlib.Path(env_home) / "hub"
    try:
        from huggingface_hub import constants as hf_constants

        return pathlib.Path(hf_constants.HF_HUB_CACHE)
    except ImportError:
        return pathlib.Path.home() / ".cache" / "huggingface" / "hub"


def _evict_hf_cache(repo_id: str) -> None:
    import shutil

    cache_dir = _resolve_hf_hub_cache()
    folder = cache_dir / f"models--{repo_id.replace('/', '--')}"
    if folder.exists():
        shutil.rmtree(folder, ignore_errors=True)


def main(argv: abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint for running one or all checkpoints in the main pass.

    Args:
        argv: Optional command-line arguments without the program name.

    Returns:
        Zero after all requested checkpoints complete.
    """
    import torch

    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.all:
        targets = list(DEFAULT_MODEL_ORDER)
    elif args.checkpoints:
        targets = list(args.checkpoints)
    else:
        targets = [args.checkpoint]

    datasets = DatasetPaths()
    max_memory: dict[int | str, str] = {
        0: args.gpu_memory,
        "cpu": args.cpu_memory,
    }

    for key in targets:
        model_dir = args.out / key
        if args.resume and is_model_done(model_dir):
            print(f"[skip] {key} already complete", flush=True)
            continue

        cp = models.CHECKPOINTS[key]
        print(f"[start] {key} ({cp.repo_id} @ {cp.revision[:8]})", flush=True)
        t_load = time.perf_counter()
        model, tokenizer = loading.load_checkpoint(
            cp,
            allow_download=args.allow_download,
            max_memory=max_memory,
        )
        load_seconds = time.perf_counter() - t_load
        succeeded = False
        try:
            summary = run_model_pass(
                model=model,
                tokenizer=tokenizer,
                checkpoint=cp,
                datasets=datasets,
                out_dir=args.out,
                batch_size=args.batch_size,
                load_seconds=load_seconds,
                max_memory=max_memory,
            )
            succeeded = True
            p0 = summary["position_summaries"]["prepared_response"]
            print(
                f"[done] {key} in {summary['total_seconds']:.1f}s "
                f"(load {load_seconds:.1f}s, L={p0['primary_layer']}, "
                f"val_auc={p0['primary_val_auc']:.3f}, "
                f"aipsy_auc={p0['aipsy_gate_auc']:.3f})",
                flush=True,
            )
        finally:
            del model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if succeeded and args.clear_hf_cache:
            _evict_hf_cache(cp.repo_id)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
