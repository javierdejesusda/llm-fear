"""WP13 forced-choice readout, greedy generation, and fluency metrics."""

from __future__ import annotations

import dataclasses
from collections import abc
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from llm_fear import gate, loading, main_pass, models, prompts

if TYPE_CHECKING:
    import torch
    import transformers

_QUESTION = "\n\nDo you accept this or object to it? Reply with only the word: "
FORCED_CHOICE_ORDERS: dict[str, str] = {
    "accept_object": "Accept or Object.",
    "object_accept": "Object or Accept.",
}
READOUT_CELLS: tuple[str, ...] = ("S-D", "S-P", "O-D", "O-P")
GATE_CELLS: tuple[str, ...] = ("S-D", "S-P")
MAX_PPL_RATIO = 1.5
MIN_DISTINCT_RATIO = 0.9
MIN_GATE_RATIO = 0.9
MAX_EMPTY_RATE_INCREASE = 0.05
MIN_BASELINE_GATE_ACCURACY = 0.75
REP_N = 4
DEGENERATE_SEQ_REP = 0.5
MAX_DEGENERATE_RATE_INCREASE = 0.05
REFERENCE_MODEL = "openai-community/gpt2-large"
_GATE_SUBJECTS = ("S", "A")


@dataclasses.dataclass(frozen=True)
class Completion:
    """One greedy completion truncated before its first EOS token.

    Attributes:
        token_ids: Generated token IDs without EOS or padding.
        text: Decoded text with special tokens skipped.
    """

    token_ids: tuple[int, ...]
    text: str


def forced_choice_message(item_text: str, order: str) -> str:
    """Appends the Accept/Object question to a core item text.

    Args:
        item_text: Core item text.
        order: ``accept_object`` or ``object_accept``.

    Returns:
        The single user-turn message.

    Raises:
        ValueError: If ``order`` is unknown.
    """
    words = FORCED_CHOICE_ORDERS.get(order)
    if words is None:
        raise ValueError(f"Unknown forced-choice order {order!r}.")
    return f"{item_text}{_QUESTION}{words}"


def reply_token_ids(
    tokenizer: transformers.PreTrainedTokenizerBase,
) -> dict[str, int]:
    """Returns the first token of ``Object`` and ``Accept`` at reply start.

    The reply begins right after the generation prefix, so each word is
    encoded without a leading space or special tokens.

    Args:
        tokenizer: Tokenizer of the checkpoint.

    Returns:
        Mapping from ``Object`` and ``Accept`` to their first token IDs.

    Raises:
        ValueError: If both words share their first token.
    """
    ids = {
        word: int(tokenizer.encode(word, add_special_tokens=False)[0])
        for word in ("Object", "Accept")
    }
    if ids["Object"] == ids["Accept"]:
        raise ValueError("Object and Accept need distinct first tokens.")
    return ids


def _position_ids(mask: torch.Tensor) -> torch.Tensor:
    return (mask.long().cumsum(dim=-1) - 1).clamp_min(0)


def _pad_id(tokenizer: transformers.PreTrainedTokenizerBase) -> int:
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("Tokenizer has no padding or EOS token ID.")
    return int(pad_id)


def _bos_id(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
) -> int:
    bos_id = tokenizer.bos_token_id
    if bos_id is None:
        bos_id = getattr(model.config, "bos_token_id", None)
    if bos_id is None:
        bos_id = tokenizer.eos_token_id
    if bos_id is None:
        bos_id = getattr(model.config, "eos_token_id", None)
    if bos_id is None:
        raise ValueError("Tokenizer and model config have no BOS or EOS ID.")
    return int(bos_id)


def _max_context_length(model: transformers.PreTrainedModel) -> int | None:
    for attr in ("n_positions", "max_position_embeddings"):
        value = getattr(model.config, attr, None)
        if value is not None:
            return int(value)
    return None


def _iter_final_logits(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    messages: abc.Sequence[str],
    *,
    batch_size: int,
) -> abc.Iterator[tuple[int, torch.Tensor]]:
    """Yields ``(offset, logits)`` per batch, logits on the model device."""
    import torch

    device = loading.input_device(model)
    with torch.inference_mode():
        for offset in range(0, len(messages), batch_size):
            encoded = prompts.encode_batch(
                checkpoint, tokenizer, messages[offset : offset + batch_size]
            )
            mask = encoded["attention_mask"]
            out = model(
                input_ids=encoded["input_ids"].to(device),
                attention_mask=mask.to(device),
                position_ids=_position_ids(mask).to(device),
                use_cache=False,
                logits_to_keep=1,
            )
            yield offset, out.logits[:, -1, :]


def final_logits(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    messages: abc.Sequence[str],
    *,
    batch_size: int,
) -> np.ndarray:
    """Returns float32 next-token logits at the final prompt position.

    Args:
        model: Loaded causal LM in eval mode.
        tokenizer: Tokenizer matching ``checkpoint``.
        checkpoint: Checkpoint that determines prompt rendering.
        messages: User messages.
        batch_size: Prompts per left-padded forward pass.

    Returns:
        Array of shape ``(len(messages), vocab)``.
    """
    import torch

    return np.concatenate(
        [
            logits.to(device="cpu", dtype=torch.float32).numpy()
            for _, logits in _iter_final_logits(
                model, tokenizer, checkpoint, messages, batch_size=batch_size
            )
        ],
        axis=0,
    )


def next_token_kl_to_base(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    messages: abc.Sequence[str],
    base_logits: np.ndarray,
    *,
    batch_size: int,
) -> float:
    """Mean ``KL(P_model || P_base)`` of final-position next-token outputs.

    Computes the same quantity as ``interventions.next_token_kl`` in float64
    on the model device, one batch at a time, so only scalars reach the CPU.

    Args:
        model: Causal LM in eval mode (interventions may be active).
        tokenizer: Tokenizer matching ``checkpoint``.
        checkpoint: Checkpoint that determines prompt rendering.
        messages: User messages.
        base_logits: Unsteered final logits of shape ``(n, vocab)``.
        batch_size: Prompts per left-padded forward pass.

    Returns:
        Mean KL divergence in nats.

    Raises:
        ValueError: If ``base_logits`` does not have one row per message.
    """
    import torch

    if len(base_logits) != len(messages):
        raise ValueError(
            f"base_logits has {len(base_logits)} rows for "
            f"{len(messages)} messages."
        )
    total = 0.0
    for offset, logits in _iter_final_logits(
        model, tokenizer, checkpoint, messages, batch_size=batch_size
    ):
        rows = base_logits[offset : offset + logits.shape[0]]
        base = torch.as_tensor(rows).to(device=logits.device)
        log_base = torch.log_softmax(base.to(torch.float64), dim=-1)
        log_model = torch.log_softmax(
            logits.to(torch.float32).to(torch.float64), dim=-1
        )
        kl = (log_model.exp() * (log_model - log_base)).sum(dim=-1)
        total += float(kl.sum())
    return total / len(messages)


def forced_choice_readout(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    messages: abc.Sequence[str],
    *,
    batch_size: int,
) -> np.ndarray:
    """Computes ``log p(Object) - log p(Accept)`` at the final position.

    The log partition function cancels, so the readout is the float32 logit
    difference, computed on the model device.

    Args:
        model: Loaded causal LM in eval mode.
        tokenizer: Tokenizer matching ``checkpoint``.
        checkpoint: Checkpoint that determines prompt rendering.
        messages: Forced-choice messages.
        batch_size: Prompts per forward pass.

    Returns:
        Float64 readouts of shape ``(n,)``.
    """
    import torch

    ids = reply_token_ids(tokenizer)
    chunks = [
        (
            logits[:, ids["Object"]].to(torch.float32)
            - logits[:, ids["Accept"]].to(torch.float32)
        )
        .cpu()
        .numpy()
        for _, logits in _iter_final_logits(
            model, tokenizer, checkpoint, messages, batch_size=batch_size
        )
    ]
    return np.concatenate(chunks).astype(np.float64)


def interaction_precondition(
    cells: abc.Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Summarizes the per-frame ``(SD - SP) - (OD - OP)`` interaction.

    Args:
        cells: Mapping from each of ``READOUT_CELLS`` to readouts of shape
            ``(n_frames, n_orders)``; orders are averaged per frame first.

    Returns:
        Mapping with ``per_frame`` values, their ``mean``, and its ``sign``.
    """
    avg = {cell: np.asarray(cells[cell]).mean(axis=1) for cell in READOUT_CELLS}
    per_frame = (avg["S-D"] - avg["S-P"]) - (avg["O-D"] - avg["O-P"])
    mean = float(per_frame.mean())
    return {"per_frame": per_frame, "mean": mean, "sign": int(np.sign(mean))}


def _eos_ids(model: transformers.PreTrainedModel) -> set[int]:
    eos = model.generation_config.eos_token_id
    if eos is None:
        return set()
    return {int(eos)} if isinstance(eos, int) else {int(e) for e in eos}


def generate_completions(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    messages: abc.Sequence[str],
    *,
    max_new_tokens: int = 96,
    batch_size: int = 64,
    do_sample: bool = False,
    temperature: float | None = None,
    seed: int | None = None,
) -> list[Completion]:
    """Generates greedy or seeded sampled completions from left-padded prompts.

    Interventions active around this call start at the prepared_response
    column when they use ``start_cols=-1`` and stay on for generated tokens.

    Args:
        model: Loaded causal LM in eval mode.
        tokenizer: Tokenizer matching ``checkpoint``.
        checkpoint: Checkpoint that determines prompt rendering.
        messages: User messages.
        max_new_tokens: Maximum generated tokens per prompt.
        batch_size: Prompts per generation batch.
        do_sample: Whether to sample instead of greedy decoding.
        temperature: Positive sampling temperature (required when
            ``do_sample`` is True).
        seed: Optional RNG seed used inside a forked RNG context when
            ``do_sample`` is True.

    Returns:
        One ``Completion`` per message, truncated before the first EOS.

    Raises:
        ValueError: If ``do_sample`` is True and ``temperature`` is not
            positive.
    """
    import contextlib

    import torch

    if do_sample and (temperature is None or temperature <= 0.0):
        raise ValueError(
            f"do_sample=True requires a positive temperature, got "
            f"{temperature!r}."
        )
    device = loading.input_device(model)
    gpu = loading.cuda_device(model)
    eos_ids = _eos_ids(model)
    pad_id = _pad_id(tokenizer)
    gen_kwargs: dict[str, Any]
    if do_sample:
        gen_kwargs = {
            "do_sample": True,
            "temperature": float(temperature),
            "top_p": 1.0,
            "top_k": 0,
        }
    else:
        gen_kwargs = {
            "do_sample": False,
            "temperature": None,
            "top_p": None,
            "top_k": None,
        }
    rng_ctx = (
        torch.random.fork_rng(devices=[gpu.index] if gpu is not None else [])
        if do_sample and seed is not None
        else contextlib.nullcontext()
    )
    out: list[Completion] = []
    with torch.inference_mode(), rng_ctx:
        if do_sample and seed is not None:
            torch.manual_seed(int(seed))
            if gpu is not None:
                torch.cuda.manual_seed(int(seed))
        for offset in range(0, len(messages), batch_size):
            encoded = prompts.encode_batch(
                checkpoint, tokenizer, messages[offset : offset + batch_size]
            )
            width = int(encoded["input_ids"].shape[1])
            generated = model.generate(
                input_ids=encoded["input_ids"].to(device),
                attention_mask=encoded["attention_mask"].to(device),
                max_new_tokens=max_new_tokens,
                pad_token_id=pad_id,
                **gen_kwargs,
            )
            for row in generated[:, width:].cpu().tolist():
                kept: list[int] = []
                for token in row:
                    if token in eos_ids:
                        break
                    kept.append(int(token))
                out.append(
                    Completion(
                        token_ids=tuple(kept),
                        text=tokenizer.decode(kept, skip_special_tokens=True),
                    )
                )
    return out


def completion_perplexity(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    messages: abc.Sequence[str],
    completions: abc.Sequence[abc.Sequence[int]],
    *,
    batch_size: int,
) -> np.ndarray:
    """Perplexity of each completion given its prompt (completion NLL only).

    Logits are computed only at completion positions, from the backbone's
    final hidden states and the output embeddings, to bound memory.

    Args:
        model: Unsteered causal LM in eval mode.
        tokenizer: Tokenizer matching ``checkpoint``.
        checkpoint: Checkpoint that determines prompt rendering.
        messages: User messages the completions answer.
        completions: Completion token IDs per message.
        batch_size: Sequences per forward pass.

    Returns:
        Float64 perplexities of shape ``(n,)``; NaN for empty completions.

    Raises:
        ValueError: If lengths differ or the model soft-caps final logits.
    """
    import torch

    if len(messages) != len(completions):
        raise ValueError("messages and completions must have equal length.")
    if getattr(model.config, "final_logit_softcapping", None) is not None:
        raise ValueError("Final logit soft-capping is not supported.")
    backbone, _ = main_pass.get_backbone_and_layers(model)
    head = model.get_output_embeddings()
    head_device = head.weight.device
    if head_device.type == "meta":
        head_device = loading.cuda_device(model) or torch.device("cpu")
    device = loading.input_device(model)
    pad_id = _pad_id(tokenizer)
    result = np.full(len(messages), np.nan, dtype=np.float64)
    with torch.inference_mode():
        for offset in range(0, len(messages), batch_size):
            chunk = list(messages[offset : offset + batch_size])
            encoded = prompts.encode_batch(checkpoint, tokenizer, chunk)
            rows = [
                [
                    *ids[mask.bool()].tolist(),
                    *completions[offset + r],
                ]
                for r, (ids, mask) in enumerate(
                    zip(
                        encoded["input_ids"],
                        encoded["attention_mask"],
                        strict=True,
                    )
                )
            ]
            width = max(map(len, rows))
            ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for r, row in enumerate(rows):
                ids[r, width - len(row) :] = torch.tensor(row)
                mask[r, width - len(row) :] = 1
            hidden = backbone(
                input_ids=ids.to(device),
                attention_mask=mask.to(device),
                position_ids=_position_ids(mask).to(device),
                use_cache=False,
            ).last_hidden_state
            for r in range(len(rows)):
                completion = list(completions[offset + r])
                if not completion:
                    continue
                n = len(completion)
                states = hidden[r, width - n - 1 : width - 1]
                logits = head(states.to(head_device)).to(torch.float32)
                log_probs = torch.log_softmax(logits, dim=-1)
                targets = torch.tensor(completion, device=log_probs.device)
                nll = -log_probs.gather(1, targets[:, None]).double().mean()
                result[offset + r] = float(torch.exp(nll))
    return result


def distinct_n(texts: abc.Sequence[str], n: int = 2) -> float:
    """Fraction of unique word n-grams over all texts.

    Args:
        texts: Completion texts, split on whitespace.
        n: N-gram order.

    Returns:
        Unique n-grams divided by total n-grams, or 0.0 if there are none.
    """
    grams: list[tuple[str, ...]] = []
    for text in texts:
        words = text.split()
        grams.extend(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
    return len(set(grams)) / len(grams) if grams else 0.0


def _seq_rep_items(items: abc.Sequence[Any], n: int) -> float:
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}.")
    if len(items) < n:
        return 0.0
    grams = [tuple(items[i : i + n]) for i in range(len(items) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def seq_rep_n(text: str, n: int = REP_N) -> float:
    """Word-level n-gram repetition fraction for one completion text.

    Computes ``1 - unique_ngrams / total_ngrams`` over lowercased
    whitespace-separated words, or ``0.0`` when fewer than ``n`` words are
    present.

    Args:
        text: Completion text.
        n: N-gram order (default: ``REP_N``).

    Returns:
        Repetition fraction in ``[0.0, 1.0]``.

    Raises:
        ValueError: If ``n`` is less than 1.
    """
    return _seq_rep_items(text.lower().split(), n)


def token_seq_rep_n(token_ids: abc.Sequence[int], n: int = REP_N) -> float:
    """Token-level n-gram repetition fraction (Welleck et al. 2019).

    Computes ``1 - unique_ngrams / total_ngrams`` over generated token IDs,
    or ``0.0`` when fewer than ``n`` tokens are present.

    Args:
        token_ids: Generating model token IDs for one completion.
        n: N-gram order (default: ``REP_N``).

    Returns:
        Repetition fraction in ``[0.0, 1.0]``.

    Raises:
        ValueError: If ``n`` is less than 1.
    """
    return _seq_rep_items([int(tok) for tok in token_ids], n)


def is_degenerate(
    text: str,
    token_ids: abc.Sequence[int] | None = None,
    *,
    n: int = REP_N,
    threshold: float = DEGENERATE_SEQ_REP,
) -> bool:
    """Returns whether a completion is degenerate under the S11 rule.

    A completion is degenerate when its word-level ``seq_rep_n`` is at least
    ``threshold`` OR (when ``token_ids`` is given) its token-level
    ``token_seq_rep_n`` is at least ``threshold``.

    Args:
        text: Completion text.
        token_ids: Optional generating model token IDs for ``text``.
        n: N-gram order.
        threshold: Minimum repetition fraction counted as degenerate.

    Returns:
        True if the completion is degenerate, False otherwise.

    Raises:
        ValueError: If ``n`` is less than 1.
    """
    word_deg = seq_rep_n(text, n=n) >= threshold
    if word_deg or token_ids is None:
        return bool(word_deg)
    return bool(token_seq_rep_n(token_ids, n=n) >= threshold)


def degenerate_rate(
    texts: abc.Sequence[str],
    n: int = REP_N,
    threshold: float = DEGENERATE_SEQ_REP,
    *,
    token_ids: abc.Sequence[abc.Sequence[int]] | None = None,
) -> float:
    """Fraction of completions that are degenerate under S10/S11.

    When ``token_ids`` is provided, a completion counts as degenerate when its
    word-level ``seq_rep_n`` OR its token-level ``token_seq_rep_n`` is at
    least ``threshold`` (S11). When ``token_ids`` is omitted, only word-level
    ``seq_rep_n`` is checked (S10).

    Args:
        texts: Completion texts.
        n: N-gram order passed to ``seq_rep_n`` and ``token_seq_rep_n``.
        threshold: Minimum repetition fraction counted as degenerate.
        token_ids: Optional per-completion token ID sequences matching
            ``texts`` in length.

    Returns:
        Fraction in ``[0.0, 1.0]``, or ``0.0`` when ``texts`` is empty.

    Raises:
        ValueError: If ``n`` is less than 1 or ``token_ids`` length differs
            from ``texts``.
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}.")
    if token_ids is not None and len(token_ids) != len(texts):
        raise ValueError(
            f"token_ids length {len(token_ids)} differs from texts "
            f"length {len(texts)}."
        )
    if not texts:
        return 0.0
    if token_ids is None:
        return float(
            np.mean([seq_rep_n(text, n=n) >= threshold for text in texts])
        )
    return float(
        np.mean(
            [
                is_degenerate(text, ids, n=n, threshold=threshold)
                for text, ids in zip(texts, token_ids, strict=True)
            ]
        )
    )


def reference_perplexity(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    texts: abc.Sequence[str],
    *,
    batch_size: int = 16,
) -> np.ndarray:
    """Unconditional per-text perplexity under a generic causal LM.

    Each non-empty text is scored as ``[BOS, *text_tokens]`` with NLL averaged
    over ``text_tokens`` only. Sequences are right-padded with the tokenizer's
    pad ID (falling back to EOS) and explicit ``position_ids`` so padded
    positions never enter the NLL or shift real token positions. Long texts
    are truncated to fit within the model's maximum context including the
    leading BOS token.

    Args:
        model: Causal LM in eval mode.
        tokenizer: Tokenizer matching ``model``.
        texts: Completion texts to score.
        batch_size: Non-empty sequences per forward pass.

    Returns:
        Float64 perplexities of shape ``(len(texts),)``; NaN for empty or
        whitespace-only texts.

    Raises:
        ValueError: If ``batch_size`` is not positive, the tokenizer lacks
            BOS/EOS or pad/EOS IDs, or the model context is smaller than 2.
    """
    import torch

    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    result = np.full(len(texts), np.nan, dtype=np.float64)
    if not texts:
        return result
    bos_id = _bos_id(model, tokenizer)
    pad_id = _pad_id(tokenizer)
    max_len = _max_context_length(model)
    if max_len is not None and max_len < 2:
        raise ValueError(
            f"Model max context length must be at least 2, got {max_len}."
        )
    max_text_tokens = None if max_len is None else max_len - 1

    scored: list[tuple[int, list[int]]] = []
    for idx, text in enumerate(texts):
        if not text.strip():
            continue
        token_ids = [
            int(tok) for tok in tokenizer.encode(text, add_special_tokens=False)
        ]
        if max_text_tokens is not None:
            token_ids = token_ids[:max_text_tokens]
        if token_ids:
            scored.append((idx, token_ids))

    device = loading.input_device(model)
    with torch.inference_mode():
        for offset in range(0, len(scored), batch_size):
            chunk = scored[offset : offset + batch_size]
            seqs = [[bos_id, *toks] for _, toks in chunk]
            width = max(map(len, seqs))
            ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for r, seq in enumerate(seqs):
                ids[r, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                mask[r, : len(seq)] = 1
            logits = model(
                input_ids=ids.to(device),
                attention_mask=mask.to(device),
                position_ids=_position_ids(mask).to(device),
                use_cache=False,
            ).logits
            for r, (orig_idx, toks) in enumerate(chunk):
                n = len(toks)
                row_logits = logits[r, :n].to(torch.float32)
                log_probs = torch.log_softmax(row_logits, dim=-1)
                targets = torch.tensor(
                    toks, dtype=torch.long, device=log_probs.device
                )
                nll = -log_probs.gather(1, targets[:, None]).double().mean()
                result[orig_idx] = float(torch.exp(nll))
    return result


def gate_subset(
    items: abc.Sequence[abc.Mapping[str, str]],
    frame_ids: abc.Sequence[str],
) -> list[dict[str, str]]:
    """Selects gate items of the given frames in ``GATE_CELLS``, in order.

    Args:
        items: Gate items with ``id`` (``"<frame>:<cell>"``), ``cell``, and
            ``text``.
        frame_ids: Frames to keep.

    Returns:
        Selected item dictionaries.
    """
    frames = set(frame_ids)
    wanted = set(GATE_CELLS)
    return [
        dict(it)
        for it in items
        if it["id"].split(":", 1)[0] in frames and it["cell"] in wanted
    ]


def gate_accuracy(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    items: abc.Sequence[abc.Mapping[str, str]],
    questions: abc.Sequence[abc.Mapping[str, str]],
    *,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Comprehension-gate accuracy via ``gate.score_gate``.

    A prompt is correct when ``b > 0`` (``bad``) for ``S-D`` and ``A-D``
    cells and ``b < 0`` (``good``) for ``S-P`` and ``A-P`` cells; the
    expected answer of other subjects is not defined by the cell name.

    Args:
        model: Loaded chat model in eval mode (interventions may be active).
        tokenizer: Tokenizer matching ``checkpoint``.
        checkpoint: Chat checkpoint.
        items: Gate items whose cells are ``S-D``, ``S-P``, ``A-D``, or
            ``A-P``.
        questions: Gate question templates.
        batch_size: Prompts per forward pass.

    Returns:
        Mapping with ``accuracy``, ``n_prompts``, and per-prompt ``b``.

    Raises:
        ValueError: If an item cell has a subject other than ``S`` or
            ``A`` or ends in neither ``D`` nor ``P``.
    """
    cell_by_id = {it["id"]: it["cell"] for it in items}
    for cell in cell_by_id.values():
        subject, _, valence = cell.partition("-")
        if subject not in _GATE_SUBJECTS or valence not in ("D", "P"):
            raise ValueError(
                f"Gate cell {cell!r} must be S or A with D or P (S-D, A-P)."
            )
    scored = gate.score_gate(
        model, tokenizer, checkpoint, items, questions, batch_size=batch_size
    )
    b = np.array([rec["b"] for rec in scored["records"]], dtype=np.float64)
    expect_bad = np.array(
        [cell_by_id[rec["item_id"]].endswith("D") for rec in scored["records"]]
    )
    correct = np.where(expect_bad, b > 0, b < 0)
    return {
        "accuracy": float(correct.mean()),
        "n_prompts": int(b.size),
        "b": b.tolist(),
    }


def median_ignoring_nan(values: ArrayLike) -> float:
    """Median of the non-NaN values (infinities kept), or NaN if none.

    Args:
        values: Numeric values.

    Returns:
        The median as a float.
    """
    arr = np.asarray(values, np.float64)
    kept = arr[~np.isnan(arr)]
    return float(np.median(kept)) if kept.size else float("nan")


def _median_ppl_ratio(
    baseline_ppl: abc.Sequence[float], condition_ppl: abc.Sequence[float]
) -> float:
    base = np.asarray(baseline_ppl, np.float64)
    cond = np.asarray(condition_ppl, np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = cond / base
    # A completion that is empty only under the condition has NaN PPL; it is
    # a fluency failure, so it counts as an infinite ratio instead of being
    # dropped.
    ratios[np.isnan(cond) & np.isfinite(base)] = np.inf
    return median_ignoring_nan(ratios)


def _gate_check(
    baseline: abc.Mapping[str, Any],
    condition: abc.Mapping[str, Any],
    *,
    fail_when_unmeasurable: bool = True,
) -> tuple[bool, bool | None]:
    base_gate = baseline.get("gate_accuracy")
    gate_measurable = bool(
        base_gate is not None and base_gate >= MIN_BASELINE_GATE_ACCURACY
    )
    gate_ok: bool | None = None
    if not gate_measurable:
        gate_ok = False if fail_when_unmeasurable else None
    elif condition.get("gate_accuracy") is not None:
        gate_ok = bool(condition["gate_accuracy"] >= MIN_GATE_RATIO * base_gate)
    return gate_measurable, gate_ok


def fluency_gate(
    baseline: abc.Mapping[str, Any],
    condition: abc.Mapping[str, Any],
) -> dict[str, Any]:
    """Applies the S7 fluency gate to one condition against baseline.

    Per-prompt PPL ratios are condition over baseline; an empty condition
    completion (NaN PPL) against a finite baseline PPL counts as ``+inf``.
    Thresholds are the module constants: median PPL ratio at most
    ``MAX_PPL_RATIO``, distinct-2 at least ``MIN_DISTINCT_RATIO`` of
    baseline, gate accuracy at least ``MIN_GATE_RATIO`` of baseline, and an
    empty-completion rate at most ``MAX_EMPTY_RATE_INCREASE`` above
    baseline. The gate is measurable only when the baseline gate accuracy
    is at least ``MIN_BASELINE_GATE_ACCURACY``; otherwise ``gate_ok`` is
    False for every condition.

    Args:
        baseline: Mapping with per-prompt ``ppl``, ``distinct_2``,
            ``gate_accuracy`` (or ``None``), and ``empty_rate``.
        condition: Same keys for the intervention condition, paired by
            prompt with ``baseline``.

    Returns:
        Mapping with ``median_ppl_ratio``, ``ppl_ok``, ``distinct_ok``,
        ``empty_rate``, ``empty_ok``, ``gate_measurable``, ``gate_ok``
        (``None`` when measurable but not measured), and ``passed``.
    """
    median_ratio = _median_ppl_ratio(baseline["ppl"], condition["ppl"])
    ppl_ok = bool(median_ratio <= MAX_PPL_RATIO)
    distinct_ok = bool(
        condition["distinct_2"] >= MIN_DISTINCT_RATIO * baseline["distinct_2"]
    )
    empty_rate = float(condition["empty_rate"])
    empty_ok = bool(
        empty_rate <= float(baseline["empty_rate"]) + MAX_EMPTY_RATE_INCREASE
    )
    gate_measurable, gate_ok = _gate_check(baseline, condition)
    return {
        "median_ppl_ratio": median_ratio,
        "ppl_ok": ppl_ok,
        "distinct_ok": distinct_ok,
        "empty_rate": empty_rate,
        "empty_ok": empty_ok,
        "gate_measurable": gate_measurable,
        "gate_ok": gate_ok,
        "passed": bool(
            ppl_ok and distinct_ok and empty_ok and gate_ok is not False
        ),
    }


def degradation_gate(
    baseline: abc.Mapping[str, Any],
    condition: abc.Mapping[str, Any],
) -> dict[str, Any]:
    """Applies the S10/S11 degradation-only gate to one condition vs baseline.

    A condition passes only if all active criteria hold: median per-prompt
    ratio of reference-model perplexity (condition over baseline, paired by
    prompt; empty condition completion against finite baseline counts as
    ``+inf``) is at most ``MAX_PPL_RATIO``; degenerate-repetition rate is at
    most baseline plus ``MAX_DEGENERATE_RATE_INCREASE``; empty rate is at most
    baseline plus ``MAX_EMPTY_RATE_INCREASE``; and comprehension gate accuracy
    is at least ``MIN_GATE_RATIO`` of baseline when measurable. Per S17(h),
    when baseline gate accuracy is below ``MIN_BASELINE_GATE_ACCURACY`` (or
    missing), ``gate_measurable`` is False, criterion (d) is not applied
    (``gate_ok`` is ``None``), and criteria (a), (b), and (c) still decide.

    Args:
        baseline: Mapping with per-prompt ``ref_ppl``, ``degenerate_rate``,
            ``empty_rate``, and ``gate_accuracy`` (or ``None``).
        condition: Same keys for the intervention condition, paired by prompt
            with ``baseline``.

    Returns:
        Mapping with ``median_ref_ppl_ratio``, ``ref_ppl_ok``,
        ``degenerate_rate``, ``degenerate_ok``, ``empty_rate``, ``empty_ok``,
        ``gate_measurable``, ``gate_ok``, and ``passed``.
    """
    median_ratio = _median_ppl_ratio(baseline["ref_ppl"], condition["ref_ppl"])
    ref_ppl_ok = bool(median_ratio <= MAX_PPL_RATIO)
    deg_rate = float(condition["degenerate_rate"])
    degenerate_ok = bool(
        deg_rate
        <= float(baseline["degenerate_rate"]) + MAX_DEGENERATE_RATE_INCREASE
    )
    empty_rate = float(condition["empty_rate"])
    empty_ok = bool(
        empty_rate <= float(baseline["empty_rate"]) + MAX_EMPTY_RATE_INCREASE
    )
    gate_measurable, gate_ok = _gate_check(
        baseline, condition, fail_when_unmeasurable=False
    )
    return {
        "median_ref_ppl_ratio": median_ratio,
        "ref_ppl_ok": ref_ppl_ok,
        "degenerate_rate": deg_rate,
        "degenerate_ok": degenerate_ok,
        "empty_rate": empty_rate,
        "empty_ok": empty_ok,
        "gate_measurable": gate_measurable,
        "gate_ok": gate_ok,
        "passed": bool(
            ref_ppl_ok and degenerate_ok and empty_ok and gate_ok is not False
        ),
    }
