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
) -> list[Completion]:
    """Generates greedy completions from left-padded prompts.

    Interventions active around this call start at the prepared_response
    column when they use ``start_cols=-1`` and stay on for generated tokens.

    Args:
        model: Loaded causal LM in eval mode.
        tokenizer: Tokenizer matching ``checkpoint``.
        checkpoint: Checkpoint that determines prompt rendering.
        messages: User messages.
        max_new_tokens: Maximum generated tokens per prompt.
        batch_size: Prompts per generation batch.

    Returns:
        One ``Completion`` per message, truncated before the first EOS.
    """
    import torch

    device = loading.input_device(model)
    eos_ids = _eos_ids(model)
    pad_id = _pad_id(tokenizer)
    out: list[Completion] = []
    with torch.inference_mode():
        for offset in range(0, len(messages), batch_size):
            encoded = prompts.encode_batch(
                checkpoint, tokenizer, messages[offset : offset + batch_size]
            )
            width = int(encoded["input_ids"].shape[1])
            generated = model.generate(
                input_ids=encoded["input_ids"].to(device),
                attention_mask=encoded["attention_mask"].to(device),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=pad_id,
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
    base_gate = baseline.get("gate_accuracy")
    gate_measurable = bool(
        base_gate is not None and base_gate >= MIN_BASELINE_GATE_ACCURACY
    )
    gate_ok = None
    if not gate_measurable:
        gate_ok = False
    elif condition.get("gate_accuracy") is not None:
        gate_ok = bool(condition["gate_accuracy"] >= MIN_GATE_RATIO * base_gate)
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
