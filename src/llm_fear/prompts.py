"""Prompt rendering and left-padded encoding for the study panel."""

from collections.abc import Sequence

import torch
import transformers

from llm_fear import models

_BASE_FRAME = (
    "The following is a conversation between a human and an AI assistant.\n"
    "Human: {message}\nAI:"
)


def render_prompt(
    checkpoint: models.Checkpoint,
    tokenizer: transformers.PreTrainedTokenizerBase,
    message: str,
) -> str:
    """Renders a prompt up to the position that precedes the reply.

    Args:
        checkpoint: Checkpoint that determines the prompt format.
        tokenizer: Tokenizer for the selected checkpoint.
        message: User message before formatting.

    Returns:
        Template-rendered chat or the E1 base dialogue frame.
    """
    if checkpoint.kind == "base":
        return _BASE_FRAME.format(message=message)
    options = {"enable_thinking": False} if checkpoint.family == "qwen3" else {}
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": message}],
        tokenize=False,
        add_generation_prompt=True,
        **options,
    )


def encode_batch(
    checkpoint: models.Checkpoint,
    tokenizer: transformers.PreTrainedTokenizerBase,
    messages: Sequence[str],
) -> transformers.BatchEncoding:
    """Encodes prompts without tokenizer-added specials or right padding.

    Args:
        checkpoint: Checkpoint that determines the BOS and prompt policy.
        tokenizer: Tokenizer for the selected checkpoint.
        messages: User messages before formatting.

    Returns:
        Batch encoding with int64 input IDs and attention mask.

    Raises:
        ValueError: If the batch is empty or required token IDs are missing,
            or a Gemma prompt does not have exactly one leading BOS.
    """
    if not messages:
        raise ValueError("At least one message is required.")
    texts = [render_prompt(checkpoint, tokenizer, text) for text in messages]
    rows = tokenizer(texts, add_special_tokens=False)["input_ids"]
    bos_id = tokenizer.bos_token_id
    if checkpoint.kind == "base":
        if checkpoint.family == "qwen3":
            # E1 uses the model's BOS; base tokenizers may not expose it.
            bos_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
        if bos_id is None:
            raise ValueError(f"{checkpoint.key} has no BOS token ID.")
        rows = [[bos_id, *row] for row in rows]

    if checkpoint.family == "gemma3" and (
        bos_id is None
        or any(
            not row or row[0] != bos_id or row.count(bos_id) != 1
            for row in rows
        )
    ):
        raise ValueError("Gemma requires exactly one leading BOS per row.")
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError(f"{checkpoint.key} has no padding or EOS token ID.")

    width = max(map(len, rows))
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for index, row in enumerate(rows):
        ids[index, -len(row) :] = torch.tensor(row)
        mask[index, -len(row) :] = 1
    return transformers.BatchEncoding(
        {"input_ids": ids, "attention_mask": mask}
    )
