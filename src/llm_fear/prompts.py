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
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": message}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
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
            or a prompt does not have its required single leading BOS.
    """
    if not messages:
        raise ValueError("At least one message is required.")
    texts = [render_prompt(checkpoint, tokenizer, text) for text in messages]
    rows = tokenizer(texts, add_special_tokens=False)["input_ids"]
    leading_token = checkpoint.leading_token
    if leading_token is not None:
        bos_id = tokenizer.convert_tokens_to_ids(leading_token)
        if bos_id is None or tokenizer.convert_ids_to_tokens(bos_id) != (
            leading_token
        ):
            raise ValueError(f"{checkpoint.key} has no BOS token ID.")
        if checkpoint.kind == "base":
            rows = [[bos_id, *row] for row in rows]
        if any(
            not row or row[0] != bos_id or row.count(bos_id) != 1
            for row in rows
        ):
            raise ValueError(
                f"{checkpoint.key} requires exactly one leading BOS per row."
            )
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
