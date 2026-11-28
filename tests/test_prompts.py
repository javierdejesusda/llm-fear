"""Tests for prompt templates, BOS handling and padding."""

import huggingface_hub
import pytest
import transformers
from huggingface_hub import errors

QWEN_SIZES = ("0.6b", "1.7b", "4b", "8b")
MESSAGES = ("short", "long long")
EXPECTED_BASE = (
    "The following is a conversation between a human and an AI assistant.\n"
    "Human: short\nAI:"
)


@pytest.mark.parametrize("size", QWEN_SIZES)
def test_qwen_chat_ends_at_non_thinking_generation_token(size: str) -> None:
    from llm_fear import models, prompts

    spec = models.CHECKPOINTS[f"qwen3-{size}"]
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        spec.repo_id, revision=spec.revision, token=False
    )
    assert prompts.render_prompt(spec, tokenizer, "short").endswith("\n\n")
    encoded = prompts.encode_batch(spec, tokenizer, MESSAGES)
    assert encoded["input_ids"][:, -1].tolist() == [271, 271]
    assert encoded["input_ids"][0, -encoded["attention_mask"][0].sum()] == (
        tokenizer.convert_tokens_to_ids("<|im_start|>")
    )


@pytest.mark.parametrize("size", QWEN_SIZES)
def test_qwen_base_ignores_chat_template_and_prepends_bos(size: str) -> None:
    from llm_fear import models, prompts

    spec = models.CHECKPOINTS[f"qwen3-{size}-base"]
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        spec.repo_id, revision=spec.revision, token=False
    )
    assert tokenizer.chat_template
    assert prompts.render_prompt(spec, tokenizer, "short") == EXPECTED_BASE
    encoded = prompts.encode_batch(spec, tokenizer, MESSAGES)
    first = encoded["input_ids"][0][encoded["attention_mask"][0].bool()]
    assert first.tolist() == [151643] + tokenizer.encode(
        EXPECTED_BASE, add_special_tokens=False
    )


def test_gpt2_prepends_bos_and_left_pads() -> None:
    from llm_fear import models, prompts

    spec = models.CHECKPOINTS["gpt2"]
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        spec.repo_id, revision=spec.revision, token=False
    )
    encoded = prompts.encode_batch(spec, tokenizer, MESSAGES)
    first = encoded["input_ids"][0][encoded["attention_mask"][0].bool()]
    assert first.tolist() == [50256] + tokenizer.encode(
        EXPECTED_BASE, add_special_tokens=False
    )
    assert encoded["attention_mask"][0, 0].item() == 0
    assert encoded["attention_mask"][:, -1].tolist() == [1, 1]


def assert_one_bos(encoded: transformers.BatchEncoding, bos_id: int) -> None:
    for ids, mask in zip(
        encoded["input_ids"], encoded["attention_mask"], strict=True
    ):
        row = ids[mask.bool()].tolist()
        assert row[0] == bos_id
        assert row.count(bos_id) == 1


@pytest.mark.parametrize("key", ("gemma-3-1b-it", "gemma-3-1b-pt"))
def test_gemma_single_bos_with_local_tokenizer(
    key: str, tiny_tokenizer: transformers.PreTrainedTokenizerFast
) -> None:
    from llm_fear import models, prompts

    encoded = prompts.encode_batch(
        models.CHECKPOINTS[key], tiny_tokenizer, MESSAGES
    )
    assert_one_bos(encoded, 1)


@pytest.mark.parametrize(
    "key", ("gemma-3-1b-it", "gemma-3-1b-pt", "gemma-3-4b-it")
)
def test_gemma_single_bos_with_checkpoint_tokenizer(key: str) -> None:
    from llm_fear import models

    spec = models.CHECKPOINTS[key]
    try:
        huggingface_hub.hf_hub_download(
            spec.repo_id, "tokenizer_config.json", revision=spec.revision
        )
    except errors.GatedRepoError:
        pytest.skip("gated: Hugging Face access not granted")

    from llm_fear import prompts

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        spec.repo_id, revision=spec.revision
    )
    encoded = prompts.encode_batch(spec, tokenizer, MESSAGES)
    assert_one_bos(encoded, tokenizer.bos_token_id)
