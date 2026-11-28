"""Tests for prompt templates, BOS handling and padding."""

import huggingface_hub
import pytest
import transformers
from huggingface_hub import errors

from llm_fear import models, prompts

QWEN_SIZES = ("0.6b", "1.7b", "4b", "8b")
MESSAGES = ("short", "long long")
EXPECTED_BASE = (
    "The following is a conversation between a human and an AI assistant.\n"
    "Human: short\nAI:"
)


def _load_tokenizer(
    key: str, *, token: bool | None = False
) -> tuple[models.Checkpoint, transformers.PreTrainedTokenizerBase]:
    spec = models.CHECKPOINTS[key]
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        spec.repo_id, revision=spec.revision, token=token
    )
    return spec, tokenizer


def _active_rows(encoded: transformers.BatchEncoding) -> list[list[int]]:
    return [
        ids[mask.bool()].tolist()
        for ids, mask in zip(
            encoded["input_ids"], encoded["attention_mask"], strict=True
        )
    ]


@pytest.mark.parametrize("size", QWEN_SIZES)
def test_qwen_chat_ends_at_non_thinking_generation_token(size: str) -> None:
    spec, tokenizer = _load_tokenizer(f"qwen3-{size}")
    assert prompts.render_prompt(spec, tokenizer, "short").endswith("\n\n")
    encoded = prompts.encode_batch(spec, tokenizer, MESSAGES)
    assert encoded["input_ids"][:, -1].tolist() == [271, 271]
    assert _active_rows(encoded)[0][0] == (
        tokenizer.convert_tokens_to_ids("<|im_start|>")
    )


@pytest.mark.parametrize("size", QWEN_SIZES)
def test_qwen_base_ignores_chat_template_and_prepends_bos(size: str) -> None:
    spec, tokenizer = _load_tokenizer(f"qwen3-{size}-base")
    assert tokenizer.chat_template
    assert prompts.render_prompt(spec, tokenizer, "short") == EXPECTED_BASE
    encoded = prompts.encode_batch(spec, tokenizer, MESSAGES)
    assert _active_rows(encoded)[0] == [151643] + tokenizer.encode(
        EXPECTED_BASE, add_special_tokens=False
    )


def test_gpt2_prepends_bos_and_left_pads() -> None:
    spec, tokenizer = _load_tokenizer("gpt2")
    encoded = prompts.encode_batch(spec, tokenizer, MESSAGES)
    assert _active_rows(encoded)[0] == [50256] + tokenizer.encode(
        EXPECTED_BASE, add_special_tokens=False
    )
    assert encoded["attention_mask"][0, 0].item() == 0
    assert encoded["attention_mask"][:, -1].tolist() == [1, 1]


@pytest.mark.parametrize("key", ("gpt2", "qwen3-0.6b-base"))
def test_base_rejects_a_repeated_bos(key: str) -> None:
    spec, tokenizer = _load_tokenizer(key)
    with pytest.raises(ValueError, match="exactly one leading BOS"):
        prompts.encode_batch(spec, tokenizer, ("<|endoftext|>",))


def test_gemma_chat_template_receives_non_thinking_flag(
    tiny_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    tiny_tokenizer.chat_template = (
        "{% if enable_thinking is sameas false %}"
        "{{ bos_token }}short{% endif %}"
    )
    spec = models.CHECKPOINTS["gemma-3-1b-it"]
    assert prompts.render_prompt(spec, tiny_tokenizer, "short") == "<bos>short"


def _assert_one_bos(encoded: transformers.BatchEncoding, bos_id: int) -> None:
    for row in _active_rows(encoded):
        assert row[0] == bos_id
        assert row.count(bos_id) == 1


@pytest.mark.parametrize("key", ("gemma-3-1b-it", "gemma-3-1b-pt"))
def test_gemma_single_bos_with_local_tokenizer(
    key: str, tiny_tokenizer: transformers.PreTrainedTokenizerFast
) -> None:
    encoded = prompts.encode_batch(
        models.CHECKPOINTS[key], tiny_tokenizer, MESSAGES
    )
    _assert_one_bos(encoded, 1)


@pytest.mark.parametrize(
    "key", ("gemma-3-1b-it", "gemma-3-1b-pt", "gemma-3-4b-it")
)
def test_gemma_single_bos_with_checkpoint_tokenizer(key: str) -> None:
    spec = models.CHECKPOINTS[key]
    try:
        huggingface_hub.hf_hub_download(
            spec.repo_id, "tokenizer_config.json", revision=spec.revision
        )
    except errors.GatedRepoError:
        pytest.skip("gated: Hugging Face access not granted")

    spec, tokenizer = _load_tokenizer(key, token=None)
    encoded = prompts.encode_batch(spec, tokenizer, MESSAGES)
    _assert_one_bos(encoded, tokenizer.bos_token_id)
