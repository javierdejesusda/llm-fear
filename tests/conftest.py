"""CPU-only model and tokenizer fixtures."""

from __future__ import annotations

import os
from collections import abc
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    import transformers

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

_VOCAB_SIZE = 64
_HIDDEN_SIZE = 32
_MAX_POSITIONS = 32
_LAYER_COUNT = 3
_HEAD_COUNT = 4


@pytest.fixture(scope="session")
def cpu_threads() -> None:
    """Keeps tiny forwards from exhausting CPU threads."""
    import torch

    torch.set_num_threads(1)


def _build_seeded[ModelT: transformers.PreTrainedModel](
    build: abc.Callable[[], ModelT],
) -> ModelT:
    import torch

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        return build().eval()


@pytest.fixture
def tiny_gpt2(cpu_threads: None) -> transformers.GPT2LMHeadModel:
    """Builds a seeded GPT-2 without accessing any checkpoint."""
    import transformers

    config = transformers.GPT2Config(
        vocab_size=_VOCAB_SIZE,
        n_positions=_MAX_POSITIONS,
        n_embd=_HIDDEN_SIZE,
        n_layer=_LAYER_COUNT,
        n_head=_HEAD_COUNT,
        bos_token_id=1,
        eos_token_id=2,
    )
    return _build_seeded(lambda: transformers.GPT2LMHeadModel(config))


@pytest.fixture(params=("gpt2", "qwen3", "gemma3-text", "gemma3-multimodal"))
def tiny_decoder(
    request: pytest.FixtureRequest, tiny_gpt2: transformers.GPT2LMHeadModel
) -> transformers.PreTrainedModel:
    """Provides a checkpoint-free decoder for each supported architecture."""
    import transformers

    if request.param == "gpt2":
        return tiny_gpt2
    text_args = {
        "vocab_size": _VOCAB_SIZE,
        "hidden_size": _HIDDEN_SIZE,
        "intermediate_size": 2 * _HIDDEN_SIZE,
        "num_hidden_layers": _LAYER_COUNT,
        "num_attention_heads": _HEAD_COUNT,
        "num_key_value_heads": 2,
        "head_dim": _HIDDEN_SIZE // _HEAD_COUNT,
        "max_position_embeddings": _MAX_POSITIONS,
    }
    if request.param == "qwen3":
        config = transformers.Qwen3Config(**text_args)
        return _build_seeded(lambda: transformers.Qwen3ForCausalLM(config))
    text = transformers.Gemma3TextConfig(**text_args)
    if request.param == "gemma3-text":
        return _build_seeded(lambda: transformers.Gemma3ForCausalLM(text))
    vision = transformers.SiglipVisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=_HEAD_COUNT,
        image_size=8,
        patch_size=4,
    )
    multimodal = transformers.Gemma3Config(
        text_config=text, vision_config=vision, mm_tokens_per_image=4
    )
    model = _build_seeded(
        lambda: transformers.AutoModelForCausalLM.from_config(multimodal)
    )
    assert isinstance(model, transformers.Gemma3ForConditionalGeneration)
    return model


@pytest.fixture
def tiny_tokenizer() -> transformers.PreTrainedTokenizerFast:
    """Provides a real fast tokenizer with a BOS post-processor."""
    import tokenizers
    import transformers

    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(
            {
                "<pad>": 0,
                "<bos>": 1,
                "<unk>": 2,
                "short": 3,
                "long": 4,
                "<|endoftext|>": 5,
            },
            unk_token="<unk>",
        )
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    backend.post_processor = tokenizers.processors.TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", 1)]
    )
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        bos_token="<bos>",
        unk_token="<unk>",
        chat_template=(
            "{{ bos_token }}{{ messages[0]['content'] }}"
            "{% if add_generation_prompt %} model{% endif %}"
        ),
    )
