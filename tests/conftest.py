"""CPU-only model and tokenizer fixtures."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    import transformers

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


@pytest.fixture(scope="session")
def cpu_threads() -> None:
    """Keeps tiny forwards from exhausting CPU threads."""
    import torch

    torch.set_num_threads(1)


@pytest.fixture
def tiny_gpt2(cpu_threads: None) -> transformers.GPT2LMHeadModel:
    """Builds a seeded GPT-2 without accessing any checkpoint."""
    import torch
    import transformers

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        config = transformers.GPT2Config(
            vocab_size=64,
            n_positions=32,
            n_embd=32,
            n_layer=3,
            n_head=4,
            bos_token_id=1,
            eos_token_id=2,
        )
        return transformers.GPT2LMHeadModel(config).eval()


@pytest.fixture
def tiny_tokenizer() -> transformers.PreTrainedTokenizerFast:
    """Provides a real fast tokenizer with a BOS post-processor."""
    import tokenizers
    import transformers

    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(
            {"<pad>": 0, "<bos>": 1, "<unk>": 2, "short": 3, "long": 4},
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
