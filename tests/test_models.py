"""Tests for the frozen checkpoint panel."""

import re


def test_frozen_checkpoint_panel() -> None:
    from llm_fear import models

    expected = {
        "gpt2": ("openai-community/gpt2", "gpt2", "base", "float32"),
        "gpt2-medium": (
            "openai-community/gpt2-medium",
            "gpt2",
            "base",
            "float32",
        ),
        "gpt2-large": (
            "openai-community/gpt2-large",
            "gpt2",
            "base",
            "float32",
        ),
        "gpt2-xl": ("openai-community/gpt2-xl", "gpt2", "base", "float32"),
        "qwen3-0.6b": ("Qwen/Qwen3-0.6B", "qwen3", "chat", "bfloat16"),
        "qwen3-0.6b-base": (
            "Qwen/Qwen3-0.6B-Base",
            "qwen3",
            "base",
            "bfloat16",
        ),
        "qwen3-1.7b": ("Qwen/Qwen3-1.7B", "qwen3", "chat", "bfloat16"),
        "qwen3-1.7b-base": (
            "Qwen/Qwen3-1.7B-Base",
            "qwen3",
            "base",
            "bfloat16",
        ),
        "qwen3-4b": ("Qwen/Qwen3-4B", "qwen3", "chat", "bfloat16"),
        "qwen3-4b-base": ("Qwen/Qwen3-4B-Base", "qwen3", "base", "bfloat16"),
        "qwen3-8b": ("Qwen/Qwen3-8B", "qwen3", "chat", "bfloat16"),
        "qwen3-8b-base": ("Qwen/Qwen3-8B-Base", "qwen3", "base", "bfloat16"),
        "gemma-3-1b-pt": ("google/gemma-3-1b-pt", "gemma3", "base", "bfloat16"),
        "gemma-3-1b-it": ("google/gemma-3-1b-it", "gemma3", "chat", "bfloat16"),
        "gemma-3-4b-it": ("google/gemma-3-4b-it", "gemma3", "chat", "bfloat16"),
    }
    assert tuple(models.CHECKPOINTS) == tuple(expected)
    for key, entry in models.CHECKPOINTS.items():
        assert key == entry.key
        assert re.fullmatch(r"[a-f0-9]{40}", entry.revision)
        assert (entry.repo_id, entry.family, entry.kind, entry.dtype) == (
            expected[key]
        )
