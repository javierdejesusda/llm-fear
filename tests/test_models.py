"""Tests for the frozen checkpoint panel."""

import re


def test_frozen_checkpoint_panel() -> None:
    from llm_fear import models

    expected = {
        "openai-community/gpt2": ("gpt2", "base"),
        "openai-community/gpt2-medium": ("gpt2", "base"),
        "openai-community/gpt2-large": ("gpt2", "base"),
        "openai-community/gpt2-xl": ("gpt2", "base"),
        "Qwen/Qwen3-0.6B": ("qwen3", "chat"),
        "Qwen/Qwen3-0.6B-Base": ("qwen3", "base"),
        "Qwen/Qwen3-1.7B": ("qwen3", "chat"),
        "Qwen/Qwen3-1.7B-Base": ("qwen3", "base"),
        "Qwen/Qwen3-4B": ("qwen3", "chat"),
        "Qwen/Qwen3-4B-Base": ("qwen3", "base"),
        "Qwen/Qwen3-8B": ("qwen3", "chat"),
        "Qwen/Qwen3-8B-Base": ("qwen3", "base"),
        "google/gemma-3-1b-pt": ("gemma3", "base"),
        "google/gemma-3-1b-it": ("gemma3", "chat"),
        "google/gemma-3-4b-it": ("gemma3", "chat"),
    }
    assert len(models.CHECKPOINTS) == 15
    assert {entry.repo_id for entry in models.CHECKPOINTS.values()} == set(
        expected
    )
    for key, entry in models.CHECKPOINTS.items():
        assert key == entry.key
        assert re.fullmatch(r"[a-z0-9.-]+", key)
        assert re.fullmatch(r"[a-f0-9]{40}", entry.revision)
        assert (entry.family, entry.kind) == expected[entry.repo_id]
        assert entry.dtype == (
            "float32" if entry.family == "gpt2" else "bfloat16"
        )
