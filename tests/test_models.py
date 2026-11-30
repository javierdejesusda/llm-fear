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


def test_existing_checkpoints_unchanged() -> None:
    """Proves none of the 15 original study-panel checkpoints were altered."""
    from llm_fear import models

    original = {
        "gpt2": (
            "openai-community/gpt2",
            "607a30d783dfa663caf39e06633721c8d4cfcd7e",
            "gpt2",
            "base",
            "<|endoftext|>",
            "float32",
        ),
        "gpt2-medium": (
            "openai-community/gpt2-medium",
            "6dcaa7a952f72f9298047fd5137cd6e4f05f41da",
            "gpt2",
            "base",
            "<|endoftext|>",
            "float32",
        ),
        "gpt2-large": (
            "openai-community/gpt2-large",
            "32b71b12589c2f8d625668d2335a01cac3249519",
            "gpt2",
            "base",
            "<|endoftext|>",
            "float32",
        ),
        "gpt2-xl": (
            "openai-community/gpt2-xl",
            "15ea56dee5df4983c59b2538573817e1667135e2",
            "gpt2",
            "base",
            "<|endoftext|>",
            "float32",
        ),
        "qwen3-0.6b": (
            "Qwen/Qwen3-0.6B",
            "c1899de289a04d12100db370d81485cdf75e47ca",
            "qwen3",
            "chat",
            None,
            "bfloat16",
        ),
        "qwen3-0.6b-base": (
            "Qwen/Qwen3-0.6B-Base",
            "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
            "qwen3",
            "base",
            "<|endoftext|>",
            "bfloat16",
        ),
        "qwen3-1.7b": (
            "Qwen/Qwen3-1.7B",
            "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
            "qwen3",
            "chat",
            None,
            "bfloat16",
        ),
        "qwen3-1.7b-base": (
            "Qwen/Qwen3-1.7B-Base",
            "ea980cb0a6c2ae4b936e82123acc929f1cec04c1",
            "qwen3",
            "base",
            "<|endoftext|>",
            "bfloat16",
        ),
        "qwen3-4b": (
            "Qwen/Qwen3-4B",
            "1cfa9a7208912126459214e8b04321603b3df60c",
            "qwen3",
            "chat",
            None,
            "bfloat16",
        ),
        "qwen3-4b-base": (
            "Qwen/Qwen3-4B-Base",
            "906bfd4b4dc7f14ee4320094d8b41684abff8539",
            "qwen3",
            "base",
            "<|endoftext|>",
            "bfloat16",
        ),
        "qwen3-8b": (
            "Qwen/Qwen3-8B",
            "b968826d9c46dd6066d109eabc6255188de91218",
            "qwen3",
            "chat",
            None,
            "bfloat16",
        ),
        "qwen3-8b-base": (
            "Qwen/Qwen3-8B-Base",
            "49e3418fbbbca6ecbdf9608b4d22e5a407081db4",
            "qwen3",
            "base",
            "<|endoftext|>",
            "bfloat16",
        ),
        "gemma-3-1b-pt": (
            "google/gemma-3-1b-pt",
            "fcf18a2a879aab110ca39f8bffbccd5d49d8eb29",
            "gemma3",
            "base",
            "<bos>",
            "bfloat16",
        ),
        "gemma-3-1b-it": (
            "google/gemma-3-1b-it",
            "dcc83ea841ab6100d6b47a070329e1ba4cf78752",
            "gemma3",
            "chat",
            "<bos>",
            "bfloat16",
        ),
        "gemma-3-4b-it": (
            "google/gemma-3-4b-it",
            "093f9f388b31de276ce2de164bdc2081324b9767",
            "gemma3",
            "chat",
            "<bos>",
            "bfloat16",
        ),
    }
    for key, spec in original.items():
        entry = models.CHECKPOINTS[key]
        assert (
            entry.repo_id,
            entry.revision,
            entry.family,
            entry.kind,
            entry.leading_token,
            entry.dtype,
        ) == spec


def test_study_panel_excludes_the_judge() -> None:
    """Keeps judge checkpoints out of the study CLIs' ``--model`` choices."""
    from llm_fear import models

    assert "mistral-7b-instruct-v0.3" not in models.CHECKPOINTS
    assert all(cp.family != "mistral" for cp in models.CHECKPOINTS.values())
    assert not set(models.JUDGE_CHECKPOINTS) & set(models.CHECKPOINTS)


def test_mistral_judge_checkpoint_pinned() -> None:
    """Checks the pinned Mistral judge checkpoint metadata."""
    from llm_fear import models

    assert tuple(models.JUDGE_CHECKPOINTS) == ("mistral-7b-instruct-v0.3",)
    judge = models.JUDGE_CHECKPOINTS["mistral-7b-instruct-v0.3"]
    assert judge.key == "mistral-7b-instruct-v0.3"
    assert judge.repo_id == "mistralai/Mistral-7B-Instruct-v0.3"
    assert judge.revision == "c170c708c41dac9275d15a8fff4eca08d52bab71"
    assert judge.family == "mistral"
    assert judge.kind == "chat"
    assert judge.leading_token == "<s>"
    assert judge.dtype == "bfloat16"
