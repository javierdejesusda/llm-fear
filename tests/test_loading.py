"""Tests for shared checkpoint loading and device helpers."""

import types
from typing import Any

import pytest
import torch
import transformers


@pytest.mark.parametrize("allow_download", (False, True))
def test_load_checkpoint_default_dtype_and_download_policy(
    allow_download: bool,
    tiny_gpt2: transformers.GPT2LMHeadModel,
    tiny_tokenizer: transformers.PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import loading, models

    spec = models.CHECKPOINTS["qwen3-8b"]
    max_memory: dict[int | str, str] = {0: "21GiB", "cpu": "40GiB"}
    expected_common = {
        "revision": spec.revision,
        "local_files_only": not allow_download,
    }

    def fake_tokenizer(
        repo: str, **kwargs: Any
    ) -> transformers.PreTrainedTokenizerFast:
        assert repo == spec.repo_id
        assert {k: kwargs[k] for k in expected_common} == expected_common
        return tiny_tokenizer

    def fake_model(repo: str, **kwargs: Any) -> transformers.PreTrainedModel:
        assert repo == spec.repo_id
        assert {k: kwargs[k] for k in expected_common} == expected_common
        assert kwargs["dtype"] == torch.bfloat16
        assert kwargs["device_map"] == "auto"
        assert kwargs["max_memory"] == max_memory
        assert kwargs["max_memory"] is not max_memory
        # Simulate accelerate mutating max_memory in place.
        kwargs["max_memory"][0] = 0
        return tiny_gpt2.train()

    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", fake_tokenizer
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", fake_model
    )
    model, tokenizer = loading.load_checkpoint(spec, allow_download, max_memory)
    assert not model.training
    assert tokenizer is tiny_tokenizer
    assert max_memory == {0: "21GiB", "cpu": "40GiB"}


@pytest.mark.parametrize(
    ("checkpoint_key", "dtype_arg", "expected_dtype"),
    (
        ("gpt2", None, torch.float32),
        ("qwen3-8b", None, torch.bfloat16),
        ("qwen3-8b", "float32", torch.float32),
        ("qwen3-8b", torch.float32, torch.float32),
        ("gpt2", "bfloat16", torch.bfloat16),
        ("gpt2", torch.bfloat16, torch.bfloat16),
    ),
)
def test_load_checkpoint_dtype_override(
    checkpoint_key: str,
    dtype_arg: torch.dtype | str | None,
    expected_dtype: torch.dtype,
    tiny_gpt2: transformers.GPT2LMHeadModel,
    tiny_tokenizer: transformers.PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import loading, models

    spec = models.CHECKPOINTS[checkpoint_key]
    seen: list[torch.dtype] = []

    def fake_model(_repo: str, **kwargs: Any) -> transformers.PreTrainedModel:
        seen.append(kwargs["dtype"])
        return tiny_gpt2

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *_args, **_kwargs: tiny_tokenizer,
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", fake_model
    )
    loading.load_checkpoint(
        spec, False, {0: "7GiB", "cpu": "12GiB"}, dtype=dtype_arg
    )
    assert seen == [expected_dtype]


@pytest.mark.parametrize("bad_dtype", ("not_a_dtype", "tensor", 123))
def test_load_checkpoint_rejects_invalid_dtype_before_loading(
    bad_dtype: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llm_fear import loading, models

    def unexpected_call(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("Called from_pretrained despite an invalid dtype")

    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", unexpected_call
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", unexpected_call
    )
    with pytest.raises((ValueError, TypeError)):
        loading.load_checkpoint(
            models.CHECKPOINTS["gpt2"],
            False,
            {0: "7GiB", "cpu": "12GiB"},
            dtype=bad_dtype,
        )


def test_cuda_and_input_device_helpers(
    tiny_gpt2: transformers.GPT2LMHeadModel,
) -> None:
    from llm_fear import loading

    assert loading.cuda_device(tiny_gpt2) is None
    assert loading.input_device(tiny_gpt2) == torch.device("cpu")
    assert loading.device_map_counts(tiny_gpt2) == {"cpu": 1}

    offloaded = types.SimpleNamespace(
        device=torch.device("cpu"),
        hf_device_map={"model.embed_tokens": "cpu", "model.layers.0": 0},
        get_input_embeddings=lambda: types.SimpleNamespace(
            weight=types.SimpleNamespace(device=torch.device("meta"))
        ),
    )
    assert loading.cuda_device(offloaded) == torch.device("cuda", 0)
    assert loading.input_device(offloaded) == torch.device("cuda", 0)
    assert loading.device_map_counts(offloaded) == {"cpu": 1, "0": 1}


def test_loaded_dtype_name_resolution_order() -> None:
    from llm_fear import loading, models

    spec = models.CHECKPOINTS["qwen3-1.7b"]
    bf16_model = types.SimpleNamespace(dtype=torch.bfloat16)
    f32_model = types.SimpleNamespace(dtype=torch.float32)
    no_dtype_model = types.SimpleNamespace()

    assert loading.loaded_dtype_name(bf16_model, spec, "float32") == "bfloat16"
    assert loading.loaded_dtype_name(f32_model, spec, None) == "float32"
    assert (
        loading.loaded_dtype_name(no_dtype_model, spec, "float32") == "float32"
    )
    assert loading.loaded_dtype_name(no_dtype_model, spec, None) == spec.dtype
    assert loading.loaded_dtype_name(no_dtype_model, spec) == spec.dtype


def test_peak_gpu_memory_gib_handles_cpu_and_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import loading

    assert loading.peak_gpu_memory_gib(None) is None

    seen: list[torch.device] = []

    def fake_max_mem(device: torch.device) -> int:
        seen.append(device)
        return int(2.5 * 2**30)

    monkeypatch.setattr(torch.cuda, "max_memory_allocated", fake_max_mem)
    gpu = torch.device("cuda", 0)
    assert loading.peak_gpu_memory_gib(gpu) == 2.5
    assert seen == [gpu]
