"""Tests for batched E1 activation capture and its CLI."""

import hashlib
import json
import pathlib
import types
import zipfile
from typing import Any

import numpy as np
import pytest
import torch
import transformers


def _write_input_json(
    path: pathlib.Path, examples: list[dict[str, Any]]
) -> tuple[pathlib.Path, str]:
    raw = (json.dumps({"examples": examples}) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest()


def test_capture_texts_non_multiple_batch_matches_single_batch(
    tiny_gpt2: transformers.GPT2LMHeadModel,
    tiny_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    from llm_fear import e1_capture, models

    spec = models.CHECKPOINTS["gpt2"]
    texts = (
        "short",
        "long long",
        "short long",
        "long",
        "short short long",
    )
    batched = e1_capture.capture_texts(
        tiny_gpt2, tiny_tokenizer, spec, texts, batch_size=2
    )
    single = e1_capture.capture_texts(
        tiny_gpt2, tiny_tokenizer, spec, texts, batch_size=len(texts)
    )
    assert isinstance(batched, np.ndarray)
    assert batched.dtype == np.float32
    assert batched.shape == (5, 3, 32)
    np.testing.assert_allclose(batched, single, atol=2e-6, rtol=1e-5)

    for index, text in enumerate(texts):
        alone = e1_capture.capture_texts(
            tiny_gpt2, tiny_tokenizer, spec, (text,), batch_size=1
        )
        np.testing.assert_allclose(
            batched[index : index + 1], alone, atol=2e-6, rtol=1e-5
        )


@pytest.mark.parametrize(
    ("texts", "batch_size"),
    (((), 2), (("short",), 0), (("short",), -3)),
)
def test_capture_texts_rejects_empty_texts_or_bad_batch_size(
    texts: tuple[str, ...],
    batch_size: int,
    tiny_gpt2: transformers.GPT2LMHeadModel,
    tiny_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    from llm_fear import e1_capture, models

    with pytest.raises(ValueError):
        e1_capture.capture_texts(
            tiny_gpt2,
            tiny_tokenizer,
            models.CHECKPOINTS["gpt2"],
            texts,
            batch_size=batch_size,
        )


def test_capture_texts_uses_meta_embedding_fallback_device(
    tiny_gpt2: transformers.GPT2LMHeadModel,
    tiny_tokenizer: transformers.PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import capture, e1_capture, models

    seen_devices: list[torch.device | str | None] = []
    real_capture = capture.capture_last_token

    def recording_capture(
        model: transformers.PreTrainedModel,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        seen_devices.append(device)
        return real_capture(model, input_ids, attention_mask, device="cpu")

    fake_embedding = types.SimpleNamespace(
        weight=types.SimpleNamespace(device=torch.device("meta"))
    )
    monkeypatch.setattr(
        tiny_gpt2, "get_input_embeddings", lambda: fake_embedding
    )
    monkeypatch.setattr(
        tiny_gpt2, "hf_device_map", {"transformer.h.0": 0}, raising=False
    )
    monkeypatch.setattr(capture, "capture_last_token", recording_capture)

    acts = e1_capture.capture_texts(
        tiny_gpt2,
        tiny_tokenizer,
        models.CHECKPOINTS["gpt2"],
        ("short", "long long"),
        batch_size=2,
    )
    assert acts.shape == (2, 3, 32)
    assert seen_devices == [torch.device("cuda", 0)]


def test_cli_captures_inputs_writes_compressed_npz_and_sidecar(
    tmp_path: pathlib.Path,
    tiny_gpt2: transformers.GPT2LMHeadModel,
    tiny_tokenizer: transformers.PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import e1_capture, loading, models, resources

    alpha_path, alpha_sha = _write_input_json(
        tmp_path / "alpha.json",
        [
            {"uid": "a1", "text": "short", "label": "ignored"},
            {"uid": "a2", "text": "long long", "extra": 42},
            {"uid": "a3", "text": "short long"},
        ],
    )
    beta_path, beta_sha = _write_input_json(
        tmp_path / "beta.json",
        [
            {"uid": "b1", "text": "long", "group": "g1"},
            {"uid": "b2", "text": "short short", "group": "g2"},
        ],
    )
    out_path = tmp_path / "captures" / "gpt2.npz"

    monkeypatch.setattr(resources, "probe_resources", lambda: (14.0, (500,)))
    monkeypatch.setattr(
        loading,
        "load_checkpoint",
        lambda *_args, **_kwargs: (tiny_gpt2, tiny_tokenizer),
    )

    status = e1_capture.main(
        [
            "--model",
            "gpt2",
            "--inputs",
            f"alpha={alpha_path}",
            f"beta={beta_path}",
            "--out",
            str(out_path),
            "--batch-size",
            "2",
        ]
    )
    assert status == 0
    assert out_path.is_file()
    with zipfile.ZipFile(out_path) as archive:
        assert all(
            info.compress_type == zipfile.ZIP_DEFLATED
            for info in archive.infolist()
        )

    spec = models.CHECKPOINTS["gpt2"]
    expected_alpha = e1_capture.capture_texts(
        tiny_gpt2,
        tiny_tokenizer,
        spec,
        ("short", "long long", "short long"),
        batch_size=2,
    )
    expected_beta = e1_capture.capture_texts(
        tiny_gpt2,
        tiny_tokenizer,
        spec,
        ("long", "short short"),
        batch_size=2,
    )

    with np.load(out_path, allow_pickle=False) as loaded:
        assert set(loaded.files) == {
            "alpha_acts",
            "alpha_uids",
            "beta_acts",
            "beta_uids",
        }
        assert loaded["alpha_acts"].shape == (3, 3, 32)
        assert loaded["alpha_acts"].dtype == np.float32
        assert loaded["beta_acts"].shape == (2, 3, 32)
        assert loaded["beta_acts"].dtype == np.float32
        assert loaded["alpha_uids"].tolist() == ["a1", "a2", "a3"]
        assert loaded["beta_uids"].tolist() == ["b1", "b2"]
        np.testing.assert_allclose(loaded["alpha_acts"], expected_alpha)
        np.testing.assert_allclose(loaded["beta_acts"], expected_beta)

    sidecar_path = tmp_path / "captures" / "gpt2.npz.json"
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert sidecar["checkpoint"] == spec.repo_id
    assert sidecar["revision"] == spec.revision
    assert sidecar["dtype"] == "float32"
    assert sidecar["max_memory"] == {"0": "7GiB", "cpu": "12GiB"}
    assert sidecar["stack"] == {
        "gpu": None,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
    }
    assert sidecar["device_map_counts"] == {"cpu": 1}
    assert sidecar["num_layers"] == 3
    assert sidecar["hidden_size"] == 32
    assert sidecar["inputs"]["alpha"]["count"] == 3
    assert sidecar["inputs"]["alpha"]["sha256"] == alpha_sha
    assert sidecar["inputs"]["alpha"]["seconds"] >= 0
    assert sidecar["inputs"]["beta"]["count"] == 2
    assert sidecar["inputs"]["beta"]["sha256"] == beta_sha
    assert sidecar["inputs"]["beta"]["seconds"] >= 0


@pytest.mark.parametrize(
    ("dtype_flags", "expected_torch_dtype", "expected_name"),
    (
        ((), torch.bfloat16, "bfloat16"),
        (("--dtype", "default"), torch.bfloat16, "bfloat16"),
        (("--dtype", "float32"), torch.float32, "float32"),
        (("--dtype", "bfloat16"), torch.bfloat16, "bfloat16"),
    ),
)
def test_cli_dtype_override_reaches_from_pretrained_and_sidecar(
    dtype_flags: tuple[str, ...],
    expected_torch_dtype: torch.dtype,
    expected_name: str,
    tmp_path: pathlib.Path,
    tiny_gpt2: transformers.GPT2LMHeadModel,
    tiny_tokenizer: transformers.PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from accelerate import utils as accelerate_utils

    from llm_fear import e1_capture, resources

    in_path, _ = _write_input_json(
        tmp_path / "items.json",
        [{"uid": "u1", "text": "short"}, {"uid": "u2", "text": "long long"}],
    )
    out_path = tmp_path / "out.npz"
    seen_kwargs: list[dict[str, Any]] = []

    def fake_model(_repo: str, **kwargs: Any) -> transformers.PreTrainedModel:
        seen_kwargs.append(
            {
                "dtype": kwargs["dtype"],
                "local_files_only": kwargs["local_files_only"],
                "max_memory": dict(kwargs["max_memory"]),
            }
        )
        for key in kwargs["max_memory"]:
            kwargs["max_memory"][key] = (
                accelerate_utils.convert_file_size_to_int(
                    kwargs["max_memory"][key]
                )
            )
        return tiny_gpt2.to(kwargs["dtype"])

    monkeypatch.setattr(resources, "probe_resources", lambda: (14.0, ()))
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *_args, **_kwargs: tiny_tokenizer,
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", fake_model
    )

    status = e1_capture.main(
        [
            "--model",
            "qwen3-8b",
            "--inputs",
            f"items={in_path}",
            "--out",
            str(out_path),
            "--allow-download",
            "--gpu-memory",
            "21GiB",
            "--cpu-memory",
            "40GiB",
            *dtype_flags,
        ]
    )
    assert status == 0
    assert seen_kwargs == [
        {
            "dtype": expected_torch_dtype,
            "local_files_only": False,
            "max_memory": {0: "21GiB", "cpu": "40GiB"},
        }
    ]
    sidecar = json.loads(
        (tmp_path / "out.npz.json").read_text(encoding="utf-8")
    )
    assert sidecar["dtype"] == expected_name
    assert sidecar["max_memory"] == {"0": "21GiB", "cpu": "40GiB"}
    with np.load(out_path, allow_pickle=False) as loaded:
        assert loaded["items_acts"].dtype == np.float32
        assert loaded["items_acts"].shape == (2, 3, 32)


@pytest.mark.parametrize("probe_error", (False, True))
def test_cli_guard_refusal_matches_dry_run_and_skips_loading(
    probe_error: bool,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import dry_run, e1_capture, loading, resources

    def unexpected_load(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("Attempted to load a model after the resource guard failed")

    def fake_probe() -> tuple[float, tuple[int, ...]]:
        if probe_error:
            raise resources.ResourceProbeError("GPU probe unavailable")
        return (13.0, ())

    monkeypatch.setattr(loading, "load_checkpoint", unexpected_load)
    monkeypatch.setattr(resources, "probe_resources", fake_probe)

    dry_status = dry_run.main(["--model", "qwen3-8b"])
    dry_err = capsys.readouterr().err

    in_path, _ = _write_input_json(
        tmp_path / "m.json", [{"uid": "1", "text": "short"}]
    )
    out_path = tmp_path / "out.npz"
    cap_status = e1_capture.main(
        [
            "--model",
            "qwen3-8b",
            "--inputs",
            f"m={in_path}",
            "--out",
            str(out_path),
        ]
    )
    cap_err = capsys.readouterr().err

    assert cap_status == dry_status == 1
    assert cap_err == dry_err
    assert not out_path.exists()
    assert not (tmp_path / "out.npz.json").exists()


@pytest.mark.parametrize(
    "bad_argv",
    (
        ["--model", "gpt2", "--inputs", "missing_equals.json", "--out", "o"],
        ["--model", "gpt2", "--inputs", "=path.json", "--out", "o"],
        ["--model", "gpt2", "--inputs", "name=", "--out", "o"],
        ["--model", "gpt2", "--inputs", "bad name=path.json", "--out", "o"],
        ["--model", "gpt2", "--inputs", "a=1.json", "a=2.json", "--out", "o"],
        [
            "--model",
            "gpt2",
            "--inputs",
            "a=1.json",
            "--out",
            "o",
            "--batch-size",
            "0",
        ],
        [
            "--model",
            "gpt2",
            "--inputs",
            "a=1.json",
            "--out",
            "o",
            "--batch-size",
            "-2",
        ],
        [
            "--model",
            "gpt2",
            "--inputs",
            "a=1.json",
            "--out",
            "o",
            "--dtype",
            "float16",
        ],
    ),
)
def test_cli_bad_arguments_exit_2_before_loading(
    bad_argv: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from llm_fear import e1_capture, loading, resources

    def unexpected(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("Should not probe resources or load on invalid CLI args")

    monkeypatch.setattr(resources, "probe_resources", unexpected)
    monkeypatch.setattr(loading, "load_checkpoint", unexpected)

    with pytest.raises(SystemExit) as raised:
        e1_capture.main(bad_argv)
    assert raised.value.code == 2


def test_cli_reports_cuda_device_in_sidecar(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llm_fear import e1_capture, loading, resources

    in_path, _ = _write_input_json(
        tmp_path / "m.json", [{"uid": "u1", "text": "short"}]
    )
    out_path = tmp_path / "out.npz"
    model = types.SimpleNamespace(
        device=torch.device("cpu"),
        dtype=torch.float32,
        hf_device_map={"model.embed_tokens": "cpu", "model.layers.0": 0},
    )

    monkeypatch.setattr(resources, "probe_resources", lambda: (14.0, ()))
    monkeypatch.setattr(
        loading, "load_checkpoint", lambda *_args, **_kwargs: (model, None)
    )
    monkeypatch.setattr(
        e1_capture,
        "capture_texts",
        lambda *_args, **_kwargs: np.zeros((1, 3, 32), dtype=np.float32),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda _device: "NVIDIA L4"
    )

    assert (
        e1_capture.main(
            [
                "--model",
                "gpt2",
                "--inputs",
                f"m={in_path}",
                "--out",
                str(out_path),
            ]
        )
        == 0
    )
    sidecar = json.loads(
        (tmp_path / "out.npz.json").read_text(encoding="utf-8")
    )
    assert sidecar["stack"]["gpu"] == "NVIDIA L4"
    assert sidecar["device_map_counts"] == {"cpu": 1, "0": 1}


@pytest.mark.parametrize(
    "payload",
    (
        {},
        {"examples": []},
        {"examples": [{"uid": "u1"}]},
        {"examples": [{"text": "short"}]},
        {"examples": [{"uid": 123, "text": "short"}]},
    ),
)
def test_cli_rejects_malformed_input_json_before_loading(
    payload: dict[str, Any],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import e1_capture, loading, resources

    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(payload), encoding="utf-8")

    def unexpected_load(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("Loaded a model despite malformed input JSON")

    monkeypatch.setattr(resources, "probe_resources", lambda: (14.0, ()))
    monkeypatch.setattr(loading, "load_checkpoint", unexpected_load)

    with pytest.raises(ValueError):
        e1_capture.main(
            [
                "--model",
                "gpt2",
                "--inputs",
                f"bad={bad_path}",
                "--out",
                str(tmp_path / "out.npz"),
            ]
        )
