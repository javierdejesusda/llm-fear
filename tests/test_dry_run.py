"""Tests for guard boundaries and the dry-run timing path."""

import json
import os
import pathlib
import subprocess
import sys
import types
from typing import Any

import psutil
import pytest
import torch
import transformers


@pytest.mark.parametrize(
    ("free_ram_gb", "other_gpu_mb", "expected"),
    (
        (13.999, (), "RAM"),
        (14.0, (), None),
        (14.0, (200, 500), None),
        (14.0, (200, 501), "GPU"),
    ),
)
def test_resource_guard_boundaries(
    free_ram_gb: float, other_gpu_mb: tuple[int, ...], expected: str | None
) -> None:
    from llm_fear import resources

    reason = resources.guard_failure(free_ram_gb, other_gpu_mb)
    if expected is None:
        assert reason is None
    else:
        assert reason is not None and expected in reason


def test_cli_exits_before_loading_on_guard_failure(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from llm_fear import dry_run

    def unexpected_load(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Attempted to load a model after the resource guard failed")

    monkeypatch.setattr(dry_run, "_load_checkpoint", unexpected_load)
    status = dry_run.main(["--model", "qwen3-8b"], probe=lambda: (13.0, ()))
    assert status != 0
    assert "RAM" in capsys.readouterr().err


@pytest.mark.parametrize("unknown_gpu_usage", (False, True))
def test_resource_probe_excludes_own_pid_and_fails_closed(
    unknown_gpu_usage: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llm_fear import resources

    usage = "N/A" if unknown_gpu_usage else "501 MiB"

    def query(
        command: list[str], **options: Any
    ) -> subprocess.CompletedProcess[str]:
        assert command == ["nvidia-smi", "-q", "-x"] and options["check"]
        return subprocess.CompletedProcess(command, 0, _nvidia_processes(usage))

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: types.SimpleNamespace(available=14_000_000_000),
    )
    monkeypatch.setattr(subprocess, "run", query)
    if unknown_gpu_usage:
        with pytest.raises(resources.ResourceProbeError, match="GPU"):
            resources.probe_resources()
    else:
        assert resources.probe_resources() == (14.0, (501,))


def _nvidia_processes(other_usage: str) -> str:
    return (
        "<nvidia_smi_log><gpu><processes>"
        f"<process_info><pid>{os.getpid()}</pid>"
        "<used_memory>900 MiB</used_memory></process_info>"
        f"<process_info><pid>{os.getpid() + 1}</pid>"
        f"<used_memory>{other_usage}</used_memory></process_info>"
        "</processes></gpu></nvidia_smi_log>"
    )


def test_resource_probe_uses_windows_counters_for_wddm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import resources

    def query(
        command: list[str], **options: Any
    ) -> subprocess.CompletedProcess[str]:
        assert options["check"]
        if command[0] == "nvidia-smi":
            return subprocess.CompletedProcess(
                command, 0, _nvidia_processes("N/A")
            )
        assert command[0] == "powershell.exe"
        assert "GPUProcessMemory" in command[-1]
        values = [
            {
                "Name": f"pid_{os.getpid()}_luid_x",
                "DedicatedUsage": 900 * 2**20,
            },
            {
                "Name": f"pid_{os.getpid() + 1}_luid_x",
                "DedicatedUsage": 500 * 2**20 + 1,
            },
        ]
        return subprocess.CompletedProcess(command, 0, json.dumps(values))

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: types.SimpleNamespace(available=14_000_000_000),
    )
    monkeypatch.setattr(subprocess, "run", query)
    assert resources.probe_resources() == (14.0, (501,))


def test_timing_loop_records_cpu_capture_shape(
    tiny_gpt2: transformers.GPT2LMHeadModel,
    tiny_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    from llm_fear import dry_run, models

    messages = ("short", "long long") * 3
    result = dry_run.time_batches(
        tiny_gpt2,
        tiny_tokenizer,
        models.CHECKPOINTS["gpt2"],
        messages,
        batch_sizes=(2, 4),
    )
    assert result.keys() == {"bs2", "bs4"}
    for batch in result.values():
        assert batch["capture_shape"] == [6, 3, 32]
        assert batch["seconds"] >= 0
        assert batch["peak_vram_gib"] == 0


def test_timing_loop_runs_one_untimed_warmup_forward_first(
    tiny_gpt2: transformers.GPT2LMHeadModel,
    tiny_tokenizer: transformers.PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import capture, dry_run, models

    events: list[str] = []
    real_capture = capture.capture_last_token
    real_clock = dry_run.time.perf_counter

    def recording_capture(*args: Any, **kwargs: Any) -> torch.Tensor:
        events.append("forward")
        return real_capture(*args, **kwargs)

    def recording_clock() -> float:
        events.append("clock")
        return real_clock()

    monkeypatch.setattr(capture, "capture_last_token", recording_capture)
    monkeypatch.setattr(dry_run.time, "perf_counter", recording_clock)
    dry_run.time_batches(
        tiny_gpt2,
        tiny_tokenizer,
        models.CHECKPOINTS["gpt2"],
        ("short", "long long") * 3,
        batch_sizes=(2, 4),
    )
    assert events[:2] == ["forward", "clock"]
    assert events.count("forward") == 1 + 3 + 2


@pytest.mark.parametrize("allow_download", (False, True))
def test_load_checkpoint_pins_revision_and_download_policy(
    allow_download: bool,
    tiny_gpt2: transformers.GPT2LMHeadModel,
    tiny_tokenizer: transformers.PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import dry_run, models

    spec = models.CHECKPOINTS["qwen3-8b"]
    common = {
        "revision": spec.revision,
        "local_files_only": not allow_download,
    }

    def fake_tokenizer(
        repo: str, **kwargs: Any
    ) -> transformers.PreTrainedTokenizerFast:
        assert repo == "Qwen/Qwen3-8B"
        assert kwargs == common
        return tiny_tokenizer

    def fake_model(repo: str, **kwargs: Any) -> transformers.PreTrainedModel:
        assert repo == "Qwen/Qwen3-8B"
        assert kwargs == {
            **common,
            "dtype": torch.bfloat16,
            "device_map": "auto",
            "max_memory": {0: "7GiB", "cpu": "12GiB"},
        }
        return tiny_gpt2.train()

    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", fake_tokenizer
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", fake_model
    )
    model, tokenizer = dry_run._load_checkpoint(spec, allow_download)
    assert model is tiny_gpt2 and not model.training
    assert tokenizer is tiny_tokenizer


def test_cli_writes_timing_report_for_default_batch_sizes(
    tmp_path: pathlib.Path,
    tiny_gpt2: transformers.GPT2LMHeadModel,
    tiny_tokenizer: transformers.PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import dry_run

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        dry_run, "_load_checkpoint", lambda *args: (tiny_gpt2, tiny_tokenizer)
    )
    status = dry_run.main(["--model", "gpt2"], probe=lambda: (14.0, (500,)))
    assert status == 0
    report_path = tmp_path / "results" / "dry_run" / "gpt2.json"
    result = json.loads(report_path.read_text(encoding="utf-8"))
    assert result["checkpoint"] == "openai-community/gpt2"
    assert result["load_seconds"] >= 0
    assert result["device_map_counts"] == {"cpu": 1}
    assert result["peak_rss_gb"] > 0
    assert result["peak_vram_gib"] == 0
    assert result["batches"].keys() == {"bs8", "bs32"}
    for batch in result["batches"].values():
        assert batch["capture_shape"] == [64, 3, 32]
