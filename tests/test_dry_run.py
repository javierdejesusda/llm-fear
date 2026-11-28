"""Tests for guard boundaries and the dry-run timing path."""

import json
import os
import pathlib
import sys
import types
from typing import Any

import psutil
import pytest
import torch
import transformers

_ONE_BATCH = {
    "bs8": {"seconds": 1.0, "peak_vram_gib": 0.0, "capture_shape": [64, 3, 32]}
}


def _run_cli(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, *flags: str
) -> dict[str, Any]:
    """Runs the gpt2 dry run past a passing guard and returns its report."""
    from llm_fear import dry_run, resources

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(resources, "probe_resources", lambda: (14.0, ()))
    assert dry_run.main(["--model", "gpt2", *flags]) == 0
    report = tmp_path / "results" / "dry_run" / "gpt2.json"
    return json.loads(report.read_text(encoding="utf-8"))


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
    from llm_fear import dry_run, loading, resources

    def unexpected_load(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Attempted to load a model after the resource guard failed")

    monkeypatch.setattr(loading, "load_checkpoint", unexpected_load)
    monkeypatch.setattr(resources, "probe_resources", lambda: (13.0, ()))
    status = dry_run.main(["--model", "qwen3-8b"])
    assert status != 0
    assert "Available RAM is 13.000 GB" in capsys.readouterr().err


@pytest.mark.parametrize("unknown_gpu_usage", (False, True))
def test_resource_probe_excludes_own_pid_and_fails_closed(
    unknown_gpu_usage: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llm_fear import resources

    usage = "N/A" if unknown_gpu_usage else "501 MiB"

    def query(command: list[str]) -> str:
        if command[0] == "nvidia-smi":
            return _nvidia_processes(usage)
        pytest.fail(f"Unexpected resource probe: {command[0]}")

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: types.SimpleNamespace(available=14_000_000_000),
    )
    monkeypatch.setattr(resources, "_query", query)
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

    def query(command: list[str]) -> str:
        if command[0] == "nvidia-smi":
            return _nvidia_processes("N/A")
        if command[0] == "powershell.exe":
            return json.dumps(
                [
                    {
                        "Name": f"pid_{os.getpid()}_luid_x",
                        "DedicatedUsage": 900 * 2**20,
                    },
                    {
                        "Name": f"pid_{os.getpid() + 1}_luid_x",
                        "DedicatedUsage": 500 * 2**20 + 1,
                    },
                ]
            )
        pytest.fail(f"Unexpected resource probe: {command[0]}")

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: types.SimpleNamespace(available=14_000_000_000),
    )
    monkeypatch.setattr(resources, "_query", query)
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
    from llm_fear import loading, models

    spec = models.CHECKPOINTS["qwen3-8b"]
    max_memory = {0: "21GiB", "cpu": "40GiB"}
    common = {
        "revision": spec.revision,
        "local_files_only": not allow_download,
    }

    def fake_tokenizer(
        _repo: str, **kwargs: Any
    ) -> transformers.PreTrainedTokenizerFast:
        assert {name: kwargs[name] for name in common} == common
        return tiny_tokenizer

    def fake_model(_repo: str, **kwargs: Any) -> transformers.PreTrainedModel:
        assert {name: kwargs[name] for name in common} == common
        assert kwargs["dtype"] == torch.bfloat16
        assert kwargs["device_map"] == "auto"
        assert kwargs["max_memory"] == max_memory
        return tiny_gpt2.train()

    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", fake_tokenizer
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", fake_model
    )
    loading.load_checkpoint(spec, allow_download, max_memory)


def test_cli_writes_timing_report_for_default_batch_sizes(
    tmp_path: pathlib.Path,
    tiny_gpt2: transformers.GPT2LMHeadModel,
    tiny_tokenizer: transformers.PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import dry_run, loading, resources

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        loading, "load_checkpoint", lambda *args: (tiny_gpt2, tiny_tokenizer)
    )
    monkeypatch.setattr(resources, "probe_resources", lambda: (14.0, (500,)))
    status = dry_run.main(["--model", "gpt2"])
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
    assert result["stack"] == {
        "gpu": None,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
    }


@pytest.mark.parametrize(
    ("sizes", "prompts"),
    ((("8",), 64), (("40",), 128), (("8", "32", "64", "128"), 256)),
)
def test_cli_times_each_batch_size_over_at_least_two_full_batches(
    sizes: tuple[str, ...],
    prompts: int,
    tmp_path: pathlib.Path,
    tiny_gpt2: transformers.GPT2LMHeadModel,
    tiny_tokenizer: transformers.PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import loading

    monkeypatch.setattr(
        loading, "load_checkpoint", lambda *_args: (tiny_gpt2, tiny_tokenizer)
    )
    result = _run_cli(tmp_path, monkeypatch, "--batch-sizes", *sizes)
    assert result["batches"].keys() == {f"bs{size}" for size in sizes}
    for batch in result["batches"].values():
        assert batch["capture_shape"] == [prompts, 3, 32]


@pytest.mark.parametrize("size", ("0", "-8", "eight"))
def test_cli_rejects_a_non_positive_batch_size_before_loading(
    size: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llm_fear import dry_run, loading, resources

    def unexpected_load(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Loaded a model despite an invalid batch size")

    monkeypatch.setattr(loading, "load_checkpoint", unexpected_load)
    monkeypatch.setattr(resources, "probe_resources", lambda: (14.0, ()))
    with pytest.raises(SystemExit) as raised:
        dry_run.main(["--model", "gpt2", "--batch-sizes", "8", size])
    assert raised.value.code == 2


@pytest.mark.parametrize(
    ("flags", "expected"),
    (
        ((), {0: "7GiB", "cpu": "12GiB"}),
        (
            ("--gpu-memory", "21GiB", "--cpu-memory", "40GiB"),
            {0: "21GiB", "cpu": "40GiB"},
        ),
    ),
)
def test_cli_passes_offload_caps_to_loader_and_report(
    flags: tuple[str, ...],
    expected: dict[int | str, str],
    tmp_path: pathlib.Path,
    tiny_gpt2: transformers.GPT2LMHeadModel,
    tiny_tokenizer: transformers.PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from accelerate import utils as accelerate_utils

    from llm_fear import dry_run

    received: list[dict[int | str, str]] = []

    def fake_model(_repo: str, **kwargs: Any) -> transformers.PreTrainedModel:
        caps = kwargs["max_memory"]
        received.append(dict(caps))
        # Accelerate converts the caps to bytes in place while dispatching.
        for key in caps:
            caps[key] = accelerate_utils.convert_file_size_to_int(caps[key])
        return tiny_gpt2

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *_args, **_kwargs: tiny_tokenizer,
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", fake_model
    )
    monkeypatch.setattr(
        dry_run, "time_batches", lambda *_args, **_kwargs: _ONE_BATCH
    )
    result = _run_cli(tmp_path, monkeypatch, *flags)
    assert received == [expected]
    assert result["max_memory"] == {
        str(key): cap for key, cap in expected.items()
    }


def test_cli_reports_the_cuda_device_that_runs_the_forwards(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llm_fear import dry_run, loading

    model = types.SimpleNamespace(
        device=torch.device("cpu"),
        hf_device_map={"model.embed_tokens": "cpu", "model.layers.0": 0},
    )

    def device_name(device: torch.device) -> str:
        assert device == torch.device("cuda", 0)
        return "NVIDIA L4"

    monkeypatch.setattr(
        loading, "load_checkpoint", lambda *_args: (model, None)
    )
    monkeypatch.setattr(
        dry_run, "time_batches", lambda *_args, **_kwargs: _ONE_BATCH
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", device_name)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _device: 0)
    result = _run_cli(tmp_path, monkeypatch)
    assert result["stack"]["gpu"] == "NVIDIA L4"
    assert result["device_map_counts"] == {"cpu": 1, "0": 1}


@pytest.mark.parametrize(
    ("platform", "reported_peak"),
    (("win32", 256_000_000), ("linux", 250_000), ("darwin", 256_000_000)),
)
def test_cli_reads_os_peak_rss_once_after_timing(
    platform: str,
    reported_peak: int,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import dry_run, loading

    events: list[str] = []

    def read_peak() -> int:
        events.append("read RSS")
        return reported_peak

    def getrusage(who: int) -> types.SimpleNamespace:
        assert who == 0
        return types.SimpleNamespace(ru_maxrss=read_peak())

    def time_batches(
        *_args: object, **_kwargs: object
    ) -> dict[str, dry_run.BatchTiming]:
        events.append("timed")
        return _ONE_BATCH

    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(
        psutil,
        "Process",
        lambda: types.SimpleNamespace(
            memory_info=lambda: types.SimpleNamespace(peak_wset=read_peak())
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "resource",
        types.SimpleNamespace(RUSAGE_SELF=0, getrusage=getrusage),
    )
    monkeypatch.setattr(
        loading,
        "load_checkpoint",
        lambda *_args: (
            types.SimpleNamespace(device=torch.device("cpu")),
            None,
        ),
    )
    monkeypatch.setattr(dry_run, "time_batches", time_batches)
    result = _run_cli(tmp_path, monkeypatch)
    assert result["peak_rss_gb"] == 0.256
    assert events == ["timed", "read RSS"]
