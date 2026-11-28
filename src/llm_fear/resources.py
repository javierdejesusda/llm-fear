"""Resource inspection and the fail-closed admission check for timing."""

import collections
import json
import os
import re
import subprocess
import sys
from collections import abc
from xml.etree import ElementTree

import psutil

_MIN_FREE_RAM_GB = 14.0
_MAX_OTHER_GPU_MB = 500
_MIB_BYTES = 2**20


class ResourceProbeError(RuntimeError):
    """Available RAM or GPU memory use cannot be determined."""


class _UnmeasuredGpuMemoryError(ValueError):
    """nvidia-smi explicitly reports that memory use is unavailable."""


def guard_failure(
    free_ram_gb: float, other_gpu_mb: abc.Sequence[int]
) -> str | None:
    """Evaluates whether the required resources are available.

    Args:
        free_ram_gb: Available system RAM in decimal GB.
        other_gpu_mb: GPU usage per other compute process, in nvidia-smi units.

    Returns:
        The refusal reason, or None if both thresholds pass.
    """
    if free_ram_gb < _MIN_FREE_RAM_GB:
        return (
            f"Available RAM is {free_ram_gb:.3f} GB; "
            f"at least {_MIN_FREE_RAM_GB:.1f} GB is required."
        )
    largest = max(other_gpu_mb, default=0)
    if largest > _MAX_OTHER_GPU_MB:
        return (
            f"Another GPU process uses {largest} MiB; "
            f"the limit is {_MAX_OTHER_GPU_MB} MiB."
        )
    return None


def _query(command: list[str]) -> str:
    return subprocess.run(
        command, capture_output=True, text=True, check=True, timeout=5
    ).stdout


def _windows_gpu_usage_mib(current_pid: int) -> tuple[int, ...]:
    """Reads per-process dedicated GPU memory from Windows counters.

    WDDM can report N/A for every process in nvidia-smi, so this is the
    fallback. Usage is summed per process over adapters and rounded up.

    Args:
        current_pid: Process to leave out of the result.

    Returns:
        MiB of dedicated GPU memory held by each other process.

    Raises:
        ValueError: If the counters are empty or a row cannot be parsed.
    """
    counter_class = (
        "Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory"
    )
    command = (
        f"$rows = Get-CimInstance -ClassName {counter_class} "
        "-ErrorAction Stop | Select-Object Name,DedicatedUsage; "
        "ConvertTo-Json -InputObject @($rows) -Compress"
    )
    rows = json.loads(
        _query(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                command,
            ]
        )
    )
    if not isinstance(rows, list) or not rows:
        raise ValueError(
            "Windows GPU memory counters returned no process data."
        )
    usage = collections.Counter[int]()
    for row in rows:
        process = re.fullmatch(r"pid_(\d+)_luid_.+", row["Name"])
        used_bytes = int(row["DedicatedUsage"])
        if process is None or used_bytes < 0:
            raise ValueError("Invalid Windows GPU memory counter.")
        pid = int(process[1])
        if pid != current_pid:
            usage[pid] += used_bytes
    return tuple(
        (total + _MIB_BYTES - 1) // _MIB_BYTES for total in usage.values()
    )


def _gpu_usage_mib(current_pid: int) -> tuple[int, ...]:
    """Reads GPU memory held by every other process.

    The nvidia-smi XML query includes graphics processes, unlike
    --query-compute-apps.

    Args:
        current_pid: Process to leave out of the result.

    Returns:
        MiB of GPU memory held by each other process.

    Raises:
        ValueError: If no GPU or process data can be read reliably.
        _UnmeasuredGpuMemoryError: If a process reports N/A for memory use.
    """
    gpus = ElementTree.fromstring(_query(["nvidia-smi", "-q", "-x"])).findall(
        "gpu"
    )
    if not gpus:
        raise ValueError("nvidia-smi returned no GPU information.")
    usage = collections.Counter[int]()
    for gpu in gpus:
        processes = gpu.find("processes")
        if processes is None or (processes.text or "").strip():
            raise ValueError("nvidia-smi returned no GPU process information.")
        for process in processes.findall("process_info"):
            pid = int(process.findtext("pid", ""))
            if pid == current_pid:
                continue
            memory = process.findtext("used_memory", "").strip()
            amount = re.fullmatch(r"(\d+) MiB", memory)
            if amount is None:
                if memory in ("N/A", "[N/A]"):
                    raise _UnmeasuredGpuMemoryError(
                        f"Unavailable GPU memory measurement: {memory!r}"
                    )
                raise ValueError(
                    f"Unavailable GPU memory measurement: {memory!r}"
                )
            usage[pid] += int(amount[1])
    return tuple(usage.values())


def probe_resources() -> tuple[float, tuple[int, ...]]:
    """Reads available RAM and other processes' GPU allocations.

    Returns:
        Available RAM in GB and GPU memory per other process in MiB.

    Raises:
        ResourceProbeError: If reliable RAM or GPU usage is unavailable.
    """
    try:
        free_ram_gb = psutil.virtual_memory().available / 1e9
    except (OSError, psutil.Error) as error:
        raise ResourceProbeError(
            f"Cannot determine free RAM: {error}"
        ) from error
    try:
        current_pid = os.getpid()
        try:
            gpu_usage = _gpu_usage_mib(current_pid)
        except _UnmeasuredGpuMemoryError:
            if sys.platform != "win32":
                raise
            gpu_usage = _windows_gpu_usage_mib(current_pid)
    except (
        OSError,
        subprocess.SubprocessError,
        ElementTree.ParseError,
        KeyError,
        TypeError,
        ValueError,
    ) as error:
        raise ResourceProbeError(
            f"Cannot determine other processes' GPU memory use: {error}"
        ) from error
    return free_ram_gb, gpu_usage
