"""Collect low-overhead one-second NVML and process samples for the M4 profile."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from threading import Event

import psutil


def gpu_handle(nvml):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible and visible.isdecimal():
        return nvml.nvmlDeviceGetHandleByIndex(int(visible))
    if visible and visible.startswith("GPU-"):
        return nvml.nvmlDeviceGetHandleByUUID(visible)
    if nvml.nvmlDeviceGetCount() == 1:
        return nvml.nvmlDeviceGetHandleByIndex(0)
    raise ValueError("Cannot identify the single LSF GPU")


def gpu_samples(emit, owner: psutil.Process) -> None:
    import pynvml as nvml

    try:
        nvml.nvmlInit()
        handle = gpu_handle(nvml)
    except (nvml.NVMLError, ValueError) as error:
        emit(error=f"NVML initialization: {error}")
        return
    try:
        try:
            supported = bool(nvml.nvmlGpmQueryDeviceSupport(handle).isSupportedDevice)
        except (nvml.NVMLError, AttributeError):
            supported = None
        emit(gpm_supported=supported, fields="NVML device busy and memory read/write time")
        while owner.is_running():
            try:
                util = nvml.nvmlDeviceGetUtilizationRates(handle)
                sample = {
                    "gpu_busy_pct": util.gpu,
                    "memory_access_active_pct": util.memory,
                    "vram_mib": nvml.nvmlDeviceGetMemoryInfo(handle).used // (1024**2),
                }
                try:
                    sample["power_w"] = nvml.nvmlDeviceGetPowerUsage(handle) / 1000
                except nvml.NVMLError as error:
                    sample["power_error"] = str(error)
                emit(**sample)
            except nvml.NVMLError as error:
                emit(error=f"NVML sample: {error}")
            Event().wait(1)
    finally:
        nvml.nvmlShutdown()


def cpu_samples(emit, owner: psutil.Process) -> None:
    previous = {}
    previous_at = time.monotonic()
    while owner.is_running():
        now = time.monotonic()
        current = {}
        for process in [owner, *owner.children(recursive=True)]:
            try:
                names = process.name()
                usage = process.cpu_times()
                threads = {thread.id: thread.user_time + thread.system_time for thread in process.threads()}
                current[(process.pid, names)] = (usage.user + usage.system, threads)
            except (psutil.NoSuchProcess, psutil.AccessDenied) as error:
                if isinstance(error, psutil.AccessDenied):
                    emit(error=f"CPU sample: {error}")
        interval = now - previous_at
        rows = []
        for (pid, name), (seconds, threads) in current.items():
            prior = previous.get((pid, name))
            if prior is None:
                continue
            previous_seconds, previous_threads = prior
            rows.append(
                {
                    "pid": pid,
                    "name": name,
                    "cpu_cores": max(0.0, (seconds - previous_seconds) / interval),
                    "peak_thread_cores": max(
                        (max(0.0, (seconds - previous_threads[tid]) / interval)
                         for tid, seconds in threads.items() if tid in previous_threads),
                        default=0.0,
                    ),
                }
            )
        emit(processes=rows)
        previous, previous_at = current, now
        Event().wait(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("gpu", "cpu"))
    parser.add_argument("pid", type=int)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    owner = psutil.Process(args.pid)
    with args.path.open("a", encoding="utf-8", buffering=1) as output:
        def emit(**values):
            output.write(json.dumps({"monotonic": time.monotonic(), **values}) + "\n")

        {"gpu": gpu_samples, "cpu": cpu_samples}[args.kind](emit, owner)


if __name__ == "__main__":
    main()
