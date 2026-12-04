"""Measure the admitted GPU job and enforce the campaign's shared host limits."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import os
import shutil
import subprocess
from pathlib import Path
from time import perf_counter

import psutil

from src.utils.inference_resources import NvmlSampler, _NvmlMemory

GIB = 1024**3
SAMPLE_SECONDS = 5
WSL_DRIVER_BIN = "/usr/lib/wsl/lib"


class GpuMemory(NvmlSampler):
    def used_bytes(self) -> int:
        memory = _NvmlMemory()
        self._call(
            "nvmlDeviceGetMemoryInfo", self._handles["gpu"], ctypes.byref(memory)
        )
        return int(memory.used)


def scope_path() -> Path:
    for row in Path("/proc/self/cgroup").read_text().splitlines():
        if row.startswith("0::/") and row.endswith(".scope"):
            scope = Path("/sys/fs/cgroup") / row.removeprefix("0::/")
            maximum = (scope / "memory.max").read_text().strip()
            if maximum.isdecimal() and int(maximum) <= 10 * GIB:
                return scope
    raise RuntimeError("Run the queue command within its capped systemd user scope.")


def nvidia_smi_binary() -> str:
    # The training-queue service PATH may omit the WSL driver directory.
    search_path = os.pathsep.join([*os.get_exec_path(), WSL_DRIVER_BIN])
    executable = shutil.which("nvidia-smi", path=search_path)
    if executable is None:
        raise FileNotFoundError(
            "nvidia-smi was not found in PATH or the WSL driver directory."
        )
    return executable


def first_gpu_sample() -> tuple[str, int]:
    value = subprocess.check_output(
        [
            nvidia_smi_binary(),
            "--query-gpu=uuid,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=8,
    )
    uuid, used_mib = value.strip().split(",")
    return uuid.strip(), int(used_mib) * 1024**2


def memory_usage(scope: Path) -> tuple[int, int]:
    # Cgroup charges shared pages once. Also check individual process high-water RSS.
    counts = {
        name: int(value)
        for name, value in (
            row.split() for row in (scope / "memory.stat").read_text().splitlines()
        )
    }
    highest_rss = 0
    for pid in (scope / "cgroup.procs").read_text().split():
        try:
            status = Path("/proc") / pid / "status"
            for row in status.read_text().splitlines():
                if row.startswith("VmHWM:"):
                    highest_rss = max(highest_rss, int(row.split()[1]) * 1024)
                    break
        except (ProcessLookupError, FileNotFoundError):
            continue
    return counts["anon"] + counts["file_mapped"], highest_rss


def stop_child(child: subprocess.Popen) -> None:
    if child.poll() is not None:
        return
    try:
        children = psutil.Process(child.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        children = []
    for process in children:
        with contextlib.suppress(psutil.NoSuchProcess):
            process.terminate()
    with contextlib.suppress(ProcessLookupError):
        child.terminate()
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def run(report: Path, command: list[str]) -> int:
    name = os.environ["TENNIS_RUN_ID"].removesuffix(".job")
    scope = scope_path()
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("x") as stream:
        start = perf_counter()
        child = None
        error = None
        samples = 0
        gpu_peak = anon_mapped_peak = process_rss_peak = 0
        gpu_uuid = None
        gpu_start = None
        sampler = None
        try:
            gpu_uuid, gpu_start = first_gpu_sample()
            gpu_peak = gpu_start
            if gpu_start <= 13 * GIB:
                # Avoid launching GPU management subprocesses during training.
                sampler = GpuMemory({"gpu": gpu_uuid})
            while True:
                anon_mapped, process_rss = memory_usage(scope)
                samples += 1
                if sampler is not None:
                    gpu_peak = max(gpu_peak, sampler.used_bytes())
                anon_mapped_peak = max(anon_mapped_peak, anon_mapped)
                process_rss_peak = max(process_rss_peak, process_rss)
                if (
                    gpu_peak > 13 * GIB
                    or max(anon_mapped_peak, process_rss_peak) > 8 * GIB
                ):
                    raise RuntimeError(
                        f"Shared resource limit exceeded: GPU {gpu_peak}, "
                        f"scope anon+mapped {anon_mapped_peak}, process RSS {process_rss_peak}"
                    )
                if child is None:
                    child = subprocess.Popen(command)
                try:
                    return child.wait(timeout=SAMPLE_SECONDS)
                except subprocess.TimeoutExpired:
                    continue
        except BaseException as exc:
            error = str(exc)
            if child is not None:
                stop_child(child)
            raise
        finally:
            json.dump(
                {
                    "job": name + ".job",
                    "exit_code": child.returncode if child is not None else None,
                    "error": error,
                    "seconds": perf_counter() - start,
                    "gpu_uuid": gpu_uuid,
                    "nvidia_smi_start_used_bytes": gpu_start,
                    "gpu_memory_sampler": "nvmlDeviceGetMemoryInfo",
                    "sample_period_seconds": SAMPLE_SECONDS,
                    "samples": samples,
                    "peak_sampled_gpu_used_bytes": gpu_peak,
                    "peak_sampled_scope_anon_plus_mapped_bytes": anon_mapped_peak,
                    "peak_sampled_process_high_water_rss_bytes": process_rss_peak,
                    "scope_peak_bytes_including_cache": int(
                        (scope / "memory.peak").read_text()
                    ),
                },
                stream,
                indent=2,
            )
            stream.write("\n")
            if sampler is not None:
                sampler.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command[:1] != ["--"] or len(args.command) < 2:
        parser.error("Provide the guarded command after --.")
    raise SystemExit(run(args.report, args.command[1:]))


if __name__ == "__main__":
    main()
