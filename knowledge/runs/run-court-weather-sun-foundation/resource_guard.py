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
PRODUCTION_HOST_LIMIT = 8 * GIB
CONTROL_PROBE_HOST_LIMIT = 10 * GIB
GPU_LIMIT = 13 * GIB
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
    return str(Path(executable).resolve(strict=True))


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


def host_snapshot(scope: Path) -> dict:
    # Cgroup charges shared pages once. Individual RSS can include shared pages.
    counts = {
        name: int(value)
        for name, value in (
            row.split() for row in (scope / "memory.stat").read_text().splitlines()
        )
    }
    processes = []
    for pid in (scope / "cgroup.procs").read_text().split():
        try:
            status = Path("/proc") / pid / "status"
            fields = dict(row.split(":", 1) for row in status.read_text().splitlines())
        except (ProcessLookupError, FileNotFoundError):
            continue
        processes.append(
            {
                "pid": int(pid),
                "parent_pid": int(fields["PPid"]),
                "name": fields["Name"].strip(),
                "rss_bytes": int(fields.get("VmRSS", "0 kB").split()[0]) * 1024,
                "peak_rss_bytes": int(fields.get("VmHWM", "0 kB").split()[0]) * 1024,
            }
        )
    return {
        "anon_bytes": counts["anon"],
        "file_mapped_bytes": counts["file_mapped"],
        "processes": processes,
    }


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


def run(
    report: Path, command: list[str], *, four_worker_validation_probe: bool = False
) -> int:
    host_limit = PRODUCTION_HOST_LIMIT
    if four_worker_validation_probe:
        if (
            command[1:3] != ["-B", "-u"]
            or command[4:5] != ["control"]
            or Path(command[3]).resolve()
            != Path(__file__).resolve().with_name("val_memory_probe.py")
        ):
            raise ValueError(
                "The larger host limit is only for the 4-worker validation probe."
            )
        host_limit = CONTROL_PROBE_HOST_LIMIT
    name = os.environ["TENNIS_RUN_ID"].removesuffix(".job")
    scope = scope_path()
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("x") as stream:
        start = perf_counter()
        child = None
        error = None
        samples = 0
        gpu_peak = anon_mapped_peak = process_rss_peak = anon_peak = mapped_peak = 0
        scope_at_peak = None
        gpu_uuid = None
        gpu_start = None
        sampler = None
        try:
            gpu_uuid, gpu_start = first_gpu_sample()
            gpu_peak = gpu_start
            if gpu_start <= GPU_LIMIT:
                # Avoid launching GPU management subprocesses during training.
                sampler = GpuMemory({"gpu": gpu_uuid})
            while True:
                usage = host_snapshot(scope)
                anon, mapped = usage["anon_bytes"], usage["file_mapped_bytes"]
                process_rss = max(
                    (p["peak_rss_bytes"] for p in usage["processes"]), default=0
                )
                anon_peak = max(anon_peak, anon)
                mapped_peak = max(mapped_peak, mapped)
                samples += 1
                if sampler is not None:
                    gpu_peak = max(gpu_peak, sampler.used_bytes())
                if anon + mapped > anon_mapped_peak:
                    anon_mapped_peak = anon + mapped
                    scope_at_peak = usage
                process_rss_peak = max(process_rss_peak, process_rss)
                if (
                    gpu_peak > GPU_LIMIT
                    or max(anon_mapped_peak, process_rss_peak) > host_limit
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
                    "host_limit_bytes": host_limit,
                    "gpu_limit_bytes": GPU_LIMIT,
                    "peak_sampled_gpu_used_bytes": gpu_peak,
                    "peak_sampled_scope_anon_plus_mapped_bytes": anon_mapped_peak,
                    "peak_sampled_scope_anon_bytes": anon_peak,
                    "peak_sampled_scope_file_mapped_bytes": mapped_peak,
                    "scope_at_anon_plus_mapped_peak": scope_at_peak,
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
    parser.add_argument("--four-worker-validation-probe", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command[:1] != ["--"] or len(args.command) < 2:
        parser.error("Provide the guarded command after --.")
    raise SystemExit(
        run(
            args.report,
            args.command[1:],
            four_worker_validation_probe=args.four_worker_validation_probe,
        )
    )


if __name__ == "__main__":
    main()
