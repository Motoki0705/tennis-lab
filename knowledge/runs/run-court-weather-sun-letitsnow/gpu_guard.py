"""Measure exclusive queue GPU jobs and interrupt on the WSL VRAM/RAM boundary."""

from __future__ import annotations

import argparse
import contextlib
import ctypes as ct
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import psutil

GIB = 2**30
VRAM_CEILING = 13 * GIB
WSL_GPU_BIN = Path("/usr/lib/wsl/lib")


class NVML:
    class Memory(ct.Structure):
        _fields_ = [(key, ct.c_ulonglong) for key in ("total", "free", "used")]

    def __init__(self) -> None:
        try:
            lib = ct.CDLL("libnvidia-ml.so.1")
        except OSError:
            lib = ct.CDLL("/usr/lib/wsl/lib/libnvidia-ml.so.1")
        self.lib = lib
        self.handle = ct.c_void_p()
        self.check(lib.nvmlInit_v2())
        self.check(
            lib.nvmlDeviceGetHandleByIndex_v2(ct.c_uint(0), ct.byref(self.handle))
        )

    @staticmethod
    def check(code: int) -> None:
        if code:
            raise RuntimeError(f"NVML call failed with status {code}")

    def memory(self) -> tuple[int, int]:
        info = self.Memory()
        self.check(self.lib.nvmlDeviceGetMemoryInfo(self.handle, ct.byref(info)))
        return info.used, info.total


def smi_memory() -> tuple[int, int]:
    search_path = os.pathsep.join(
        (os.environ.get("PATH", os.defpath), str(WSL_GPU_BIN))
    )
    executable = shutil.which("nvidia-smi", path=search_path)
    if executable is None:
        raise FileNotFoundError(
            "nvidia-smi was not found on PATH or in the WSL GPU directory"
        )
    query = subprocess.run(
        [
            executable,
            "-i",
            "0",
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        capture_output=True,
        timeout=5,
        check=True,
    )
    used, total = (int(value) << 20 for value in query.stdout.strip().split(","))
    return used, total


def stop_tree(process: subprocess.Popen) -> None:
    try:
        targets = psutil.Process(process.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        targets = []
    for child in reversed(targets):
        with contextlib.suppress(psutil.NoSuchProcess):
            child.kill()
    if process.poll() is None:
        process.kill()
        process.wait(timeout=5)


def bounded_cgroup(expected_memory_bytes: int) -> Path:
    membership = Path("/proc/self/cgroup").read_text().splitlines()
    (group,) = (
        line.removeprefix("0::") for line in membership if line.startswith("0::")
    )
    directory = Path("/sys/fs/cgroup") / Path(group).relative_to("/")
    if (directory / "memory.max").read_text().strip() != str(expected_memory_bytes) or (
        directory / "memory.swap.max"
    ).read_text().strip() != "0":
        raise RuntimeError("Expected the stage's bounded cgroup with swap disabled")
    return directory


def monitor(
    command: list[str], report: Path, seconds: int, rss_limit: int, memory_limit: int
) -> int:
    run = os.environ.get("TENNIS_RUN_ID")
    if not run:
        raise RuntimeError("Launch GPU workloads through the shared training queue")
    cgroup = bounded_cgroup(memory_limit)
    nvml = NVML()
    used, total = nvml.memory()
    smi_baseline, _ = smi_memory()
    used = max(used, smi_baseline)
    cap = min(VRAM_CEILING, total - GIB)
    # Leave one GiB for non-Torch allocations while the sampler checks total use.
    torch_limit = cap - used - GIB
    if torch_limit < 2 * GIB:
        raise RuntimeError("Insufficient free VRAM for the bounded smoke")
    env = dict(
        os.environ,
        W2_TORCH_LIMIT_BYTES=str(torch_limit),
        HF_HUB_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    max_used, max_rss, max_swap = used, 0, 0
    min_host = psutil.virtual_memory().available
    reason = None
    try:
        with report.open("x") as log, subprocess.Popen(command, env=env) as proc:
            root = psutil.Process(proc.pid)
            log.write(
                json.dumps(
                    {
                        "event": "gpu_begin",
                        "id": run,
                        "baseline_bytes": used,
                        "total_bytes": total,
                        "torch_limit_bytes": torch_limit,
                        "host_rss_limit_bytes": rss_limit,
                        "cgroup_memory_max_bytes": memory_limit,
                        "cgroup_swap_max_bytes": 0,
                    }
                )
                + "\n"
            )
            log.flush()
            try:
                while proc.poll() is None:
                    used, _ = nvml.memory()
                    info = psutil.virtual_memory()
                    swap = psutil.swap_memory().used
                    rss = 0
                    family = [root]
                    with contextlib.suppress(psutil.NoSuchProcess):
                        family.extend(root.children(recursive=True))
                    for process in family:
                        with contextlib.suppress(psutil.NoSuchProcess):
                            rss += process.memory_info().rss
                    max_used, max_rss = max(max_used, used), max(max_rss, rss)
                    max_swap, min_host = (
                        max(max_swap, swap),
                        min(min_host, info.available),
                    )
                    elapsed = time.monotonic() - started
                    log.write(
                        json.dumps(
                            {
                                "event": "sample",
                                "elapsed_seconds": elapsed,
                                "gpu_used_bytes": used,
                                "rss_bytes": rss,
                                "host_available_bytes": info.available,
                                "system_swap_used_bytes": swap,
                            }
                        )
                        + "\n"
                    )
                    log.flush()
                    if (
                        used >= cap
                        or rss >= rss_limit
                        or info.available < 2 * GIB
                        or elapsed >= seconds
                    ):
                        if used >= cap:
                            reason = "gpu_memory_ceiling"
                        elif rss >= rss_limit:
                            reason = "host_process_rss_ceiling"
                        elif info.available < 2 * GIB:
                            reason = "host_memory_headroom"
                        else:
                            reason = "job_deadline"
                        stop_tree(proc)
                        break
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=2.0)
            finally:
                stop_tree(proc)
                log.write(
                    json.dumps(
                        {
                            "event": "gpu_end",
                            "exit_code": proc.returncode,
                            "stop_reason": reason,
                            "seconds": time.monotonic() - started,
                            "peak_gpu_used_bytes": max_used,
                            "peak_rss_bytes": max_rss,
                            "peak_system_swap_bytes": max_swap,
                            "min_host_available_bytes": min_host,
                            "cgroup_memory_peak_bytes": int(
                                (cgroup / "memory.peak").read_text()
                            ),
                            "cgroup_memory_events": dict(
                                (key, int(value))
                                for key, value in (
                                    line.split()
                                    for line in (cgroup / "memory.events")
                                    .read_text()
                                    .splitlines()
                                )
                            ),
                            "nvidia_smi_end_bytes": smi_memory()[0],
                        }
                    )
                    + "\n"
                )
        return (
            1
            if reason
            else (proc.returncode if proc.returncode >= 0 else 128 - proc.returncode)
        )
    finally:
        nvml.lib.nvmlShutdown()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--seconds", type=int, default=840)
    p.add_argument("--rss-limit-gib", type=int, choices=(8, 18), default=8)
    p.add_argument("--memory-max-gib", type=int, choices=(10, 18), default=10)
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if not a.command or a.command[0] != "--" or not 0 < a.seconds <= 3500:
        p.error("Use a bounded deadline and -- followed by the command")
    raise SystemExit(
        monitor(
            a.command[1:],
            a.report,
            a.seconds,
            a.rss_limit_gib * GIB,
            a.memory_max_gib * GIB,
        )
    )


if __name__ == "__main__":
    main()
