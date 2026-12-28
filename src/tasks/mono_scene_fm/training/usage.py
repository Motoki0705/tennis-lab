"""Memory of the GPU, the host and one process, for deciding how many runs fit."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import torch

SECONDS = 0.5


def _kib(path: Path) -> dict[str, int]:
    """The rows of a /proc file that carry a size."""
    rows = (line.split() for line in path.read_text().splitlines())
    return {row[0][:-1]: int(row[1]) for row in rows if row[-1] == "kB"}


def ram_available() -> int:
    return _kib(Path("/proc/meminfo"))["MemAvailable"] * 1024


def process_memory() -> dict[str, int]:
    """Peak resident memory of this process.

    Every process that maps the shared features counts all of their pages, so the
    sum over parent and workers is not the memory of the job.
    """
    status = _kib(Path("/proc/self/status"))
    return dict(
        peak_rss_bytes=status["VmHWM"] * 1024,
        shared_rss_bytes=status["RssShmem"] * 1024,
        peak_private_bytes=(status["VmHWM"] - status["RssShmem"]) * 1024,
    )


@contextmanager
def watch(device: torch.device, seconds: float = SECONDS) -> Iterator[dict[str, int]]:
    """Lowest free memory of the whole GPU and of the host, over all processes."""
    free, total = torch.cuda.mem_get_info(device)
    usage = dict(
        gpu_total_bytes=total,
        gpu_min_free_bytes=free,
        ram_min_available_bytes=ram_available(),
        samples=1,
    )
    done = threading.Event()

    def sample() -> None:
        while not done.wait(seconds):
            free, _ = torch.cuda.mem_get_info(device)
            usage["gpu_min_free_bytes"] = min(usage["gpu_min_free_bytes"], free)
            usage["ram_min_available_bytes"] = min(
                usage["ram_min_available_bytes"], ram_available()
            )
            usage["samples"] += 1

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="fm-memory") as pool:
        job = pool.submit(sample)
        try:
            yield usage
        finally:
            done.set()
            # A failed measurement must not pass for a low one.
            job.result()
