"""One unnamed tmpfs allocation. Spawn passes file descriptors, never tensor data."""

from __future__ import annotations

import mmap
import os
import shutil
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing.reduction import DupFd
from pathlib import Path
from typing import Any, BinaryIO

import torch
from torch import Tensor

from ..web.data import VerifiedWeb
from .data import VerifiedDataset

SHM = Path("/dev/shm")
GB = 10**9
JOB_BYTES = 192 * GB


def mapped_bytes(elements: int) -> int:
    size = elements * int(torch.bfloat16.itemsize)
    return (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE


def check_capacity(
    size: int, workers: int, shm_free: int, available: int
) -> dict[str, int]:
    """Charge shared pages once, plus private process budgets and CUDA bookkeeping."""
    private = (4 + 8 * workers) * GB
    required = size + private
    if required > min(JOB_BYTES, available) or size > shm_free:
        raise MemoryError(
            f"pinned needs {size} bytes on /dev/shm ({shm_free} free) and "
            f"{required} bytes of RAM including {private} private bytes "
            f"({JOB_BYTES} job limit, {available} available)"
        )
    return dict(
        shm_required_bytes=size,
        shm_free_bytes=shm_free,
        ram_required_bytes=required,
        job_limit_bytes=JOB_BYTES,
        ram_available_bytes=available,
    )


def budget(sizes: list[int], workers: int) -> dict[str, int]:
    available = next(
        int(line.split()[1]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    return check_capacity(
        sum(mapped_bytes(size) for size in sizes),
        workers,
        shutil.disk_usage(SHM).free,
        available,
    )


@dataclass(frozen=True)
class SharedRegion:
    file: BinaryIO
    elements: int

    def __reduce__(self) -> tuple[Any, tuple[Any, int]]:
        # The spawn pickler gives each consumer its own fd to the same deleted inode.
        return _reopen, (DupFd(self.file.fileno()), self.elements)

    def tensor(self) -> Tensor:
        mapping = mmap.mmap(
            self.file.fileno(), mapped_bytes(self.elements), flags=mmap.MAP_SHARED
        )
        # frombuffer keeps the mapping alive until the last tensor view is gone.
        return torch.frombuffer(mapping, dtype=torch.bfloat16, count=self.elements)


def _reopen(handle: Any, elements: int) -> SharedRegion:
    return SharedRegion(os.fdopen(handle.detach(), "r+b"), elements)


@contextmanager
def register(storage: Tensor, device: torch.device) -> Iterator[float]:
    """CUDA registration is local to the mapping in each process."""
    runtime = torch.cuda.cudart()
    address = storage.data_ptr()
    size = mapped_bytes(storage.numel())
    start = time.monotonic()
    code = int(runtime.cudaHostRegister(address, size, 1))  # cudaHostRegisterPortable
    seconds = time.monotonic() - start
    if code:
        raise MemoryError(
            f"cudaHostRegister({size} bytes) failed with CUDA error {code} after {seconds:.3f}s"
        )
    try:
        yield seconds
    finally:
        try:
            torch.cuda.synchronize(device)
        finally:
            code = int(runtime.cudaHostUnregister(address))
            if code:
                raise RuntimeError(f"cudaHostUnregister failed with CUDA error {code}")


@contextmanager
def share_train(
    data: VerifiedDataset | VerifiedWeb, device: torch.device
) -> Iterator[tuple[SharedRegion, float]]:
    sizes = data.train_sizes()
    size = mapped_bytes(sum(sizes))
    # No directory entry while in use, even if parent and workers receive SIGKILL.
    with tempfile.TemporaryFile(dir=SHM, prefix="mono-fm-") as file:
        try:
            os.posix_fallocate(file.fileno(), 0, size)
        except OSError as exc:
            raise MemoryError(f"Cannot reserve {size} bytes on {SHM}: {exc}") from exc
        region = SharedRegion(file, sum(sizes))
        storage = region.tensor()
        grids = [example.files[0] for example in data.train]
        for view, source in zip(storage.split(sizes), grids, strict=True):
            view.view(source.shape).copy_(source.open())
        with register(storage, device) as elapsed:
            yield region, elapsed
