"""One unnamed allocation in RAM. Spawn passes file descriptors, never tensor data."""

from __future__ import annotations

import ctypes
import mmap
import os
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

GB = 10**9
JOB_BYTES = 256 * GB  # at most the --mem of submit_fm.sh for this placement
MFD_CLOEXEC = 1  # linux/memfd.h


def mapped_bytes(elements: int) -> int:
    size = elements * int(torch.bfloat16.itemsize)
    return (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE


def check_capacity(size: int, workers: int, available: int) -> dict[str, int]:
    """Charge shared pages once, plus private process budgets and CUDA bookkeeping."""
    private = (4 + 8 * workers) * GB
    required = size + private
    if required > min(JOB_BYTES, available):
        raise MemoryError(
            f"pinned needs {required} bytes of RAM: {size} shared and {private} "
            f"private ({JOB_BYTES} job limit, {available} available)"
        )
    return dict(
        shared_bytes=size,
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
    return check_capacity(sum(mapped_bytes(size) for size in sizes), workers, available)


def anonymous_file() -> BinaryIO:
    """RAM behind a descriptor, with no name anywhere.

    The pages are those of /dev/shm, without the size limit of that mount.
    Python was built without os.memfd_create, so this calls the C library.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    fd = int(libc.memfd_create(b"mono-fm", MFD_CLOEXEC))
    if fd < 0:
        raise OSError(ctypes.get_errno(), "memfd_create failed")
    return os.fdopen(fd, "r+b")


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
    # The kernel frees the pages with the last user, even after SIGKILL.
    with anonymous_file() as file:
        try:
            os.posix_fallocate(file.fileno(), 0, size)
        except OSError as exc:
            raise MemoryError(f"Cannot reserve {size} bytes of RAM: {exc}") from exc
        region = SharedRegion(file, sum(sizes))
        storage = region.tensor()
        grids = [example.files[0] for example in data.train]
        for view, source in zip(storage.split(sizes), grids, strict=True):
            view.view(source.shape).copy_(source.open())
        with register(storage, device) as elapsed:
            yield region, elapsed
