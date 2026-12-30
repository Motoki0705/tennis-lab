"""One unnamed allocation in RAM. Spawn passes file descriptors, never tensor data."""

from __future__ import annotations

import ctypes
import mmap
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing.reduction import DupFd
from typing import Any, BinaryIO

import torch
from torch import Tensor

from ..web.data import VerifiedWeb
from .data import VerifiedDataset
from .usage import ram_available

GB = 10**9
JOB_BYTES = 256 * GB  # at most the --mem of submit_fm.sh for this placement
MFD_CLOEXEC = 1  # linux/memfd.h


def mapped_bytes(elements: int) -> int:
    size = elements * int(torch.bfloat16.itemsize)
    return (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE


def private_bytes(workers: int, staging: int = 0) -> int:
    """Process budgets and CUDA bookkeeping, and ``staging`` bytes for every worker."""
    return (4 + 8 * workers) * GB + staging * workers


def check_capacity(
    size: int,
    workers: int,
    available: int,
    staging: int = 0,
    job: int = JOB_BYTES,
    beside: int = 0,
) -> dict[str, int]:
    """Charge shared pages once, plus what every process holds for itself.

    ``job`` is what the job has reserved, and ``beside`` what this kind of run holds
    in addition to the budget of every process.
    """
    private = private_bytes(workers, staging) + beside
    required = size + private
    if required > min(job, available):
        raise MemoryError(
            f"pinned needs {required} bytes of RAM: {size} shared and {private} "
            f"private ({job} job limit, {available} available)"
        )
    return dict(
        shared_bytes=size,
        ram_required_bytes=required,
        job_limit_bytes=job,
        ram_available_bytes=available,
        **({"staging_bytes": staging * workers} if staging else {}),
        **({"beside_bytes": beside} if beside else {}),
    )


def budget(
    sizes: list[int],
    workers: int,
    staging: int = 0,
    job: int = JOB_BYTES,
    beside: int = 0,
) -> dict[str, int]:
    shared = sum(mapped_bytes(size) for size in sizes)
    return check_capacity(shared, workers, ram_available(), staging, job, beside)


def require_left(spare: int) -> None:
    """While the shared pages are filled: ``spare`` bytes for what comes after them."""
    if (free := ram_available()) < spare:
        raise MemoryError(
            f"{free} bytes of RAM are left beside the grids, and this job needs "
            f"{spare} more: others took what was free before"
        )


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
def share(
    sizes: list[int], fill: Callable[[list[Tensor]], None], device: torch.device
) -> Iterator[tuple[SharedRegion, float]]:
    """``fill`` gets one flat BF16 view per size, one after the other in memory."""
    size = mapped_bytes(sum(sizes))
    # The kernel frees the pages with the last user, even after SIGKILL.
    with anonymous_file() as file:
        try:
            os.posix_fallocate(file.fileno(), 0, size)
        except OSError as exc:
            raise MemoryError(f"Cannot reserve {size} bytes of RAM: {exc}") from exc
        region = SharedRegion(file, sum(sizes))
        storage = region.tensor()
        fill(list(storage.split(sizes)))
        with register(storage, device) as elapsed:
            yield region, elapsed


@contextmanager
def share_train(
    data: VerifiedDataset | VerifiedWeb, device: torch.device
) -> Iterator[tuple[SharedRegion, float]]:
    def fill(views: list[Tensor]) -> None:
        for view, example in zip(views, data.train, strict=True):
            source = example.files[0]
            view.view(source.shape).copy_(source.open())

    with share(data.train_sizes(), fill, device) as shared:
        yield shared
