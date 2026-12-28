"""Train grids that do not fit into RAM: read from the local disk just before their update.

The order of the examples is known, so a few pinned buffers always hold the next grids.
Every byte is hashed again on its way to an update. There is no other copy to turn to:
a file that is missing, short, replaced or changed ends the run and is named.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from math import prod
from pathlib import Path

import torch
from torch import Tensor

from ..features.inputs import Row
from ..generate_dataset.dataset import publish
from .features import FeatureFile, GridFile, file_identity

CHUNK = 64 * 2**20
BUFFERS = 3  # of a training process, each as large as the largest grid on disk
READERS = 4  # threads of a training process
# What the meiji-ia skill leaves free on the system disk for its other users.
RESERVE = 50 * 10**9


@dataclass(frozen=True)
class DiskGrid:
    """A file that had the right SHA-256, with the digest of each chunk of its grid."""

    file: GridFile
    offset: int
    digests: tuple[bytes, ...]

    @property
    def elements(self) -> int:
        return prod(self.file.shape)


def _bytes(values: Tensor) -> memoryview:
    return memoryview(values.view(torch.uint8).numpy())


def _read(fd: int, view: memoryview, offset: int, path: Path) -> None:
    while len(view):
        count = os.preadv(fd, [view], offset)
        if count == 0:
            raise ValueError(f"{path}: the file ends early")
        view, offset = view[count:], offset + count


def _header(fd: int, file: FeatureFile) -> tuple[bytes, int]:
    """The bytes before the grid, which has to be the only tensor of the file."""
    size = prod(file.shape) * torch.bfloat16.itemsize
    start = bytearray(8)
    _read(fd, memoryview(start), 0, file.path)
    length = int.from_bytes(start, "little")
    if length > 2**20:
        raise ValueError(f"{file.path}: not a safetensors file")
    text = bytearray(length)
    _read(fd, memoryview(text), 8, file.path)
    header = json.loads(text)
    header.pop("__metadata__", None)
    layout = dict(dtype="BF16", shape=list(file.shape), data_offsets=[0, size])
    if header != {"features": layout} or os.fstat(fd).st_size != 8 + length + size:
        raise ValueError(f"{file.path}: expected one BF16 grid {list(file.shape)}")
    return bytes(start + text), 8 + length


def _chunks(file: FeatureFile, out: Tensor | None) -> Iterator[tuple[int, memoryview]]:
    """The header, then the grid. The end checks the SHA-256 of the whole file.

    The grid goes to ``out``, or through one buffer. The first item has offset 0.
    """
    size = prod(file.shape) * torch.bfloat16.itemsize
    room = memoryview(bytearray(min(CHUNK, size))) if out is None else _bytes(out)
    whole = sha256()
    with file.path.open("rb", buffering=0) as handle:
        head, offset = _header(handle.fileno(), file)
        whole.update(head)
        yield 0, memoryview(head)
        for start in range(0, size, CHUNK):
            stop = min(start + CHUNK, size)
            view = room[: stop - start] if out is None else room[start:stop]
            _read(handle.fileno(), view, offset + start, file.path)
            whole.update(view)
            yield offset + start, view
    if whole.hexdigest() != file.sha256:
        raise ValueError(f"{file.path}: SHA-256 mismatch")


def load(file: FeatureFile, out: Tensor) -> GridFile:
    """Read a grid once, into ``out``, and check all of its file on the way."""
    stamp = file_identity(file.path)
    for _ in _chunks(file, out.view(-1)):
        pass
    return GridFile(file.path, file.shape, stamp)


def survey(file: FeatureFile) -> DiskGrid:
    """Check a file that stays on disk, and note what later reads have to find."""
    stamp = file_identity(file.path)
    chunks = _chunks(file, None)
    offset = len(next(chunks)[1])
    digests = tuple(sha256(view).digest() for _, view in chunks)
    return DiskGrid(GridFile(file.path, file.shape, stamp), offset, digests)


def missing_bytes(copies: Iterable[tuple[FeatureFile, Path]]) -> int:
    return sum(
        file.path.stat().st_size for file, target in copies if not target.exists()
    )


def require_space(root: Path, needed: int) -> None:
    free = shutil.disk_usage(root).free
    if needed > free - RESERVE:
        raise MemoryError(
            f"The local disk needs {needed} bytes for copies of grids: {free} free at "
            f"{root}, {RESERVE} stay for its other users"
        )


def copy(file: FeatureFile, target: Path) -> DiskGrid:
    """A copy on the local disk, checked against the same SHA-256 as its source.

    An earlier copy is used only if it still has that SHA-256. It is never replaced.
    """
    if not target.exists():
        with publish(target, file=True) as pending, pending.open("wb") as handle:
            for _, view in _chunks(file, None):
                handle.write(view)
            handle.flush()
            os.fsync(handle.fileno())
            # The check below should see the disk, not the pages just written.
            os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return survey(FeatureFile(target, file.shape, file.sha256))


def forget(grids: Iterable[DiskGrid]) -> None:
    """Take the files out of the page cache, where their check has just put them."""
    for grid in grids:
        with grid.file.path.open("rb") as handle:
            os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


class Staging:
    """The buffers of one training process. All of its pipelines take turns in them."""

    def __init__(
        self,
        elements: int,
        *,
        pin: bool,
        buffers: int = BUFFERS,
        readers: int = READERS,
    ):
        if buffers < 2 or readers < 1:
            # One buffer stays in use until its grid is on the GPU.
            raise ValueError("Expected at least two buffers and one reader")
        self.readers = readers
        self.slots = [
            torch.empty(elements, dtype=torch.bfloat16, pin_memory=pin)
            for _ in range(buffers)
        ]


def _read_chunk(
    grid: DiskGrid, number: int, out: memoryview
) -> tuple[float, float, float]:
    """When the read began, when its bytes were there, and when they were checked."""
    begin = time.monotonic()
    path, stamp = grid.file.path, grid.file.stamp
    fd = os.open(path, os.O_RDONLY)
    try:
        stat = os.fstat(fd)
        if (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) != stamp:
            raise ValueError(f"{path}: replaced after its check")
        view = out[number * CHUNK : (number + 1) * CHUNK]
        _read(fd, view, grid.offset + number * CHUNK, path)
    except OSError as exc:
        exc.add_note(f"While reading {path}")
        raise
    finally:
        os.close(fd)
    arrived = time.monotonic()
    if sha256(view).digest() != grid.digests[number]:
        raise ValueError(f"{path}: SHA-256 of chunk {number} changed after its check")
    return begin, arrived, time.monotonic()


@dataclass(frozen=True)
class Read:
    """One grid on its way into a buffer."""

    slot: Tensor
    grid: DiskGrid
    parts: tuple[Future[tuple[float, float, float]], ...]

    def done(self) -> bool:
        return all(part.done() for part in self.parts)

    def tensor(self) -> tuple[Tensor, float, float, Row]:
        """Wait for the grid. Also the first start and the last end of its chunks.

        The readers work side by side, so their seconds are added up over the threads.
        """
        begin, arrived, end = zip(*(part.result() for part in self.parts), strict=True)
        view = self.slot[: self.grid.elements].view(self.grid.file.shape)
        threads = dict(
            disk_read_thread_seconds=sum(arrived) - sum(begin),
            disk_hash_thread_seconds=sum(end) - sum(arrived),
        )
        return view, min(begin), max(end), threads


class ReadAhead:
    """Hands out the order, and starts each read as soon as a buffer is free."""

    def __init__(
        self,
        staging: Staging,
        grids: Sequence[DiskGrid | None],
        order: Iterable[int],
    ):
        self.grids = grids
        self.order = iter(order)
        self.free = deque(staging.slots)
        self.queue: deque[tuple[int, Read | None]] = deque()
        self.held: int | None = None  # drawn, but there is no buffer for it yet
        self.busy_until = 0.0
        self.pool = ThreadPoolExecutor(staging.readers, thread_name_prefix="fm-disk")

    def __enter__(self) -> ReadAhead:
        return self

    def __exit__(self, *_: object) -> None:
        self.pool.shutdown(cancel_futures=True)

    def _start(self, grid: DiskGrid) -> Read:
        slot = self.free.popleft()
        out = _bytes(slot[: grid.elements])
        parts = tuple(
            self.pool.submit(_read_chunk, grid, number, out)
            for number in range(len(grid.digests))
        )
        return Read(slot, grid, parts)

    def _fill(self) -> None:
        while True:
            if self.held is None:
                self.held = next(self.order, None)
            if self.held is None:
                return
            grid = self.grids[self.held]
            if grid is not None and not self.free:
                return
            self.queue.append((self.held, None if grid is None else self._start(grid)))
            self.held = None

    def take(self) -> tuple[int, Read | None] | None:
        self._fill()
        if self.queue:
            return self.queue.popleft()
        if self.held is not None:
            raise RuntimeError("Every buffer is in use. Release a read first")
        return None

    def ready(self) -> int:
        """Later grids that are already in their buffers."""
        return sum(read is not None and read.done() for _, read in self.queue)

    def receive(self, read: Read) -> tuple[Tensor, Row]:
        """Wait for ``read``. Its seconds leave out the reads that came before it."""
        start, ready = time.monotonic(), self.ready()
        view, begin, end, threads = read.tensor()
        seconds = max(0.0, end - max(begin, self.busy_until))
        self.busy_until = max(end, self.busy_until)
        return view, dict(
            disk_bytes=view.nbytes,
            disk_seconds=seconds,
            disk_wait_seconds=time.monotonic() - start,
            disk_reads_ahead=ready,
            **threads,
        )

    def release(self, read: Read) -> None:
        self.free.append(read.slot)
        self._fill()


def reading(rows: Iterable[Row]) -> Row:
    """How the disk kept up, over some updates."""
    found = [row for row in rows if "disk_bytes" in row]
    size = sum(row["disk_bytes"] for row in found)
    seconds = sum(row["disk_seconds"] for row in found)
    return dict(
        updates=len(found),
        waited_updates=sum(row["disk_wait_seconds"] > 0.001 for row in found),
        bytes=size,
        seconds=seconds,
        wait_seconds=sum(row["disk_wait_seconds"] for row in found),
        read_thread_seconds=sum(row["disk_read_thread_seconds"] for row in found),
        hash_thread_seconds=sum(row["disk_hash_thread_seconds"] for row in found),
        gb_per_s=size / (1e9 * seconds) if seconds > 0 else None,
        mean_reads_ahead=sum(row["disk_reads_ahead"] for row in found) / len(found)
        if found
        else None,
    )
