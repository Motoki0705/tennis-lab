"""Grids that stay on the shared disk, and the only way to read any grid from there.

The order of the examples is known, so a few pinned buffers always hold the next grids.
Every read checks the SHA-256 of the whole file before the grid is used. There is no
other copy to turn to: a file that is missing, short or changed ends the run and is named.

The disk is NFS and serves others too. A process reads not more than a set number of bytes
in a second, and keeps none of them in the page cache, except for a file that it maps
afterwards. A single reader waits for the server most of the time, so many of them read
small parts of the files side by side. A read that NFS answers with an error is repeated,
of the same file, and counted.
"""

from __future__ import annotations

import errno
import json
import os
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar

import torch
from torch import Tensor

from ..features.inputs import Row
from .ending import Progress

if TYPE_CHECKING:  # it reads through this module
    from .features import FeatureFile

CHUNK = 8 * 2**20  # of one read
BUFFERS = 3  # of a training process, each as large as the largest grid on disk
# At most, over all reads of the job: about half of the line that all users share.
MB_PER_S = 150.0
# Reads at a time. The kernel reads 128 kB ahead of each, in two requests of 64 kB that
# take 7.75 ms. 150 MB/s need 18 requests on their way, and this allows 32.
READERS = 16
FILES = 4  # at a time, before the training
# Errors that say nothing about the file, and the seconds before each further attempt.
TRANSIENT = frozenset({errno.EIO, errno.ESTALE, errno.ETIMEDOUT})
PAUSES = (5.0, 30.0, 120.0)

T = TypeVar("T")


class Part(NamedTuple):
    """Seconds of one read: its start, its end, and how long the limit held it back."""

    begin: float
    end: float
    held: float
    repeated: int


def _read(path: Path, view: memoryview, offset: int, keep: bool = False) -> None:
    # A descriptor of its own: the kernel reads ahead for each of them.
    fd = os.open(path, os.O_RDONLY)
    try:
        first, size = offset, len(view)
        while len(view):
            count = os.preadv(fd, [view], offset)
            if count == 0:
                raise ValueError(f"{path}: the file ends early")
            view, offset = view[count:], offset + count
        # An epoch does not fit into the page cache, and others need the room.
        if not keep:
            os.posix_fadvise(fd, first, size, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


class Turns:
    """Room for a few reads at a time. A waiting ``urgent`` one comes before all others.

    A semaphore gives a free place to whoever asks first, and that is a thread which has
    just finished a read of a grid. A film then waited for every grid that was asked for.
    """

    def __init__(self, places: int):
        self._free, self._urgent = places, 0
        self._changed = threading.Condition()

    @contextmanager
    def __call__(self, urgent: bool) -> Iterator[None]:
        with self._changed:
            self._urgent += urgent
            try:
                while not self._free or (self._urgent and not urgent):
                    self._changed.wait()
                self._free -= 1
            finally:
                self._urgent -= urgent
        try:
            yield
        finally:
            with self._changed:
                self._free += 1
                self._changed.notify_all()


class SharedDisk:
    """All reads of a process. Its grids hold the same object, also after a spawn.

    The processes of a job read one after the other, so its limits are those of the job.
    """

    def __init__(
        self,
        mb_per_s: float = MB_PER_S,
        readers: int = READERS,
        progress: Progress | None = None,
    ):
        if not mb_per_s > 0 or readers < 1:
            raise ValueError("Expected a positive limit and at least one reader")
        self.mb_per_s, self.readers = mb_per_s, readers
        self.progress = progress or Progress()
        self.bytes = 0
        self.repeated = 0
        self._reads, self._since, self._busy = 0, 0.0, 0.0  # see ``busy_seconds``
        self._turn = Turns(readers)
        self._lock = threading.Lock()
        self._free = 0.0  # when the limit lets the next read begin

    def __reduce__(self) -> tuple[Any, ...]:
        return SharedDisk, (self.mb_per_s, self.readers, self.progress)

    def _hold(self, size: int) -> float:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._free)
            self._free = start + size / (1e6 * self.mb_per_s)
        time.sleep(start - now)
        return start - now

    @contextmanager
    def _on_its_way(self) -> Iterator[None]:
        with self._lock:
            if self._reads == 0:
                self._since = time.monotonic()
            self._reads += 1
        try:
            yield
        finally:
            with self._lock:
                self._reads -= 1
                if self._reads == 0:
                    self._busy += time.monotonic() - self._since

    def busy_seconds(self) -> float:
        """So far, with one read or more on its way. One that the limit holds counts."""
        with self._lock:
            now = time.monotonic() - self._since if self._reads else 0.0
            return self._busy + now

    def fill(
        self,
        path: Path,
        view: memoryview,
        offset: int,
        *,
        urgent: bool = False,
        keep: bool = False,
    ) -> Part:
        """Fill ``view`` from the file. The caller checks what it got. ``keep`` leaves the
        bytes in the page cache, for a file that is mapped afterwards."""
        held, repeated = 0.0, 0
        with self._turn(urgent), self._on_its_way():
            begin = time.monotonic()
            for pause in (*PAUSES, None):
                held += self._hold(len(view))
                try:
                    _read(path, view, offset, keep)
                    break
                except OSError as exc:
                    if pause is None or exc.errno not in TRANSIENT:
                        exc.add_note(f"Reading {path} from {offset}: {repeated=}")
                        raise
                    repeated += 1
                    print(
                        f"{path} from {offset}: {exc}. Read again in {pause:g} s",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(pause)
            end = time.monotonic()
        with self._lock:
            self.bytes += len(view)
            self.repeated += repeated
        self.progress.beat()
        return Part(begin, end, held, repeated)

    def write(self, path: Path, data: memoryview) -> None:
        """A new file, within the same limit. None of it stays in the page cache, so what
        reads it afterwards reads the disk."""
        with path.open("xb") as file:
            for start in range(0, len(data), CHUNK):
                part = data[start : start + CHUNK]
                self._hold(len(part))
                file.write(part)
                self.progress.beat()
            file.flush()
            os.fsync(file.fileno())
            os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    def totals(self) -> Row:
        """What this process has read so far, and the limits."""
        return dict(
            read_bytes=self.bytes,
            busy_seconds=self.busy_seconds(),
            repeated_reads=self.repeated,
            readers=self.readers,
            limit_mb_per_s=self.mb_per_s,
        )


@dataclass(frozen=True)
class DiskGrid:
    """A file with the right size and header. Its bytes are checked by every read."""

    file: FeatureFile
    head: bytes  # what comes before the grid
    disk: SharedDisk

    @property
    def elements(self) -> int:
        return self.file.elements

    @property
    def nbytes(self) -> int:
        return self.elements * int(torch.bfloat16.itemsize)

    def chunks(self) -> Iterator[tuple[int, int]]:
        for start in range(0, self.nbytes, CHUNK):
            yield start, min(start + CHUNK, self.nbytes)

    def refuse(self, digest: str) -> None:
        if digest != self.file.sha256:
            raise ValueError(f"{self.file.path}: SHA-256 mismatch")


def digest(path: Path, disk: SharedDisk) -> str:
    """SHA-256 of a file of any kind, whose bytes stay in the page cache."""
    size, whole = path.stat().st_size, sha256()

    def part(start: int) -> bytearray:
        data = bytearray(min(CHUNK, size - start))
        disk.fill(path, memoryview(data), start, keep=True)
        return data

    with ThreadPoolExecutor(disk.readers, thread_name_prefix="fm-digest") as pool:
        waiting: deque[Future[bytearray]] = deque()
        try:
            for start in range(0, size, CHUNK):
                if len(waiting) == disk.readers:
                    whole.update(waiting.popleft().result())
                waiting.append(pool.submit(part, start))
            for later in waiting:
                whole.update(later.result())
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return whole.hexdigest()


def _bytes(values: Tensor) -> memoryview:
    return memoryview(values.view(-1).view(torch.uint8).numpy())


def inspect(file: FeatureFile, disk: SharedDisk) -> DiskGrid:
    """Cheap, and enough to find a missing or cut file. The grid has to be all of it, and
    codes have to be those of the scheme and of the grid that the reader expects."""
    path, size = file.path, file.elements * torch.bfloat16.itemsize
    start = bytearray(8)
    disk.fill(path, memoryview(start), 0)
    length = int.from_bytes(start, "little")
    if length > 2**20:
        raise ValueError(f"{path}: not a safetensors file")
    text = bytearray(length)
    disk.fill(path, memoryview(text), 8)
    header = json.loads(text)
    what = f"one BF16 grid {list(file.shape)}"
    if file.packed is None:
        header.pop("__metadata__", None)
        layout = dict(dtype="BF16", shape=list(file.shape), data_offsets=[0, size])
        expected = {"features": layout}
    else:
        expected = file.packed.header()
        what = f"{expected}, not {header}"
    if header != expected or path.stat().st_size != 8 + length + size:
        raise ValueError(f"{path}: expected {what}")
    return DiskGrid(file, bytes(start + text), disk)


def _start(
    grid: DiskGrid, out: memoryview, pool: ThreadPoolExecutor
) -> tuple[Future[Part], ...]:
    return tuple(
        pool.submit(
            grid.disk.fill, grid.file.path, out[start:stop], len(grid.head) + start
        )
        for start, stop in grid.chunks()
    )


def _check(
    grid: DiskGrid, out: memoryview, parts: Sequence[Future[Part]]
) -> tuple[float, float]:
    """Hash the chunks in their order as they come. The seconds of it, and its end."""
    whole, seconds = sha256(grid.head), 0.0
    for (start, stop), part in zip(grid.chunks(), parts, strict=True):
        part.result()
        begin = time.monotonic()
        whole.update(out[start:stop])
        seconds += time.monotonic() - begin
    grid.refuse(whole.hexdigest())
    return seconds, time.monotonic()


def read(grid: DiskGrid) -> Tensor:
    """The grid in a buffer of its own, for a single use of it. Codes are decoded."""
    values = torch.empty(grid.elements, dtype=torch.bfloat16)
    load(grid, values)
    if grid.file.packed is not None:
        out = torch.empty(grid.file.shape, dtype=torch.bfloat16)
        return grid.file.packed.decode(values, out)
    return values.view(grid.file.shape)


def load(grid: DiskGrid, out: Tensor) -> float:
    """One read into ``out`` on any device, of the grid or of its codes. After an error,
    nothing there may be used. Returns the seconds that the check took."""
    if out.device.type != "cpu":
        values = torch.empty(grid.elements, dtype=torch.bfloat16)
        seconds = load(grid, values)
        out.copy_(values.view_as(out))
        return seconds
    view = _bytes(out)
    with ThreadPoolExecutor(grid.disk.readers, thread_name_prefix="fm-disk") as pool:
        try:
            return _check(grid, view, _start(grid, view, pool))[0]
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def each(
    function: Callable[..., T], *columns: Iterable[Any], files: int = FILES
) -> list[T]:
    """For a few files at a time. The first failure keeps the remaining ones unread."""
    with ThreadPoolExecutor(files, thread_name_prefix="fm-load") as pool:
        jobs = [pool.submit(function, *items) for items in zip(*columns, strict=True)]
        try:
            return [job.result() for job in jobs]
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


class Staging:
    """The buffers of one training process. All of its pipelines take turns in them."""

    def __init__(
        self, elements: int, disk: SharedDisk, *, pin: bool, buffers: int = BUFFERS
    ):
        if buffers < 2:
            # One buffer stays in use until its grid is on the GPU.
            raise ValueError("Expected at least two buffers")
        self.disk = disk
        self.slots = [
            torch.empty(elements, dtype=torch.bfloat16, pin_memory=pin)
            for _ in range(buffers)
        ]


@dataclass(frozen=True)
class Read:
    """One grid, or its codes, on the way into a buffer."""

    slot: Tensor
    grid: DiskGrid
    parts: tuple[Future[Part], ...]
    check: Future[tuple[float, float]]

    def tensor(self) -> tuple[Tensor, float, float, Row]:
        """Wait for the grid. Also the start of its first read and the end of its check.

        The readers work side by side, so their seconds are added up over the threads.
        """
        hashed, end = self.check.result()
        parts = [part.result() for part in self.parts]
        view = self.slot[: self.grid.elements]
        if self.grid.file.packed is None:
            view = view.view(self.grid.file.shape)
        held = sum(part.held for part in parts)
        spent = sum(part.end - part.begin for part in parts)
        info = dict(
            disk_read_thread_seconds=spent - held,
            disk_held_thread_seconds=held,
            disk_hash_seconds=hashed,
            disk_repeated_reads=sum(part.repeated for part in parts),
        )
        return view, min(part.begin for part in parts), end, info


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
        self.pool = ThreadPoolExecutor(
            staging.disk.readers, thread_name_prefix="fm-disk"
        )
        # A check waits for its reads, so it must not take the thread of one.
        self.checks = ThreadPoolExecutor(
            len(staging.slots), thread_name_prefix="fm-check"
        )

    def __enter__(self) -> ReadAhead:
        return self

    def __exit__(self, *_: object) -> None:
        # Cancelled reads end the checks that wait for them.
        self.pool.shutdown(cancel_futures=True)
        self.checks.shutdown(cancel_futures=True)

    def _start(self, grid: DiskGrid) -> Read:
        slot = self.free.popleft()
        out = _bytes(slot[: grid.elements])
        parts = _start(grid, out, self.pool)
        return Read(slot, grid, parts, self.checks.submit(_check, grid, out, parts))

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
        return sum(read is not None and read.check.done() for _, read in self.queue)

    def receive(self, read: Read) -> tuple[Tensor, Row]:
        """Wait for ``read``. Its seconds leave out the reads that came before it."""
        start, ready = time.monotonic(), self.ready()
        view, begin, end, info = read.tensor()
        seconds = max(0.0, end - max(begin, self.busy_until))
        self.busy_until = max(end, self.busy_until)
        return view, dict(
            disk_bytes=view.nbytes,
            disk_seconds=seconds,
            disk_wait_seconds=time.monotonic() - start,
            disk_reads_ahead=ready,
            **info,
        )

    def release(self, read: Read) -> None:
        self.free.append(read.slot)
        self._fill()


def reading(rows: Iterable[Row]) -> Row:
    """How the disk kept up, over some updates."""
    found = [row for row in rows if "disk_bytes" in row]

    def total(key: str) -> Any:
        return sum(row[f"disk_{key}"] for row in found)

    size, seconds = total("bytes"), total("seconds")
    return dict(
        updates=len(found),
        waited_updates=sum(row["disk_wait_seconds"] > 0.001 for row in found),
        bytes=size,
        seconds=seconds,
        wait_seconds=total("wait_seconds"),
        read_thread_seconds=total("read_thread_seconds"),
        held_thread_seconds=total("held_thread_seconds"),
        hash_seconds=total("hash_seconds"),
        repeated_reads=total("repeated_reads"),
        gb_per_s=size / (1e9 * seconds) if seconds > 0 else None,
        mean_reads_ahead=total("reads_ahead") / len(found) if found else None,
    )
