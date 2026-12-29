"""Grids on the shared disk: every wrong byte is found, and the order never changes."""

from __future__ import annotations

import errno
import os
import pickle
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from src.tasks.mono_scene_fm.training import disk
from src.tasks.mono_scene_fm.training.disk import (
    DiskGrid,
    ReadAhead,
    SharedDisk,
    Staging,
    inspect,
    load,
    reading,
)
from src.tasks.mono_scene_fm.training.features import FeatureFile
from src.tennis_scene.analytics.ingest.input_files import file_sha256

FAST = 1e6  # MB/s


@pytest.fixture(autouse=True)
def small_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(disk, "CHUNK", 100)


def write(path: Path, patches: int, seed: int = 0) -> tuple[FeatureFile, torch.Tensor]:
    rng = torch.Generator().manual_seed(seed)
    grid = torch.randn(patches, 2, 3, 8, generator=rng).bfloat16()
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"features": grid}, path)
    return FeatureFile(path, tuple(grid.shape), file_sha256(path)), grid


def read(
    grids: Sequence[DiskGrid | None], order: list[int], **options: int
) -> list[Any]:
    here = [g for g in grids if g is not None]
    staging = Staging(max(g.elements for g in here), here[0].disk, pin=False, **options)
    found: list[Any] = []
    with ReadAhead(staging, grids, order) as ahead:
        while (step := ahead.take()) is not None:
            index, waiting = step
            if waiting is None:
                found.append((index, None))
                continue
            view, info = ahead.receive(waiting)
            found.append((index, view.clone(), info))
            ahead.release(waiting)
    return found


class Elsewhere(torch.Tensor):
    """A tensor in host memory that says it is on a GPU."""

    @property
    def device(self) -> torch.device:  # type: ignore[override]
        return torch.device("cuda")


def test_the_three_ways_to_read_agree_with_the_file(tmp_path: Path) -> None:
    file, grid = write(tmp_path / "a.safetensors", 5)
    here = inspect(file, SharedDisk(FAST))
    # 480 bytes of the grid, in chunks of 100.
    assert (here.elements, len([*here.chunks()])) == (240, 5)
    for kind in (torch.Tensor, Elsewhere):
        out = torch.empty(grid.numel(), dtype=torch.bfloat16)
        load(here, out.as_subclass(kind))
        assert out.view(grid.shape).equal(grid)
    assert disk.read(here).equal(grid)
    ((_, view, _),) = read([here], [0])
    assert view.equal(grid)
    # The header once, and then every byte of the grid exactly once in each way.
    head = file.path.stat().st_size - grid.nbytes
    assert here.disk.totals()["read_bytes"] == head + 4 * grid.nbytes


@pytest.mark.parametrize(
    ("damage", "message", "at_once"),
    [
        (lambda b: b[:-1] + bytes([b[-1] ^ 1]), "SHA-256", False),
        (lambda b: b.replace(b"features", b"feature5", 1), "one BF16 grid", True),
        (lambda b: b[:-1], "expected one BF16 grid", True),
        (lambda b: b + b"x", "expected one BF16 grid", True),
        (lambda b: b.replace(b"BF16", b"F16 "), "expected one BF16 grid", True),
        (lambda b: b[:20], "ends early", True),
        (None, "No such file", True),
    ],
)
def test_a_damaged_file_is_never_used(
    damage: Callable[[bytes], bytes] | None,
    message: str,
    at_once: bool,
    tmp_path: Path,
) -> None:
    """``at_once``: also before any grid is read, by its size and its header."""
    file, grid = write(tmp_path / "a.safetensors", 5)
    shared = SharedDisk(FAST)
    before = inspect(file, shared)
    if damage is None:
        file.path.unlink()
    else:
        file.path.write_bytes(damage(file.path.read_bytes()))
    actions: list[Callable[[], object]] = [
        lambda: inspect(file, shared),
        lambda: load(inspect(file, shared), torch.empty(240, dtype=torch.bfloat16)),
        lambda: disk.read(inspect(file, shared)),
        lambda: read([inspect(file, shared)], [0]),
    ]
    if not at_once:
        assert inspect(file, shared) == before
    for action in actions[not at_once :]:
        with pytest.raises((ValueError, FileNotFoundError), match=message):
            action()


def test_a_file_that_changes_during_the_run_stops_it(tmp_path: Path) -> None:
    def changed(path: Path) -> None:
        """One bit, with the size and the time stamp of before."""
        stat = path.stat()
        with path.open("r+b") as handle:
            handle.seek(-150, os.SEEK_END)
            old = handle.read(1)
            handle.seek(-150, os.SEEK_END)
            handle.write(bytes([old[0] ^ 1]))
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    def cut(path: Path) -> None:
        os.truncate(path, path.stat().st_size - 1)

    cases: list[tuple[Callable[[Path], None], type[Exception], str]] = [
        (changed, ValueError, "SHA-256 mismatch"),
        (cut, ValueError, "ends early"),
        (Path.unlink, FileNotFoundError, "No such file"),
    ]
    shared = SharedDisk(FAST)
    for number, (harm, error, message) in enumerate(cases):
        file, _ = write(tmp_path / f"{number}.safetensors", 5)
        other, _ = write(tmp_path / f"{number}-other.safetensors", 5)
        grids = [inspect(file, shared), inspect(other, shared)]
        assert len(read(grids, [1, 0])) == 2
        harm(file.path)
        with pytest.raises(error, match=message) as caught:
            read(grids, [1, 0])
        named = str(caught.value) + "".join(getattr(caught.value, "__notes__", ()))
        assert file.path.name in named


def test_another_time_stamp_or_inode_stops_nothing(tmp_path: Path) -> None:
    """NFS moved the time of a file by 5 us once it was written (LSF 4941)."""
    file, grid = write(tmp_path / "a.safetensors", 5)
    here = inspect(file, SharedDisk(FAST))
    stat = file.path.stat()
    os.utime(file.path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5000))
    assert disk.read(here).equal(grid)
    twin = file.path.with_name("twin")
    twin.write_bytes(file.path.read_bytes())
    twin.replace(file.path)
    assert read([here], [0])[0][1].equal(grid)


class Faulty:
    """``os.preadv`` that fails at chosen calls, from 0, with an error of the system."""

    def __init__(self, failures: dict[int, int]):
        self.failures, self.calls = failures, 0
        self.lock, self.original = threading.Lock(), os.preadv

    def __call__(self, fd: int, views: list[memoryview], offset: int) -> int:
        with self.lock:
            number, self.calls = self.calls, self.calls + 1
        if number in self.failures:
            views[0][:1] = b"?"  # what it wrote before it failed
            code = self.failures[number]
            raise OSError(code, os.strerror(code))
        return self.original(fd, views, offset)


def test_a_failed_read_is_repeated_and_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    monkeypatch.setattr(disk, "PAUSES", (0.0, 0.0, 0.0))
    file, grid = write(tmp_path / "a.safetensors", 5)
    here = inspect(file, SharedDisk(FAST, readers=1))
    faulty = Faulty({1: errno.EIO, 2: errno.ESTALE, 5: errno.ETIMEDOUT})
    monkeypatch.setattr(disk.os, "preadv", faulty)
    ((_, view, info),) = read([here], [0])
    assert view.equal(grid) and faulty.calls == 5 + 3
    assert info["disk_repeated_reads"] == 3
    assert reading([info])["repeated_reads"] == 3
    assert here.disk.totals()["repeated_reads"] == 3
    assert capsys.readouterr().err.count(f"{file.path} from ") == 3

    # The fourth failure in a row is the last, and other errors are not repeated.
    monkeypatch.setattr(disk, "CHUNK", 1000)
    for failures, calls in (
        (dict.fromkeys(range(4), errno.EIO), 4),
        ({0: errno.EACCES}, 1),
    ):
        faulty = Faulty(failures)
        monkeypatch.setattr(disk.os, "preadv", faulty)
        with pytest.raises(OSError) as caught:
            load(here, torch.empty(240, dtype=torch.bfloat16))
        assert faulty.calls == calls
        assert str(file.path) in "".join(caught.value.__notes__)


def test_the_first_failure_keeps_the_rest_of_the_file_unread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file, _ = write(tmp_path / "a.safetensors", 5)
    here = inspect(file, SharedDisk(FAST, readers=2))
    monkeypatch.setattr(disk, "CHUNK", 10)
    faulty = Faulty({0: errno.EACCES})

    def slow(*args: Any) -> int:
        time.sleep(0.02)
        return faulty(*args)

    monkeypatch.setattr(disk.os, "preadv", slow)
    with pytest.raises(PermissionError):
        disk.read(here)
    assert faulty.calls < 10  # of 48


def test_wrong_bytes_never_get_to_the_device(tmp_path: Path) -> None:
    file, _ = write(tmp_path / "a.safetensors", 5)
    here = inspect(file, SharedDisk(FAST))
    file.path.write_bytes(file.path.read_bytes()[:-1] + b"?")
    out = torch.zeros(240, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="SHA-256"):
        load(here, out.as_subclass(Elsewhere))
    assert not out.any()


def test_wrong_bytes_are_not_read_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file, _ = write(tmp_path / "a.safetensors", 5)
    here = inspect(file, SharedDisk(FAST))
    file.path.write_bytes(file.path.read_bytes()[:-1] + b"?")
    faulty = Faulty({})
    monkeypatch.setattr(disk.os, "preadv", faulty)
    with pytest.raises(ValueError, match="SHA-256"):
        disk.read(here)
    assert faulty.calls == 5


@pytest.mark.parametrize("size", [0, 1, 100, 730, 2000])
def test_a_digest_reads_all_parts_and_leaves_them_in_the_page_cache(
    size: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "grid"
    path.write_bytes(torch.randint(256, (size,), dtype=torch.uint8).numpy().tobytes())
    shared = SharedDisk(FAST, readers=3)
    active, most, lock = 0, 0, threading.Lock()
    original = os.preadv

    def slow(fd: int, views: list[memoryview], offset: int) -> int:
        nonlocal active, most
        with lock:
            active += 1
            most = max(most, active)
        time.sleep(0.01 + 0.01 * (offset // 100 % 2 == 0))  # out of order
        with lock:
            active -= 1
        return original(fd, views, offset)

    dropped: list[int] = []
    monkeypatch.setattr(disk.os, "preadv", slow)
    monkeypatch.setattr(disk.os, "posix_fadvise", lambda *a: dropped.append(a[2]))
    assert disk.digest(path, shared) == file_sha256(path)
    assert shared.bytes == size and not dropped
    assert most == min(3, -(-size // 100))


def test_a_digest_keeps_the_limit_and_stops_at_the_first_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "grid"
    path.write_bytes(bytes(5000))
    start = time.monotonic()
    disk.digest(path, SharedDisk(mb_per_s=0.01))
    assert 4900 / 10_000 <= time.monotonic() - start < 3  # at 10 kB/s
    faulty = Faulty({3: errno.EACCES})

    def slow(*args: Any) -> int:
        time.sleep(0.02)
        return faulty(*args)

    monkeypatch.setattr(disk.os, "preadv", slow)
    with pytest.raises(PermissionError):
        disk.digest(path, SharedDisk(FAST, readers=2))
    assert faulty.calls < 12  # of 50


def two_pipelines(grids: Sequence[DiskGrid]) -> tuple[list[Any], float]:
    """As in a validation: the read ahead of the training goes on beside it."""
    start = time.monotonic()
    other = threading.Thread(target=lambda: [disk.read(g) for g in grids[:2]])
    other.start()
    found = read(grids[2:], [0, 1])
    other.join()
    return found, time.monotonic() - start


def test_few_reads_at_a_time_and_none_stays_in_the_page_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = [write(tmp_path / f"{i}.safetensors", 5, i)[0] for i in range(4)]
    shared = SharedDisk(FAST, readers=3)
    grids = [inspect(file, shared) for file in files]
    active, most, dropped, lock = 0, 0, 0, threading.Lock()
    original = os.preadv

    def slow(fd: int, views: list[memoryview], offset: int) -> int:
        nonlocal active, most
        with lock:
            active += 1
            most = max(most, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return original(fd, views, offset)

    def advise(_: int, __: int, size: int, advice: int) -> None:
        nonlocal dropped
        assert advice == os.POSIX_FADV_DONTNEED
        with lock:
            dropped += size

    monkeypatch.setattr(disk.os, "preadv", slow)
    monkeypatch.setattr(disk.os, "posix_fadvise", advise)
    two_pipelines(grids)
    assert most == 3 and dropped == 4 * 480


@pytest.mark.parametrize("way", ["load", "each", "read ahead"])
def test_many_small_reads_wait_for_the_server_together(
    way: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every read takes 50 ms, and the later one of two neighbours comes first."""
    parts = 2 * disk.READERS
    files = [write(tmp_path / f"{i}.safetensors", 25, i) for i in range(3)]
    shared = SharedDisk(FAST)
    grids = [inspect(file, shared) for file, _ in files]
    monkeypatch.setattr(disk, "CHUNK", grids[0].nbytes // parts)
    head = len(grids[0].head)
    active, most, lock = 0, 0, threading.Lock()
    original = os.preadv

    def slow(fd: int, views: list[memoryview], offset: int) -> int:
        nonlocal active, most
        with lock:
            active += 1
            most = max(most, active)
        even = (offset - head) // disk.CHUNK % 2 == 0
        time.sleep(0.05 + 0.01 * even)
        with lock:
            active -= 1
        return original(fd, views, offset)

    monkeypatch.setattr(disk.os, "preadv", slow)
    start = time.monotonic()
    out = [torch.empty_like(grid) for _, grid in files]
    if way == "load":
        for grid, target in zip(grids, out, strict=True):
            load(grid, target)
    elif way == "each":
        disk.each(load, grids, out)
    else:
        out = [view for _, view, _ in read(grids, [0, 1, 2])]
    assert time.monotonic() - start < 3 * parts * 0.05 / 3  # one by one: 4.8 s
    assert most == disk.READERS == 16
    assert all(a.equal(b) for a, (_, b) in zip(out, files, strict=True))


def test_no_more_bytes_in_a_second_than_the_limit(tmp_path: Path) -> None:
    files = [write(tmp_path / f"{i}.safetensors", 5, i)[0] for i in range(4)]
    shared = SharedDisk(mb_per_s=0.005)
    grids = [inspect(file, shared) for file in files]
    found, seconds = two_pipelines(grids)
    # 1920 bytes at 5 kB/s. The last chunk has 80 bytes and starts after the others.
    assert 1840 / 5000 <= seconds < 3
    assert sum(info["disk_held_thread_seconds"] for _, _, info in found) > 0.1
    # Without a word from anybody: half of the line of 300 MB/s.
    assert SharedDisk().totals()["limit_mb_per_s"] == 150
    for limit, readers in ((0, 1), (-1, 1), (float("nan"), 1), (1, 0)):
        with pytest.raises(ValueError, match="positive limit"):
            SharedDisk(limit, readers)


def test_all_grids_share_one_disk_after_a_spawn(tmp_path: Path) -> None:
    """Else every grid would bring its own limits."""
    files = [write(tmp_path / f"{i}.safetensors", 1, i)[0] for i in range(2)]
    shared = SharedDisk(123.0, 2)
    progress = shared.progress
    grids = [inspect(file, shared) for file in files]
    with pytest.MonkeyPatch.context() as patch:
        # Only a spawn may pickle shared memory.
        patch.setattr(type(progress), "__reduce__", lambda _: (type(progress), ()))
        first, second = pickle.loads(pickle.dumps(grids))
    assert first.disk is second.disk
    assert first.disk.totals() == dict(
        read_bytes=0,
        busy_seconds=0.0,
        repeated_reads=0,
        readers=2,
        limit_mb_per_s=123.0,
    )


def test_the_busy_time_counts_reads_side_by_side_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also while they are still on their way: a disk that is always late never rests."""
    now, shared = [100.0], SharedDisk(FAST, readers=2)
    clock = SimpleNamespace(monotonic=lambda: now[0], sleep=lambda _: None)
    monkeypatch.setattr(disk, "time", clock)
    begun, ends = threading.Semaphore(0), [threading.Event(), threading.Event()]

    def held(path: Path, view: memoryview, offset: int, keep: bool) -> None:
        begun.release()
        assert ends[offset].wait(10)

    monkeypatch.setattr(disk, "_read", held)
    reads = [
        threading.Thread(target=shared.fill, args=(tmp_path, memoryview(b"abc"), i))
        for i in range(2)
    ]
    now[0] += 7  # nothing to do
    assert shared.busy_seconds() == 0
    reads[0].start()
    assert begun.acquire(timeout=10)
    now[0] += 2
    reads[1].start()
    assert begun.acquire(timeout=10)
    now[0] += 3
    assert shared.busy_seconds() == 5
    ends[0].set()
    reads[0].join()
    now[0] += 4
    ends[1].set()
    reads[1].join()
    now[0] += 11
    assert shared.busy_seconds() == 9
    assert shared.bytes == 6


def test_the_order_survives_any_mix_of_disk_and_ram(tmp_path: Path) -> None:
    files = [write(tmp_path / f"{i}.safetensors", 1 + i, i) for i in range(5)]
    order = [1, 0, 2, 4, 3, 3, 0, 0, 4, 2, 1, 2, 1]
    for buffers, readers in ((2, 1), (4, 3)):
        shared = SharedDisk(FAST, readers)
        grids = [
            None if i in (1, 3) else inspect(f, shared)
            for i, (f, _) in enumerate(files)
        ]
        found = read(grids, order, buffers=buffers)
        assert [step[0] for step in found] == order
        for index, view, *info in found:
            if grids[index] is None:
                assert view is None
                continue
            assert view.equal(files[index][1])
            assert info[0]["disk_bytes"] == view.nbytes
            assert 0 <= info[0]["disk_reads_ahead"] < buffers
    total = reading([step[2] for step in found if step[1] is not None])
    assert total["updates"] == 8
    assert total["bytes"] == 96 * (1 + 3 + 5 + 1 + 1 + 5 + 3 + 3)
    assert reading([])["gb_per_s"] is None


def test_reads_start_before_they_are_needed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = [write(tmp_path / f"{i}.safetensors", 1, i)[0] for i in range(4)]
    shared = SharedDisk(FAST, readers=1)
    grids = [inspect(f, shared) for f in files]
    started: list[str] = []
    third = threading.Event()
    original = disk._read

    def record(path: Path, *rest: Any) -> None:
        started.append(path.stem)
        if len(started) == 3:
            third.set()
        original(path, *rest)

    monkeypatch.setattr(disk, "_read", record)
    staging = Staging(grids[0].elements, shared, pin=False, buffers=3)
    with ReadAhead(staging, grids, [0, 1, 2, 3]) as ahead:
        step = ahead.take()
        assert step is not None and step[1] is not None
        # Two more are on their way before anybody asked for them, but not a fourth.
        assert third.wait(5) and started == ["0", "1", "2"]
        ahead.receive(step[1])
        with pytest.raises(RuntimeError, match="Release"):
            [ahead.take() for _ in range(3)]
    with pytest.raises(ValueError, match="two buffers"):
        Staging(1, shared, pin=False, buffers=1)


@pytest.mark.parametrize("slow", ["read", "hash"])
def test_the_log_tells_a_slow_disk_from_slow_checks(
    slow: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file, _ = write(tmp_path / "a.safetensors", 5)
    grid = inspect(file, SharedDisk(FAST, readers=2))
    count = len([*grid.chunks()])
    assert count > 2

    class LateHash:
        def __init__(self, data: bytes) -> None:
            self.hash = original_hash(data)

        def update(self, data: memoryview) -> None:
            time.sleep(0.03)
            self.hash.update(data)

        def hexdigest(self) -> str:
            return self.hash.hexdigest()

    original_hash, original_read = disk.sha256, disk._read

    def late_read(*args: Any) -> None:
        time.sleep(0.03)
        original_read(*args)

    if slow == "read":
        monkeypatch.setattr(disk, "_read", late_read)
    else:
        monkeypatch.setattr(disk, "sha256", LateHash)
    ((_, _, info),) = read([grid], [0])
    names = dict(read="disk_read_thread_seconds", hash="disk_hash_seconds")
    other = "hash" if slow == "read" else "read"
    assert info[names[slow]] >= 0.03 * count
    assert info[names[other]] < 0.03
    # Two readers work side by side, and the hash goes through the file in its order.
    side_by_side = 2 if slow == "read" else 1
    assert info["disk_seconds"] >= 0.03 * count / side_by_side
    total = reading([info, info])
    for name in names.values():
        key = name.removeprefix("disk_")
        assert total[key] == pytest.approx(2 * info[name])
