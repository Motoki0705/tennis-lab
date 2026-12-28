"""Grids on the local disk: every wrong byte is found, and the order never changes."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from src.tasks.mono_scene_fm.training import disk
from src.tasks.mono_scene_fm.training.disk import (
    DiskGrid,
    ReadAhead,
    Staging,
    copy,
    load,
    missing_bytes,
    reading,
    require_space,
    survey,
)
from src.tasks.mono_scene_fm.training.features import FeatureFile
from src.tennis_scene.analytics.ingest.input_files import file_sha256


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
    largest = max(g.elements for g in grids if g is not None)
    found: list[Any] = []
    with ReadAhead(Staging(largest, pin=False, **options), grids, order) as ahead:
        while (step := ahead.take()) is not None:
            index, waiting = step
            if waiting is None:
                found.append((index, None))
                continue
            view, info = ahead.receive(waiting)
            found.append((index, view.clone(), info))
            ahead.release(waiting)
    return found


def test_the_three_ways_to_read_agree_with_the_file(tmp_path: Path) -> None:
    file, grid = write(tmp_path / "source/a.safetensors", 5)
    room = torch.empty(grid.shape, dtype=torch.bfloat16)
    assert load(file, room).open().equal(grid) and room.equal(grid)
    here = survey(file)
    # 480 bytes of the grid, in chunks of 100.
    assert (here.elements, len(here.digests)) == (240, 5)
    target = tmp_path / "local/v1/a.safetensors"
    assert missing_bytes([(file, target)]) == file.path.stat().st_size
    there = copy(file, target)
    assert there.digests == here.digests and target.read_bytes() == (
        file.path.read_bytes()
    )
    assert missing_bytes([(file, target)]) == 0
    assert copy(file, target) == there  # used again, not written again


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda b: b[:-1] + bytes([b[-1] ^ 1]), "SHA-256"),
        (lambda b: b[:-1], "expected one BF16 grid"),
        (lambda b: b + b"x", "expected one BF16 grid"),
        (lambda b: b.replace(b"BF16", b"F16 "), "expected one BF16 grid|SHA-256"),
        (lambda b: b[:20], "ends early"),
    ],
)
def test_a_damaged_source_or_copy_is_never_used(
    damage: Callable[[bytes], bytes], message: str, tmp_path: Path
) -> None:
    file, grid = write(tmp_path / "source/a.safetensors", 5)
    good = file.path.read_bytes()
    earlier = tmp_path / "local/earlier.safetensors"
    copy(file, earlier)
    earlier.write_bytes(damage(good))
    with pytest.raises(ValueError, match=message):
        copy(file, earlier)
    assert earlier.read_bytes() == damage(good)  # the reader decides, not this code
    file.path.write_bytes(damage(good))
    target = tmp_path / "local/a.safetensors"
    for action in (
        lambda: survey(file),
        lambda: load(file, torch.empty(grid.shape, dtype=torch.bfloat16)),
        lambda: copy(file, target),
    ):
        with pytest.raises(ValueError, match=message):
            action()
    assert not target.exists()


def test_too_little_disk_stops_before_the_first_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    free = disk.RESERVE + 1000
    usage = type("Usage", (), dict(free=free))
    monkeypatch.setattr(disk.shutil, "disk_usage", lambda _: usage)
    require_space(tmp_path, 1000)
    with pytest.raises(MemoryError, match="needs 1001 bytes"):
        require_space(tmp_path, 1001)


def test_the_order_survives_any_mix_of_disk_and_ram(tmp_path: Path) -> None:
    files = [write(tmp_path / f"{i}.safetensors", 1 + i, i) for i in range(5)]
    grids = [None if i in (1, 3) else survey(f) for i, (f, _) in enumerate(files)]
    order = [1, 0, 2, 4, 3, 3, 0, 0, 4, 2, 1, 2, 1]
    for options in (dict(buffers=2, readers=1), dict(buffers=4, readers=3)):
        found = read(grids, order, **options)
        assert [step[0] for step in found] == order
        for index, view, *info in found:
            if grids[index] is None:
                assert view is None
                continue
            assert view.equal(files[index][1])
            assert info[0]["disk_bytes"] == view.nbytes
            assert 0 <= info[0]["disk_reads_ahead"] < options["buffers"]
    total = reading([step[2] for step in found if step[1] is not None])
    assert total["updates"] == 8
    assert total["bytes"] == 96 * (1 + 3 + 5 + 1 + 1 + 5 + 3 + 3)
    assert reading([])["gb_per_s"] is None


def test_reads_start_before_they_are_needed(tmp_path: Path, monkeypatch) -> None:
    files = [write(tmp_path / f"{i}.safetensors", 1, i)[0] for i in range(4)]
    grids = [survey(f) for f in files]
    started: list[str] = []
    third = threading.Event()
    original = disk._read_chunk

    def record(grid: DiskGrid, *rest: Any) -> tuple[float, float, float]:
        started.append(grid.file.path.stem)
        if len(started) == 3:
            third.set()
        return original(grid, *rest)

    monkeypatch.setattr(disk, "_read_chunk", record)
    staging = Staging(grids[0].elements, pin=False, buffers=3, readers=1)
    with ReadAhead(staging, grids, [0, 1, 2, 3]) as ahead:
        step = ahead.take()
        assert step is not None and step[1] is not None
        # Two more are on their way before anybody asked for them, but not a fourth.
        assert third.wait(5) and started == ["0", "1", "2"]
        ahead.receive(step[1])
        with pytest.raises(RuntimeError, match="Release"):
            [ahead.take() for _ in range(3)]
    with pytest.raises(ValueError, match="two buffers"):
        Staging(1, pin=False, buffers=1)


@pytest.mark.parametrize("slow", ["read", "hash"])
def test_the_log_tells_a_slow_disk_from_slow_checks(
    slow: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file, _ = write(tmp_path / "a.safetensors", 5)
    grid = survey(file)
    count = len(grid.digests)
    name = "_read" if slow == "read" else "sha256"
    original = getattr(disk, name)

    def late(*args: Any) -> Any:
        time.sleep(0.03)
        return original(*args)

    monkeypatch.setattr(disk, name, late)
    ((_, _, info),) = read([grid], [0], readers=2)
    other = "hash" if slow == "read" else "read"
    assert count > 2
    # Added up over the readers, so more than the time that passed.
    assert info[f"disk_{slow}_thread_seconds"] >= 0.03 * count
    assert info[f"disk_{other}_thread_seconds"] < 0.03
    assert 0.03 * count / 2 <= info["disk_seconds"] < 0.03 * count
    total = reading([info, info])
    for part in ("read", "hash"):
        key = f"{part}_thread_seconds"
        assert total[key] == pytest.approx(2 * info[f"disk_{key}"])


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

    def replaced(path: Path) -> None:
        twin = path.with_name("twin")
        twin.write_bytes(path.read_bytes())
        twin.replace(path)

    def cut(path: Path) -> None:
        os.truncate(path, path.stat().st_size - 1)

    cases: list[tuple[Callable[[Path], None], type[Exception], str]] = [
        (changed, ValueError, "chunk 3 changed"),
        (replaced, ValueError, "replaced after"),
        (cut, ValueError, "replaced after"),
        (Path.unlink, FileNotFoundError, "No such file"),
    ]
    for number, (harm, error, message) in enumerate(cases):
        file, _ = write(tmp_path / f"{number}.safetensors", 5)
        other, _ = write(tmp_path / f"{number}-other.safetensors", 5)
        grids = [survey(file), survey(other)]
        assert len(read(grids, [1, 0])) == 2
        harm(file.path)
        with pytest.raises(error, match=message) as caught:
            read(grids, [1, 0])
        named = str(caught.value) + "".join(getattr(caught.value, "__notes__", ()))
        assert file.path.name in named
