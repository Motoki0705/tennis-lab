"""What was stored comes back bit for bit, in the order of the updates, or not at all."""

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.redraw import film
from src.tasks.mono_scene_fm.redraw.film import (
    Film,
    Frames,
    build,
    pack,
    restore,
    rgb_of,
    store,
    unpack,
)
from src.tasks.mono_scene_fm.selfcorrect.config import load
from src.tasks.mono_scene_fm.selfcorrect.order import films
from src.tasks.mono_scene_fm.training import disk
from src.tasks.mono_scene_fm.training.disk import SharedDisk

CPU = torch.device("cpu")


def picture(times: int, seed: int) -> np.ndarray:
    """Noise in a corner that grows, and both ends of the range next to each other."""
    rng = np.random.default_rng(seed)
    rgb: np.ndarray = np.zeros((times, 448, 768, 3), np.uint8)
    rgb[:, ::2, :, 0] = 255
    rgb[:, :, ::3, 1] = 255
    for t in range(times):
        rgb[t, 10 : 40 + t, 5:90] = rng.integers(0, 256, (30 + t, 85, 3))
    return rgb


class Source:
    """Three views, of which the second is the longest."""

    manifest_sha = "b" * 64
    lengths = (2, 5, 3)

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = [
            dict(clip=f"clip_{i}", camera="cam0", split="train", frames=n)
            for i, n in enumerate(self.lengths)
        ]
        self.decoded: list[str] = []

    def read(self, row: Any) -> dict[str, np.ndarray]:
        times: np.ndarray = 2 * np.arange(row["frames"])
        return dict(frame=times, pts=1001 * times)

    def decode(self, row: Any, table: Any) -> np.ndarray:
        self.decoded.append(row["clip"])
        return picture(row["frames"], int(row["clip"][-1]))


class Step(NamedTuple):
    view: int
    mirrored: bool


@pytest.fixture
def frames(tmp_path: Path) -> Frames:
    """As ``build`` without its processes."""
    source, root = Source(), tmp_path / "version"
    film.bind_version(root, film._identity(), source.manifest_sha, shared=True)
    records = [store(source, root, row) for row in source.rows]
    film.finish(root, film._identity(), records, source.manifest_sha, 3, shared=True)
    return Frames(source, root)


def reel(frames: Frames, **options: int) -> Film:
    return Film(frames, frames.rows, SharedDisk(1e6, **options), CPU)


def test_any_bytes_come_back_across_the_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (5, 448, 768, 3), dtype=np.uint8)
    data, sizes = pack(rgb)
    moved = torch.empty((5, 3, 448, 768), dtype=torch.uint8)
    unpack(memoryview(data), sizes, moved.numpy())
    monkeypatch.setattr(film, "PART", 2)
    out = torch.empty(rgb.shape, dtype=torch.uint8)
    restore(moved, out)
    np.testing.assert_array_equal(out.numpy(), rgb)
    restore(moved, out, mirrored=True)
    np.testing.assert_array_equal(out.numpy()[:, :, ::-1], rgb)
    np.testing.assert_array_equal(rgb_of(memoryview(data), sizes), rgb)
    with pytest.raises(ValueError, match="disagree"):
        unpack(memoryview(data)[:-1], sizes, moved.numpy())


def test_a_still_picture_costs_almost_nothing() -> None:
    _, sizes = pack(np.repeat(picture(1, 0), 4, 0))
    assert max(sizes[1:]) < sizes[0] / 20


def test_the_frames_arrive_in_the_order_of_the_updates(frames: Frames) -> None:
    film_ = reel(frames)
    steps = [
        Step(1, False),
        Step(0, True),
        Step(2, False),
        Step(1, True),
        Step(1, False),
    ]
    for step, found in zip(steps, film_(iter(steps)), strict=True):
        expected = picture(Source.lengths[step.view], step.view)
        if step.mirrored:
            expected = expected[:, :, ::-1]
        np.testing.assert_array_equal(found.numpy(), expected)
    assert film_.totals["films"] == 5
    # Everything was read through the disk that the features share.
    assert film_.disk.bytes == film_.totals["bytes"] > 0
    assert list(film_(iter([]))) == []


def test_it_follows_the_updates_of_the_training(frames: Frames) -> None:
    """The view and the mirror of ``selfcorrect.order``, for the updates that draw."""
    steps = list(films(load(), len(frames.rows), 0, 20))
    assert 0 < len(steps) < 20 and {s.mirrored for s in steps} == {False, True}
    found = reel(frames)(films(load(), len(frames.rows), 0, 20))
    for step, shown in zip(steps, found, strict=True):
        expected = picture(Source.lengths[step.view], step.view)
        np.testing.assert_array_equal(
            shown.numpy(), expected[:, :, :: -1 if step.mirrored else 1]
        )


def test_it_reads_two_views_ahead_and_ends_early(frames: Frames) -> None:
    asked = []

    def steps() -> Any:
        for i in range(100):
            asked.append(i)
            yield Step(i % 3, False)

    shown = reel(frames)(steps())
    next(shown)
    next(shown)
    assert asked == [0, 1, 2, 3]
    shown.close()
    assert len(next(reel(frames)(iter([Step(1, False)])))) == 5


def test_a_film_comes_before_the_grids_that_wait(
    frames: Frames, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Many more grids are asked for than the disk can give for some time."""
    begun, real = [], disk._read
    may_end = {"grid": threading.Event(), film.FILE: threading.Event()}

    def slow(path: Path, view: memoryview, offset: int) -> None:
        begun.append(path.name)
        assert may_end[path.name].wait(30)
        real(path, view, offset)

    monkeypatch.setattr(disk, "_read", slow)
    film_ = reel(frames, readers=3)
    size = sum(frames.record(frames.rows[1])["sizes"])
    monkeypatch.setattr(film, "CHUNK", size // 3 + 1)  # three reads
    grid = tmp_path / "grid"
    grid.write_bytes(bytes(10))

    def until(ready: Callable[[], bool]) -> None:
        end = time.monotonic() + 30
        while not ready():
            assert time.monotonic() < end
            time.sleep(0.001)

    with ThreadPoolExecutor(13) as pool:
        grids = [
            pool.submit(film_.disk.fill, grid, memoryview(bytearray(10)), 0)
            for _ in range(12)
        ]
        until(lambda: len(begun) == 3)
        shown = film_(iter([Step(1, False)]))
        frame = pool.submit(next, shown)
        until(lambda: film_.disk._turn._urgent == 3)
        may_end["grid"].set()
        until(lambda: len(begun) == 6)
        may_end[film.FILE].set()
        np.testing.assert_array_equal(frame.result().numpy(), picture(5, 1))
        for job in grids:
            job.result()
    assert begun == ["grid"] * 3 + [film.FILE] * 3 + ["grid"] * 9


@pytest.mark.parametrize("fault", ["changed", "cut"])
def test_a_damaged_file_stops(frames: Frames, fault: str) -> None:
    path = frames.root / frames.record(frames.rows[1])["file"]
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 1
    path.write_bytes(data if fault == "changed" else data[:-1])
    with pytest.raises(ValueError, match="SHA-256" if fault == "changed" else "size"):
        next(reel(frames)(iter([Step(1, False)])))
    with pytest.raises(ValueError, match="SHA-256"):
        frames.decode(frames.rows[1], {})


def test_the_extraction_reads_the_pixels_of_the_videos(frames: Frames) -> None:
    for i, row in enumerate(frames.rows):
        found = frames.decode(row, frames.read(row))
        np.testing.assert_array_equal(found, picture(row["frames"], i))


def test_finished_views_are_only_checked(tmp_path: Path) -> None:
    source, root = Source(), tmp_path / "version"
    first = store(source, root, source.rows[0])
    assert store(source, root, source.rows[0]) == first
    assert source.decoded == ["clip_0"]
    with pytest.raises(ValueError, match="another input"):
        store(source, root, dict(source.rows[0], split="val"))


def test_all_views_in_processes(tmp_path: Path) -> None:
    root, source = tmp_path / "version", Source()
    found = build(source, root, 2)
    assert (found["views"], found["frames"]) == (3, 10)
    assert (
        Frames(source, root).identity()["manifest_sha256"] == found["manifest_sha256"]
    )
    other = Source()
    other.manifest_sha = "c" * 64
    with pytest.raises(ValueError, match="not the frames"):
        Frames(other, root)
