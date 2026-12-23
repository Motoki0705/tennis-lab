"""Unit tests for the background chunk manager.

The generators here only write empty scene directories, so a chunk is ready at
once; ``time_limit`` keeps the suite from hanging if a wait never ends.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from src.tasks.base.data.chunk_manager import (
    ChunkGenerator,
    ChunkManager,
    _write_train_split,
)
from tests.support.time_limit import time_limit

pytestmark = pytest.mark.unit

SCENES_PER_CHUNK = 2


@contextmanager
def _running(
    tmp_path: Path,
    before: Callable[[int], None] = lambda attempt: None,
    *,
    prefetch_chunks: int = 0,
) -> Iterator[ChunkManager]:
    """A manager whose generator calls ``before(attempt)`` and then writes its scenes."""
    attempts = iter(range(1000))

    def generate(chunk_dir: Path, *, first_scene: int, num_scenes: int, stop_event: threading.Event) -> None:
        del stop_event
        before(next(attempts))
        for number in range(first_scene, first_scene + num_scenes):
            (chunk_dir / "scenes" / f"scene_{number:03d}").mkdir(parents=True)

    manager = ChunkManager(
        chunks_dir=tmp_path / "chunks",
        chunk_generator_factory=lambda: generate,
        scenes_per_chunk=SCENES_PER_CHUNK,
        prefetch_chunks=prefetch_chunks,
    )
    try:
        with time_limit(10):
            yield manager
    finally:
        manager.stop()


def _failing(*failed_attempts: int) -> tuple[Callable[[int], None], list[RuntimeError]]:
    failures: list[RuntimeError] = []

    def before(attempt: int) -> None:
        if attempt in failed_attempts:
            failures.append(RuntimeError(f"attempt {attempt} failed"))
            raise failures[-1]

    return before, failures


def _scenes(chunk: Path) -> list[str]:
    return (chunk / "train.txt").read_text().splitlines()


def _wait_until(condition: Callable[[], bool]) -> None:
    while not condition():
        time.sleep(0.01)


def test_train_split_lists_scene_directories(tmp_path: Path) -> None:
    for name in ("scene_001", "scene_000"):
        (tmp_path / "scenes" / name).mkdir(parents=True)
    (tmp_path / "scenes" / "not_a_directory.txt").write_text("x")

    _write_train_split(tmp_path)

    assert _scenes(tmp_path) == ["scene_000", "scene_001"]


def test_train_split_rejects_an_empty_chunk(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="No scenes were generated"):
        _write_train_split(tmp_path)


def test_a_chunk_holds_the_same_scenes_in_every_run(tmp_path: Path) -> None:
    """A resumed run asks for a later chunk first, and attempts may fail in one run only."""
    before, failures = _failing(0, 1)
    with _running(tmp_path) as uninterrupted:
        chunks = [_scenes(uninterrupted.use(number)) for number in range(3)]
    with _running(tmp_path, before) as with_failures:
        retried = [_scenes(with_failures.use(number)) for number in range(3)]
    with _running(tmp_path) as resumed:
        last = _scenes(resumed.use(2))

    assert last == chunks[2]
    assert len(failures) == 2 and retried[1:] == chunks[1:]
    # A new attempt draws scenes that no other chunk has.
    assert len({scene for chunk in [*chunks, retried[0]] for scene in chunk}) == 4 * SCENES_PER_CHUNK


def test_chunks_are_generated_ahead_and_deleted_after_use(tmp_path: Path) -> None:
    attempts: list[int] = []
    with _running(tmp_path, attempts.append, prefetch_chunks=2) as manager:
        first = manager.use(0)
        assert first.is_dir()
        _wait_until(lambda: set(manager._ready) == {0, 1, 2})

        assert manager.use(1).is_dir()
        _wait_until(lambda: set(manager._ready) == {1, 2, 3} and not first.exists())
        # The chunk in use and the two ahead of it are complete, so nothing more is made.
        assert manager.use(1) == manager._ready[1]
        assert attempts == [0, 1, 2, 3]
    assert not manager.session_dir.exists()


def test_a_chunk_that_is_no_longer_wanted_is_deleted(tmp_path: Path) -> None:
    """Optimizer setup asks for epoch 0 even when a resumed run then continues much later."""
    def before(attempt: int) -> None:
        if attempt == 1:  # chunk 1, generated ahead while training jumps to chunk 5
            _wait_until(lambda: manager._wanted.start == 5)

    with _running(tmp_path, before, prefetch_chunks=1) as manager:
        manager.use(0)
        chunk = manager.use(5)
        _wait_until(lambda: {path.name for path in manager.session_dir.iterdir()} == {"chunk_5_0", "chunk_6_0"})
        assert chunk.name == "chunk_5_0"


def test_use_raises_when_generation_keeps_failing(tmp_path: Path) -> None:
    """Training waits without a time limit, so a broken generator must end the wait."""
    before, failures = _failing(*range(10))
    with _running(tmp_path, before) as manager:
        with pytest.raises(RuntimeError, match="3 times for one chunk") as raised:
            manager.use(0)
        assert len(failures) == 3
        assert raised.value.__cause__ is failures[-1]
        assert not list(manager.session_dir.iterdir())


def test_a_failure_ahead_does_not_stop_the_chunk_in_use(tmp_path: Path) -> None:
    before, failures = _failing(1, 2, 3)
    with _running(tmp_path, before, prefetch_chunks=1) as manager:
        manager.use(0)
        _wait_until(lambda: manager._generation_error is not None)
        assert manager.use(0).is_dir()
        with pytest.raises(RuntimeError, match="3 times for one chunk") as raised:
            manager.use(1)
        assert raised.value.__cause__ is failures[-1]


def test_use_raises_when_the_generator_cannot_be_built(tmp_path: Path) -> None:
    broken = ValueError("generator_device must be cpu")

    def factory() -> ChunkGenerator:
        raise broken

    manager = ChunkManager(chunks_dir=tmp_path / "chunks", chunk_generator_factory=factory, scenes_per_chunk=1, prefetch_chunks=0)
    try:
        with time_limit(10), pytest.raises(RuntimeError) as raised:
            manager.use(0)
        assert raised.value.__cause__ is broken
    finally:
        manager.stop()


def test_stop_does_not_validate_a_partial_chunk(tmp_path: Path) -> None:
    def generate(chunk_dir: Path, *, first_scene: int, num_scenes: int, stop_event: threading.Event) -> None:
        del chunk_dir, first_scene, num_scenes
        stop_event.wait()

    manager = ChunkManager(chunks_dir=tmp_path / "chunks", chunk_generator_factory=lambda: generate, scenes_per_chunk=1, prefetch_chunks=0)
    stopper = threading.Timer(0.05, manager.stop)
    stopper.start()
    with time_limit(10), pytest.raises(RuntimeError, match="stopped before chunk 0"):
        manager.use(0)
    stopper.join()

    assert manager._generation_error is None
    assert not manager.session_dir.exists()
