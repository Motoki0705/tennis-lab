"""Unit tests for the background chunk manager.

These exercise the deterministic, single-threaded pieces (id allocation,
split-file writing, used-marking, session-dir cleanup) and one short
end-to-end background-generation cycle with a fast synchronous generator. The
generator writes scene dirs immediately so ``wait_for_ready_chunk`` returns
quickly; timeouts keep the suite from hanging if something regresses.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from src.tasks.base.data.chunk_manager import (
    ChunkGenerator,
    ChunkInfo,
    ChunkManager,
    ChunkState,
)
from tests.support.time_limit import time_limit

pytestmark = pytest.mark.unit


def _fast_generator_factory(scene_count: int = 2):
    """Generator that writes ``scene_count`` empty scene dirs synchronously."""

    def _generate(chunk_dir: Path, *, num_scenes: int, stop_event: threading.Event) -> None:
        scenes = chunk_dir / "scenes"
        scenes.mkdir(parents=True, exist_ok=True)
        for i in range(scene_count):
            (scenes / f"scene_{i:03d}").mkdir()

    return lambda: _generate


def _make_manager(tmp_path: Path, **kw) -> ChunkManager:
    return ChunkManager(
        chunks_dir=tmp_path / "chunks",
        chunk_generator_factory=_fast_generator_factory(kw.pop("scene_count", 2)),
        scenes_per_chunk=kw.pop("scenes_per_chunk", 2),
        epochs_per_chunk=kw.pop("epochs_per_chunk", 1),
        prefetch_chunks=kw.pop("prefetch_chunks", 0),
    )


def test_init_creates_session_dir(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)
    assert mgr.session_dir.exists()
    assert mgr.session_dir.parent == mgr.chunks_dir
    assert mgr.session_dir.name.startswith("session_")


def test_allocate_chunk_id_is_monotonic(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)
    ids = [mgr._allocate_chunk_id() for _ in range(4)]
    assert ids == [0, 1, 2, 3]
    assert mgr._next_chunk_id == 4


def test_write_train_split_lists_scene_dirs(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)
    chunk_dir = tmp_path / "c0"
    scenes = chunk_dir / "scenes"
    scenes.mkdir(parents=True)
    (scenes / "scene_001").mkdir()
    (scenes / "scene_000").mkdir()
    (scenes / "not_a_dir.txt").write_text("x")  # files are ignored

    mgr._write_train_split(chunk_dir)
    lines = (chunk_dir / "train.txt").read_text().splitlines()
    assert lines == ["scene_000", "scene_001"]  # sorted, dirs only


def test_write_train_split_raises_when_empty(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)
    chunk_dir = tmp_path / "empty"
    (chunk_dir / "scenes").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="No scenes were generated"):
        mgr._write_train_split(chunk_dir)


def test_mark_used_on_unknown_id_is_noop(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)
    # Should not raise even though id 99 was never registered.
    mgr.mark_used(99)


def test_delete_chunk_removes_dir_and_entry(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)
    chunk_dir = mgr.session_dir / "scene_0"
    chunk_dir.mkdir(parents=True)
    mgr._chunks[0] = ChunkInfo(chunk_id=0, path=chunk_dir)

    mgr._delete_chunk(0)
    assert 0 not in mgr._chunks
    assert not chunk_dir.exists()


def test_wait_for_ready_chunk_times_out_when_none(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)
    # No worker started, so no ready chunk -> returns None within the timeout.
    assert mgr.wait_for_ready_chunk(timeout=0.2) is None


def test_chunk_info_repr() -> None:
    info = ChunkInfo(chunk_id=3, path=Path("/x"))
    assert "id=3" in repr(info)
    assert info.state is ChunkState.PREPARING


def test_background_generation_cycle(tmp_path: Path) -> None:
    """One start->ready->mark_used->stop cycle with a fast generator."""
    mgr = _make_manager(tmp_path, prefetch_chunks=0, scene_count=2)
    mgr.start()
    try:
        chunk = mgr.wait_for_ready_chunk(timeout=10.0)
        assert chunk is not None
        assert chunk.state is ChunkState.READY
        assert (chunk.path / "train.txt").exists()
        assert (chunk.path / "scenes").is_dir()
        mgr.mark_used(chunk.chunk_id)
    finally:
        mgr.stop()
    # After stop, the session dir is cleaned up.
    assert not mgr.session_dir.exists()


def test_stop_cleans_session_dir(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)
    assert mgr.session_dir.exists()
    mgr.stop()
    assert not mgr.session_dir.exists()


def test_generation_stop_does_not_validate_an_intentionally_partial_chunk(
    tmp_path: Path,
) -> None:
    def _stop_during_generation(
        chunk_dir: Path,
        *,
        num_scenes: int,
        stop_event: threading.Event,
    ) -> None:
        del chunk_dir, num_scenes
        stop_event.set()

    mgr = ChunkManager(
        chunks_dir=tmp_path / "chunks",
        chunk_generator_factory=lambda: _stop_during_generation,
        scenes_per_chunk=2,
        prefetch_chunks=0,
    )

    mgr._generation_loop()

    assert not mgr._chunks


def _scripted_manager(
    tmp_path: Path, outcomes: list[str], *, prefetch_chunks: int
) -> tuple[ChunkManager, list[RuntimeError]]:
    """Generate chunks by script ("ok" or "fail"); the last outcome repeats."""
    failures: list[RuntimeError] = []
    write_scenes = _fast_generator_factory(1)()
    attempt = 0

    def _generate(
        chunk_dir: Path, *, num_scenes: int, stop_event: threading.Event
    ) -> None:
        nonlocal attempt
        outcome = outcomes[min(attempt, len(outcomes) - 1)]
        attempt += 1
        if outcome == "fail":
            failures.append(RuntimeError(f"attempt {attempt} failed"))
            raise failures[-1]
        write_scenes(chunk_dir, num_scenes=num_scenes, stop_event=stop_event)

    manager = ChunkManager(
        chunks_dir=tmp_path / "chunks",
        chunk_generator_factory=lambda: _generate,
        scenes_per_chunk=1,
        prefetch_chunks=prefetch_chunks,
    )
    return manager, failures


def test_wait_raises_when_generation_keeps_failing(tmp_path: Path) -> None:
    """Training waits without a time limit, so a broken generator must end the wait."""
    manager, failures = _scripted_manager(tmp_path, ["fail"], prefetch_chunks=0)
    manager.start()
    try:
        with (
            time_limit(5),
            pytest.raises(RuntimeError, match="3 consecutive") as raised,
        ):
            manager.wait_for_ready_chunk()
        assert len(failures) == 3
        assert raised.value.__cause__ is failures[-1]
        assert not list(manager.session_dir.iterdir())
    finally:
        manager.stop()


def test_wait_raises_when_the_generator_cannot_be_built(tmp_path: Path) -> None:
    broken = ValueError("generator_device must be cpu")

    def _factory() -> ChunkGenerator:
        raise broken

    manager = ChunkManager(
        chunks_dir=tmp_path / "chunks", chunk_generator_factory=_factory
    )
    manager.start()
    try:
        with time_limit(5), pytest.raises(RuntimeError) as raised:
            manager.wait_for_ready_chunk()
        assert raised.value.__cause__ is broken
    finally:
        manager.stop()


def test_isolated_generation_failures_do_not_stop_training(tmp_path: Path) -> None:
    """A success restarts the count, as every attempt draws new scenes."""
    manager, failures = _scripted_manager(
        tmp_path, ["fail", "fail", "ok"] * 2, prefetch_chunks=1
    )
    manager.start()
    try:
        served = []
        with time_limit(5):
            for _ in range(2):
                chunk = manager.wait_for_ready_chunk()
                assert chunk is not None
                served.append(chunk.chunk_id)
                manager.mark_used(chunk.chunk_id)
        assert served == [2, 5]
        assert len(failures) == 4
    finally:
        manager.stop()


def test_ready_chunks_are_served_before_the_failure_is_raised(tmp_path: Path) -> None:
    manager, failures = _scripted_manager(tmp_path, ["ok", "fail"], prefetch_chunks=1)
    manager.start()
    try:
        assert manager._worker_thread is not None
        manager._worker_thread.join(timeout=5)
        assert len(failures) == 3
        with time_limit(5):
            chunk = manager.wait_for_ready_chunk()
            assert chunk is not None and (chunk.path / "train.txt").is_file()
            manager.mark_used(chunk.chunk_id)
            with pytest.raises(RuntimeError, match="3 consecutive"):
                manager.wait_for_ready_chunk()
    finally:
        manager.stop()
