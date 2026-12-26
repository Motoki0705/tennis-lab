from collections.abc import Generator
from threading import Event, current_thread
from typing import Any
from weakref import ref

import pytest

from src.utils.video.prefetch import prefetched
from tests.support.time_limit import time_limit


@pytest.mark.parametrize("depth", [1, 3])
def test_prefetch_retains_depth_next_items_and_joins_after_consumer_error(depth: int) -> None:
    class Buffer:
        pass

    prepared_next = Event()
    worker = []
    buffers = []
    closed = []

    def source() -> Generator[Buffer, None, None]:
        worker.append(current_thread())
        try:
            for index in range(depth + 3):
                buffer = Buffer()
                buffers.append(ref(buffer))
                if index == depth:
                    prepared_next.set()
                yield buffer
        finally:
            closed.append(True)

    with pytest.raises(ValueError, match="forward failed"), prefetched(source(), depth=depth) as items:
        first = next(items)
        assert prepared_next.wait(3)
        assert len(buffers) == 1 + depth and buffers[0]() is first
        assert worker != [current_thread()]
        raise ValueError("forward failed")

    assert closed == [True] and not worker[0].is_alive()
    assert all(buffer() is None for buffer in buffers[1:])


def test_prefetch_delivers_ordered_items_before_producer_error() -> None:
    def source() -> Generator[int, None, None]:
        yield 41
        yield 17
        raise ValueError("bad frame")

    with prefetched(source()) as items:
        assert [next(items), next(items)] == [41, 17]
        with pytest.raises(ValueError, match="bad frame"):
            next(items)


def test_prefetch_preserves_interruption_while_future_is_running(monkeypatch: pytest.MonkeyPatch) -> None:
    running = Event()
    release = Event()
    closed = Event()
    workers = []
    interrupted = KeyboardInterrupt("stop while waiting")

    def source() -> Generator[int, None, None]:
        workers.append(current_thread())
        try:
            running.set()
            if not release.wait(3):
                raise TimeoutError("cleanup did not wait for the input")
            yield 23
        finally:
            closed.set()

    def interrupt_result() -> int:
        assert running.wait(3)
        raise interrupted

    with pytest.raises(KeyboardInterrupt, match="stop while waiting") as caught, prefetched(source(), depth=2) as items:
        join = items._executor.shutdown

        def release_then_join(**options: Any) -> None:
            assert not closed.is_set()
            release.set()
            join(**options)

        monkeypatch.setattr(items._executor, "shutdown", release_then_join)
        monkeypatch.setattr(items._pending[0], "result", interrupt_result)
        next(items)

    assert caught.value is interrupted
    assert release.is_set() and closed.is_set() and not workers[0].is_alive()


def test_prefetched_sources_do_not_wait_for_each_other() -> None:
    """A source stuck in one long read must not hold back the reads of its peers."""
    resume = Event()

    def stuck() -> Generator[int, None, None]:
        assert resume.wait(3)
        yield 5

    with time_limit(10), prefetched(stuck()) as slow, prefetched(iter_values(7, 9)) as fast:
        try:
            assert list(fast) == [7, 9]
        finally:
            resume.set()
        assert list(slow) == [5]


def iter_values(*values: int) -> Generator[int, None, None]:
    yield from values
