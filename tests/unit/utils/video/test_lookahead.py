from collections.abc import Generator
from concurrent.futures import Future, wait
from threading import Event, current_thread
from weakref import ref

import pytest

from src.utils.video import prefetch
from src.utils.video.prefetch import prefetch_one


def test_prefetch_retains_one_next_item_and_joins_after_consumer_error() -> None:
    class Buffer:
        pass

    prepared_next = Event()
    worker = []
    buffers = []
    closed = []

    def source() -> Generator[Buffer, None, None]:
        worker.append(current_thread())
        try:
            for index in range(4):
                buffer = Buffer()
                buffers.append(ref(buffer))
                if index == 1:
                    prepared_next.set()
                yield buffer
        finally:
            closed.append(True)

    with pytest.raises(ValueError, match="forward failed"), prefetch_one(source()) as items:
        first = next(items)
        assert prepared_next.wait(3)
        assert len(buffers) == 2 and buffers[0]() is first
        assert worker != [current_thread()]
        raise ValueError("forward failed")

    assert closed == [True] and not worker[0].is_alive()
    assert buffers[1]() is None


def test_prefetch_delivers_ordered_items_before_producer_error() -> None:
    def source() -> Generator[int, None, None]:
        yield 41
        yield 17
        raise ValueError("bad frame")

    with prefetch_one(source()) as items:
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

    def release_then_wait(pending: tuple[Future[int], ...]) -> None:
        assert not closed.is_set()
        release.set()
        wait(pending)

    monkeypatch.setattr(prefetch, "wait", release_then_wait)
    with pytest.raises(KeyboardInterrupt, match="stop while waiting") as caught, prefetch_one(source()) as items:
        assert items._next is not None
        monkeypatch.setattr(items._next, "result", interrupt_result)
        next(items)

    assert caught.value is interrupted
    assert release.is_set() and closed.is_set() and not workers[0].is_alive()
