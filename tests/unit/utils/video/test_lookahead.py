from collections.abc import Generator
from threading import Event, current_thread
from weakref import ref

import pytest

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
