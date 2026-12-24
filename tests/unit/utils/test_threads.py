"""One operation, one thread; afterwards the process has the threads it had before."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import cv2
import pytest
import torch

from src.utils.threads import single_threaded_operations


@pytest.fixture
def threads() -> Iterator[Callable[[], dict[str, int]]]:
    before = torch.get_num_threads(), cv2.getNumThreads()
    torch.set_num_threads(3)
    cv2.setNumThreads(3)
    yield lambda: {"torch": torch.get_num_threads(), "cv2": cv2.getNumThreads()}
    torch.set_num_threads(before[0])
    cv2.setNumThreads(before[1])


def test_every_library_is_limited_and_gets_its_threads_back(threads: Callable[[], dict[str, int]]) -> None:
    three = {"torch": 3, "cv2": 3}
    one = {"torch": 1, "cv2": 1}
    assert threads() == three
    with single_threaded_operations():
        assert threads() == one
        with single_threaded_operations():
            assert threads() == one
        assert threads() == one
    assert threads() == three
    with pytest.raises(KeyboardInterrupt), single_threaded_operations():
        raise KeyboardInterrupt
    assert threads() == three
