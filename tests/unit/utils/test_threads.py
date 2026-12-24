"""One operation, one thread; afterwards the process has the threads it had before."""

from __future__ import annotations

import ctypes
from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import pytest
import torch

from src.utils.threads import single_threaded_operations


def _set_openblas(library: Path, count: int) -> None:
    suffix = "64_" if "openblas64_" in library.name else ""
    getattr(ctypes.CDLL(str(library)), f"scipy_openblas_set_num_threads{suffix}")(count)


def _openblas_threads(library: Path) -> int:
    suffix = "64_" if "openblas64_" in library.name else ""
    return int(getattr(ctypes.CDLL(str(library)), f"scipy_openblas_get_num_threads{suffix}")())


@pytest.fixture
def threads() -> Iterator[Callable[[], dict[str, int]]]:
    """Give every library three threads; read the OpenBLAS copies this process has really mapped."""
    mapped = {Path(line.split()[-1]) for line in Path("/proc/self/maps").read_text().splitlines() if "libscipy_openblas" in line}
    assert {path.parent.name for path in mapped} == {"numpy.libs", "scipy.libs"}
    before = torch.get_num_threads(), cv2.getNumThreads(), {path: _openblas_threads(path) for path in mapped}
    torch.set_num_threads(3)
    cv2.setNumThreads(3)
    for path in mapped:
        _set_openblas(path, 3)
    yield lambda: {"torch": torch.get_num_threads(), "cv2": cv2.getNumThreads(),
                   **{path.parent.name: _openblas_threads(path) for path in mapped}}
    torch.set_num_threads(before[0])
    cv2.setNumThreads(before[1])
    for path, count in before[2].items():
        _set_openblas(path, count)


def test_every_library_is_limited_and_gets_its_threads_back(threads: Callable[[], dict[str, int]]) -> None:
    three = dict.fromkeys(("torch", "cv2", "numpy.libs", "scipy.libs"), 3)
    one = dict.fromkeys(three, 1)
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
