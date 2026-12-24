"""Compute short CPU operations on the thread that calls them."""

from __future__ import annotations

import ctypes
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from importlib import import_module

import cv2
import torch


def _openblas(module: str, suffix: str) -> tuple[Callable[[], int], Callable[[int], None]]:
    """The thread count of the OpenBLAS copy that belongs to one extension module."""
    library = ctypes.CDLL(import_module(module).__file__)
    return (
        getattr(library, f"scipy_openblas_get_num_threads{suffix}"),
        getattr(library, f"scipy_openblas_set_num_threads{suffix}"),
    )


@contextmanager
def single_threaded_operations() -> Iterator[None]:
    """Stop torch, OpenCV, numpy and scipy from dividing an operation among cores.

    From some 10,000 numbers on they give every core a share and wait for the last
    one. That pays off for long operations. A short one takes microseconds, while a
    core that is busy with another program becomes free after milliseconds: at a load
    of 78 on 12 cores, a dot product of 15,000 numbers took 16 ms instead of 0.02 ms
    and joining 8 image crops 130 ms instead of 0.2 ms, with other cores kept waiting.

    The counts belong to the whole process and are restored afterwards. Video
    decoding, processes and Python threads keep theirs.
    """
    counts = (
        (torch.get_num_threads, torch.set_num_threads),
        (cv2.getNumThreads, cv2.setNumThreads),
        _openblas("numpy.linalg._umath_linalg", "64_"),
        _openblas("scipy.linalg._fblas", ""),
    )
    before = [current() for current, _ in counts]
    try:
        for _, limit in counts:
            limit(1)
        yield
    finally:
        for (_, limit), count in zip(counts, before, strict=True):
            limit(count)
