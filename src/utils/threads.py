"""Compute short CPU operations on the thread that calls them."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import cv2
import torch


@contextmanager
def single_threaded_operations() -> Iterator[None]:
    """Stop torch and OpenCV from dividing an operation among cores.

    From some 10,000 numbers on they give every core a share and wait for the last
    one. That pays off for long operations. A short one takes microseconds, while a
    core that is busy with another program becomes free after milliseconds: at a load
    of 78 on 12 cores, joining 8 image crops took 130 ms instead of 0.2 ms, with
    other cores kept waiting.

    OpenCV's count belongs to the whole process. Torch's belongs to the calling thread
    and to the threads that use torch for the first time meanwhile. Video decoding,
    processes and Python threads keep theirs.
    """
    counts = (
        (torch.get_num_threads, torch.set_num_threads),
        (cv2.getNumThreads, cv2.setNumThreads),
    )
    before = [current() for current, _ in counts]
    try:
        for _, limit in counts:
            limit(1)
        yield
    finally:
        for (_, limit), count in zip(counts, before, strict=True):
            limit(count)
