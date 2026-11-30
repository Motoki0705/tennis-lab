"""Fail a test step that blocks, instead of hanging its pytest worker.

The repo has no pytest-timeout plugin, and a blocked test stops its whole CI
shard until the job times out. ``time_limit`` raises in the main thread when
the block runs too long (SIGALRM interrupts sleeps and event-loop selects).
"""

from __future__ import annotations

import signal
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from types import FrameType


class TimeLimitExceeded(AssertionError):
    """The guarded block did not finish in time."""


@contextmanager
def time_limit(seconds: float) -> Iterator[None]:
    """Raise TimeLimitExceeded if the block runs longer than ``seconds``."""
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("time_limit uses SIGALRM, which only the main thread gets")
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise RuntimeError("time_limit does not nest or share the real-time timer")

    def expire(signum: int, frame: FrameType | None) -> None:
        raise TimeLimitExceeded(f"the block did not finish within {seconds} s")

    previous = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
