"""Wall-clock limits for publication on the parent CLI's main thread."""

from __future__ import annotations

import signal
import time
from collections.abc import Iterator
from contextlib import contextmanager
from types import FrameType


class PublicationBudgetExpired(BaseException):
    """Unwind pending I/O without recording an interrupted write as rejected."""


@contextmanager
def publication_budget(seconds: float) -> Iterator[None]:
    delay, interval = signal.getitimer(signal.ITIMER_REAL)
    if delay and delay <= seconds:
        # Preserve an outer publication budget or the caller's alarm.
        yield
        return
    if seconds <= 0:
        raise PublicationBudgetExpired

    def expire(signum: int, frame: FrameType | None) -> None:
        raise PublicationBudgetExpired

    started = time.monotonic()
    previous = signal.signal(signal.SIGALRM, expire)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if delay:
            signal.setitimer(
                signal.ITIMER_REAL,
                max(1e-6, delay - (time.monotonic() - started)),
                interval,
            )
