"""Wall-clock limits for publication on the parent CLI's main thread."""

from __future__ import annotations

import signal
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from types import FrameType


class PublicationBudgetExpired(BaseException):
    """Unwind pending I/O without recording an interrupted write as rejected."""


MUTATION_TIMEOUT = 10
_deadline: ContextVar[float | None] = ContextVar("publication_deadline", default=None)


def github_timeout(method: str) -> int:
    return MUTATION_TIMEOUT if _deadline.get() is not None and method != "GET" else 60


@contextmanager
def publication_dispatch() -> Iterator[None]:
    """Keep the durable attempt and its bounded HTTP dispatch together."""
    deadline = _deadline.get()
    if deadline is None:
        yield
        return
    if deadline - time.monotonic() < MUTATION_TIMEOUT + 1:
        raise PublicationBudgetExpired

    expired = False

    def defer(signum: int, frame: FrameType | None) -> None:
        nonlocal expired
        expired = True

    previous = signal.signal(signal.SIGALRM, defer)
    try:
        yield
    except Exception:
        # Let the publisher persist a definite rejection or transport error.
        if expired:
            signal.setitimer(signal.ITIMER_REAL, 0.25)
        raise
    finally:
        signal.signal(signal.SIGALRM, previous)
    if expired:
        raise PublicationBudgetExpired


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
    token = _deadline.set(started + seconds)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        _deadline.reset(token)
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if delay:
            signal.setitimer(
                signal.ITIMER_REAL,
                max(1e-6, delay - (time.monotonic() - started)),
                interval,
            )
