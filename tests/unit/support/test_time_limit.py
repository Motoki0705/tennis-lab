"""time_limit fails a blocked block quickly and leaves no timer behind."""

from __future__ import annotations

import signal
import threading
import time

import pytest

from tests.support.time_limit import TimeLimitExceeded, time_limit


def test_a_blocked_block_fails_at_the_limit() -> None:
    started = time.monotonic()
    with pytest.raises(TimeLimitExceeded, match="within 0.2 s"), time_limit(0.2):
        time.sleep(30)
    assert time.monotonic() - started < 5
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


def test_a_finished_block_cancels_the_timer_and_restores_the_handler() -> None:
    before = signal.getsignal(signal.SIGALRM)
    with time_limit(0.2):
        pass
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
    assert signal.getsignal(signal.SIGALRM) is before
    time.sleep(0.4)  # A timer left armed would fire here.


def test_it_refuses_where_it_cannot_interrupt() -> None:
    errors: list[BaseException] = []

    def guarded() -> None:
        try:
            with time_limit(1):
                pass
        except RuntimeError as exc:
            errors.append(exc)

    thread = threading.Thread(target=guarded)
    thread.start()
    thread.join()
    assert len(errors) == 1 and "main thread" in str(errors[0])
    with (
        time_limit(5),
        pytest.raises(RuntimeError, match="does not nest"),
        time_limit(1),
    ):
        pass
