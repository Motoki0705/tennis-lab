"""Watch processes that a test did not start itself."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from tests.support.time_limit import time_limit


def running(pid: int) -> bool:
    """Whether the process still runs; one that only waits to be reaped has ended."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except FileNotFoundError:
        return False


def wait_until(condition: Callable[[], bool], *, seconds: float) -> None:
    """Return once the condition holds; fail the test if it takes longer."""
    with time_limit(seconds):
        while not condition():
            time.sleep(0.05)
