"""Resident services hand over to a new active generation between work items.

A resident started by ``tl <entry>`` keeps the generation it was launched
with. At each idle boundary it reads ``active`` once; when another generation
became active it stops accepting work, finishes the current item and exits 0.
Its unit restarts it with ``Restart=always``, and the new process launches
from the new active generation. Development launches never hand over.
"""

from __future__ import annotations

import fcntl
import json
import os
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from .context import active_changed, current

HANDOVER = "runtime_handover"


def handover_due(entry: str) -> bool:
    """Report a pending handover once, in the service journal."""
    if not active_changed():
        return False
    print(
        json.dumps(
            {"event": HANDOVER, "entry": entry, "generation": current().generation}
        ),
        file=sys.stderr,
        flush=True,
    )
    return True


@contextmanager
def single_owner(path: Path) -> Iterator[bool]:
    """Hold an exclusive, non-blocking flock for the resident's lifetime."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True
    finally:
        os.close(descriptor)


class Watcher:
    """Poll for a handover from a thread while an event loop serves requests."""

    def __init__(self, entry: str, stop: Callable[[], None], interval: float) -> None:
        self.entry = entry
        self.stop = stop
        self.interval = interval
        self.handover = False
        self.error: BaseException | None = None
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def _watch(self) -> None:
        try:
            while not self._done.wait(self.interval):
                if handover_due(self.entry):
                    self.handover = True
                    break
        except BaseException as exc:  # Reported by close() in the serving thread.
            self.error = exc
        else:
            if not self.handover:
                return
        self.stop()

    def __enter__(self) -> Watcher:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._done.set()
        self._thread.join()
        if self.error is not None:
            raise self.error
