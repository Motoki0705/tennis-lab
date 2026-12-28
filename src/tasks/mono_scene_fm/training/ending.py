"""How a job ends although the shared disk may answer nobody any more.

``/hpc_share`` is a hard NFS mount. While its server is away, a read has no end, and
SIGKILL may not end the process that waits for it. Python waits for its children and
threads before it ends, so that one of them would keep the job, and with it the GPU,
until the time limit. A job that failed therefore leaves its records and goes.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import NoReturn

from ..features.inputs import Row

# Longer than all that happens between two reads of a healthy job: the registration of
# the RAM, a validation, a restart of the NFS server. Drive has ``Progress.without_reads``.
QUIET_SECONDS = 1800.0
RECORD_SECONDS = 300.0  # for the last records. They go to the same disk.
# Updates between two looks at the time that is left, and looks that make up the pace:
# 4000 updates, with one validation, about six times every example.
LOOK_EVERY, LOOKS = 500, 8
LAST_SECONDS = 600.0  # of a job, after its last update


class Outlook:
    """Do the updates that are left fit into the job, at the pace of the latest ones?

    The estimate before the run comes from a few minutes, and the disk may be slower
    later. This only tells. The number of updates belongs to the learning rate and stays.
    """

    def __init__(self, start: int, updates: int, ends: float) -> None:
        self.updates, self.ends = updates, ends
        self.looks = deque([(start, time.monotonic())], maxlen=LOOKS + 1)

    def after(self, step: int) -> Row | None:
        if step % LOOK_EVERY or step == self.updates:
            return None
        now = time.monotonic()
        self.looks.append((step, now))
        first, since = self.looks[0]
        pace = (now - since) / (step - first)
        left = pace * (self.updates - step)
        room = self.ends - time.time() - LAST_SECONDS
        found = dict(
            seconds_per_update=pace,
            hours_needed=left / 3600,
            hours_left=room / 3600,
            fits=left <= room,
        )
        if left > room:
            print(
                f"{'!' * 72}\nUpdate {step}: {left / 3600:.1f} h are needed for the "
                f"other {self.updates - step} updates, and the job ends in "
                f"{room / 3600:.1f} h.\nIt goes on, and their number stays.\n"
                f"{'!' * 72}",
                file=sys.stderr,
                flush=True,
            )
        return found


class Progress:
    """When a read of this job last came to its end, for all of its processes."""

    def __init__(self) -> None:
        context = mp.get_context("spawn")
        self._last = context.RawValue("d", time.monotonic())
        self._expected = context.RawValue("d", 0.0)

    def beat(self) -> None:
        self._last.value = time.monotonic()

    @contextmanager
    def without_reads(self, seconds: float) -> Iterator[None]:
        """For work that has a limit of its own. The quiet time begins after it."""
        self._expected.value = time.monotonic() + seconds
        try:
            yield
        finally:
            self.beat()
            self._expected.value = 0.0

    def quiet(self) -> float:
        return time.monotonic() - float(max(self._last.value, self._expected.value))


def publish(paths: Iterable[Path]) -> None:
    """After a failure. The normal output wrapper publishes only on success."""
    remote = os.environ["TENNIS_MEIJI_IA_DRIVE_OUTPUTS"]
    for path in paths:
        command = [
            "rclone",
            "copyto" if path.is_file() else "copy",
            "--checksum",
            "--no-traverse",
            str(path),
            f"{remote}/{path.name}",
        ]
        try:
            subprocess.run(command, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"Failed to publish {path.name}: {exc}", file=sys.stderr)


def _within(seconds: float | None, records: Callable[[], None]) -> bool:
    """Whether ``records`` came to its end, with or without an error. None: wait."""
    thread = threading.Thread(target=records, daemon=True, name="fm-records")
    thread.start()
    thread.join(seconds)
    return not thread.is_alive()


def end_failed(
    records: Callable[[], None],
    message: str | int,
    seconds: float | None = RECORD_SECONDS,
) -> NoReturn:
    """Exit code 1 after ``records``, also when a child survived SIGKILL."""
    written = _within(seconds, records)
    if written and not mp.active_children():
        raise SystemExit(message)
    # The disk that holds the records may hold stderr too.
    text = f"{message}. A process is left"
    _within(10, lambda: print(text, file=sys.stderr, flush=True))
    os._exit(1)


@contextmanager
def guard(
    progress: Progress,
    records: Callable[[str], None],
    *,
    quiet: float | None = None,
) -> Iterator[None]:
    """End the job with code 1 once no read has come to its end for ``quiet`` seconds.

    Whatever is stuck, this process or a child, in a read or on the GPU, no more reads
    follow it. ``records`` gets the reason and comes before anything is killed.
    """
    limit = QUIET_SECONDS if quiet is None else quiet
    reason = f"stuck: no read has ended for {limit:g} s"
    done = threading.Event()
    progress.beat()

    def last() -> None:
        print(reason, file=sys.stderr, flush=True)
        records(reason)

    def watch() -> None:
        while not done.wait(min(10.0, limit / 4)):
            if progress.quiet() > limit:
                _within(RECORD_SECONDS, last)
                for child in mp.active_children():
                    child.kill()
                os._exit(1)

    thread = threading.Thread(target=watch, daemon=True, name="fm-guard")
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()
