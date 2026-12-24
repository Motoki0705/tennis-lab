"""Observe real flock ownership from an independent process."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

PROBE = """
import fcntl, pathlib, sys
with pathlib.Path(sys.argv[1]).open('a') as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print('held')
    else:
        print('free')
"""


def available(path: Path) -> bool:
    result = subprocess.run(
        [sys.executable, "-c", PROBE, str(path)],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.stdout.strip() in {"held", "free"}
    return result.stdout.strip() == "free"


def wait_for_flock(process: subprocess.Popen[str] | subprocess.Popen[bytes]) -> None:
    """Wait until ``process`` or one of its descendants blocks in flock."""
    deadline = time.monotonic() + 120
    while True:
        assert process.poll() is None, "process ran before the lock was released"
        pids = [process.pid]
        for pid in pids:
            try:
                if "lock" in Path(f"/proc/{pid}/wchan").read_text():
                    return
                pids.extend(
                    int(child)
                    for child in Path(f"/proc/{pid}/task/{pid}/children")
                    .read_text()
                    .split()
                )
            except ProcessLookupError:
                continue
            except FileNotFoundError:
                continue
        assert time.monotonic() < deadline, "process did not reach the lock"
        time.sleep(0.02)
