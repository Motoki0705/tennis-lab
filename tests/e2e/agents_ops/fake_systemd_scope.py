#!/usr/bin/env python3
"""``systemd-run --user --scope`` for dispatcher worker launches, without systemd.

A real scope runs the command in place with the caller's environment and
refuses a second unit of the same name while the first is loaded. The fake
keeps both: it holds a per-unit lock across ``exec`` and fails like systemd
when another process still holds it. Any other invocation is refused, so a new
``systemd-run`` use cannot pass through unnoticed.
"""

from __future__ import annotations

import fcntl
import os
import sys
from pathlib import Path

FIXED = ["--user", "--scope", "--quiet", "--collect"]
PREFIX = "--unit=tennis-lab-dispatch-worker-"


def main() -> None:
    args = sys.argv[1:]
    if "--" not in args:
        sys.exit("fake systemd-run: expected -- before the command")
    split = args.index("--")
    flags, command = args[:split], args[split + 1 :]
    if (
        flags[:-1] != FIXED
        or len(flags) != len(FIXED) + 1
        or not flags[-1].startswith(PREFIX)
        or not command
    ):
        sys.exit(f"fake systemd-run: unsupported invocation {args!r}")
    unit = flags[-1].removeprefix("--unit=") + ".scope"
    units = Path(os.environ["FAKE_SYSTEMD_SCOPES"])
    units.mkdir(parents=True, exist_ok=True)
    lock = os.open(units / unit, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(
            f"Failed to start transient scope unit: Unit {unit} was already "
            "loaded or has a fragment file."
        )
    # The lock lives as long as the scope's main process, like the loaded unit.
    os.set_inheritable(lock, True)
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
