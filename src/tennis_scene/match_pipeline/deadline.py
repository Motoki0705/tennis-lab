"""Supervise the CLI worker independently of its Python and native threads."""

from __future__ import annotations

import json
import os
import selectors
import signal
import subprocess
import sys
from contextlib import suppress
from pathlib import Path
from threading import current_thread, get_ident, main_thread
from time import monotonic
from typing import TYPE_CHECKING
from uuid import uuid4

from src.utils.io import utc_now_iso, write_json_atomic

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

WORKER_FD = "TENNIS_MATCH_WATCHDOG_FD"
STAGE_TIMEOUT = "TENNIS_MATCH_STAGE_TIMEOUT_SECONDS"
DEFAULT_SECONDS = 4 * 60 * 60
_MAIN_THREAD = 0


def stage_timeout_seconds() -> int:
    try:
        limit = int(os.environ.get(STAGE_TIMEOUT, DEFAULT_SECONDS))
    except ValueError:
        limit = 0
    if limit < 1:
        raise ValueError(f"{STAGE_TIMEOUT} must be a positive integer")
    return limit


def announce_stage(
    name: str, workspace: Path | None = None, *, timeout_factor: int | None = 1
) -> None:
    """Replace the deadline of the calling thread. Without a factor it has none.

    Stages of other threads keep their deadlines, so they cannot extend or end this one.
    """
    fd = os.environ.get(WORKER_FD)
    if fd is not None:
        message = {
            "thread": _MAIN_THREAD
            if current_thread() is main_thread()
            else get_ident(),
            "stage": name,
            "workspace": str(workspace) if workspace else None,
            "timeout_factor": timeout_factor,
        }
        os.write(int(fd), (json.dumps(message) + "\n").encode())


def _signal_session(leader: int, sig: signal.Signals) -> None:
    # Codex attempts use separate process groups within the supervised session.
    groups = {leader}
    for path in Path("/proc").glob("[0-9]*/stat"):
        with suppress(FileNotFoundError, ProcessLookupError, PermissionError):
            fields = path.read_bytes().rsplit(b")", 1)[1].split()
            if int(fields[3]) == leader:
                groups.add(int(fields[2]))
    for group in groups:
        with suppress(ProcessLookupError):
            os.killpg(group, sig)


def _stop(process: subprocess.Popen[bytes], sig: signal.Signals) -> None:
    _signal_session(process.pid, sig)
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=5)
    _signal_session(process.pid, signal.SIGKILL)
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=5)


def record_timeout(stage: str, workspace: Path | None, limit: float) -> str:
    reason = f"Match stage {stage} exceeded its {limit:g}-second deadline"
    print(reason, file=sys.stderr, flush=True)
    if workspace is not None:
        path = workspace / "timeouts" / f"{uuid4().hex}.json"
        write_json_atomic(
            path,
            {
                "stage": stage,
                "status": "failed",
                "error_type": "StageTimeout",
                "reason": reason,
                "finished_at": utc_now_iso(),
            },
        )
    return reason


def supervise(
    command: Sequence[str], limit: float, *, environment: Mapping[str, str] | None = None
) -> int:
    """Bound each thread's announced stage and tear down this invocation's process group."""
    env = dict(os.environ if environment is None else environment)
    read_fd, write_fd = os.pipe()
    env[WORKER_FD] = str(write_fd)
    try:
        process = subprocess.Popen(
            command,
            env=env,
            pass_fds=(write_fd,),
            start_new_session=True,
        )
    except BaseException:
        os.close(read_fd)
        raise
    finally:
        os.close(write_fd)

    stop_signal = signal.SIGINT

    def interrupt(signum: int, _frame: object) -> None:
        nonlocal stop_signal
        stop_signal = signal.Signals(signum)
        raise KeyboardInterrupt

    handlers = {
        sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    workspace: Path | None = None
    # Each thread's stage: when it has to end, its name and the seconds it was given.
    deadlines = {_MAIN_THREAD: (monotonic() + limit, "startup", limit)}
    pending = b""

    def remaining() -> float | None:
        return max(0.0, min(deadlines.values())[0] - monotonic()) if deadlines else None

    try:
        with selectors.DefaultSelector() as selector:
            selector.register(read_fd, selectors.EVENT_READ)
            while selector.select(remaining()):
                block = os.read(read_fd, 4096)
                if not block:
                    code = process.wait(timeout=remaining())
                    return code if code >= 0 else 128 - code
                *records, pending = (pending + block).split(b"\n")
                for record in records:
                    event = json.loads(record)
                    workspace = (
                        Path(event["workspace"]) if event["workspace"] else workspace
                    )
                    if event["timeout_factor"] is None:
                        deadlines.pop(event["thread"], None)
                    else:
                        seconds = limit * event["timeout_factor"]
                        expiry = monotonic() + seconds
                        deadlines[event["thread"]] = (expiry, event["stage"], seconds)
    except KeyboardInterrupt:
        _stop(process, stop_signal)
        return 128 + stop_signal
    except subprocess.TimeoutExpired:
        pass
    except BaseException:
        _stop(process, signal.SIGTERM)
        raise
    finally:
        os.close(read_fd)
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    _, stage, seconds = min(deadlines.values())
    _stop(process, signal.SIGTERM)
    record_timeout(stage, workspace, seconds)
    return 124
