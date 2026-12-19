"""Subprocess helpers shared by the ``.agents/ops`` jobs.

Every external command fails loudly with its stderr. Long-running agent commands run in
their own process group so a timeout or crash never leaves claude/codex (or the tools
they spawned) running after the caller removes their worktree.

Import with ``sys.path.insert(0, <.agents/ops/lib>)``; the ops jobs are scripts, not
an installed package.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import logging
import os
import shlex
import signal
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from threading import Event
from typing import TextIO

LOG = logging.getLogger("opsproc")
DEFAULT_TERM_GRACE_SECONDS = 5.0


class CommandError(RuntimeError):
    """An external command (gh, git, agent) failed or returned unusable output."""


class ProcessCancelled(CommandError):
    """The caller cancelled a process group; cleanup has completed on return."""


def process_identity(pid: int) -> dict[str, str | int] | None:
    """Linux PID identity, including boot/start time so stop cannot hit a reused PID."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except (FileNotFoundError, ProcessLookupError):
        return None
    fields = stat[stat.rindex(")") + 2 :].split()
    if fields[0] == "Z":
        return None
    return {
        "pid": pid,
        "start_ticks": fields[19],
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
    }


def pidfd_open(pid: int) -> int:
    """Return a Linux pidfd for ``pid``, falling back to libc when omitted by Python."""
    native = getattr(os, "pidfd_open", None)
    if native is not None:
        return int(native(pid))
    call = getattr(ctypes.CDLL(None, use_errno=True), "pidfd_open", None)
    if call is None:
        raise OSError(errno.ENOSYS, "pidfd_open is unavailable")
    call.argtypes = [ctypes.c_int, ctypes.c_uint]
    call.restype = ctypes.c_int
    descriptor = int(call(pid, 0))
    if descriptor < 0:
        code = ctypes.get_errno()
        if code == errno.ESRCH:
            raise ProcessLookupError(code, os.strerror(code))
        raise OSError(code, os.strerror(code))
    return descriptor


def pidfd_send_signal(descriptor: int, sig: int) -> None:
    """Send ``sig`` to ``descriptor``, falling back to libc when omitted by Python."""
    native = getattr(signal, "pidfd_send_signal", None)
    if native is not None:
        native(descriptor, sig)
        return
    call = getattr(ctypes.CDLL(None, use_errno=True), "pidfd_send_signal", None)
    if call is None:
        raise OSError(errno.ENOSYS, "pidfd_send_signal is unavailable")
    call.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint]
    call.restype = ctypes.c_int
    if call(descriptor, sig, None, 0) != 0:
        code = ctypes.get_errno()
        if code == errno.ESRCH:
            raise ProcessLookupError(code, os.strerror(code))
        raise OSError(code, os.strerror(code))


def enable_child_subreaper() -> None:
    """Adopt orphaned tools even when they detach into a new session (Linux)."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "cannot enable child subreaper")


def _descendants(parent: int) -> list[int]:
    children: dict[int, list[int]] = {}
    for directory in Path("/proc").iterdir():
        if not directory.name.isdecimal():
            continue
        try:
            stat = (directory / "stat").read_text()
        except (FileNotFoundError, ProcessLookupError):
            continue
        fields = stat[stat.rindex(")") + 2 :].split()
        if fields[0] != "Z":
            children.setdefault(int(fields[1]), []).append(int(directory.name))
    found = children.get(parent, []).copy()
    for pid in found:
        found.extend(children.get(pid, []))
    return found


def terminate_descendants(grace: float) -> list[int]:
    """Stop/reap adopted tools after the CLI has been reaped by its Popen owner."""
    found: set[int] = set()
    deadline = time.monotonic() + grace
    while True:
        try:
            while os.waitpid(-1, os.WNOHANG)[0]:
                pass
        except ChildProcessError:
            pass
        identities = [
            identity
            for pid in _descendants(os.getpid())
            if (identity := process_identity(pid)) is not None
        ]
        if not identities:
            return sorted(found)
        now = time.monotonic()
        if now >= deadline + grace:
            raise CommandError("detached descendants survived SIGKILL")
        for identity in identities:
            pid = int(identity["pid"])
            found.add(pid)
            if process_identity(pid) == identity:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL if now >= deadline else signal.SIGTERM)
        time.sleep(0.05)


def run(
    cmd: Sequence[str],
    *,
    cwd: Path,
    ok_codes: tuple[int, ...] = (0,),
    env: Mapping[str, str] | None = None,
) -> str:
    """Run a short-lived ``cmd`` (gh/git) and return stdout; raise
    :class:`CommandError` on any failure.

    ``ok_codes`` lists exit statuses that are not failures (``git grep`` uses 1
    for "no match"). Long-running commands use :func:`run_process_group`.
    """
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=cwd,
            text=True,
            capture_output=True,
            check=False,
            env=None if env is None else dict(env),
        )
    except FileNotFoundError as exc:
        raise CommandError(f"{cmd[0]}: command not found") from exc
    if proc.returncode not in ok_codes:
        raise CommandError(
            f"{shlex.join(cmd)} exited {proc.returncode}: {proc.stderr.strip()}"
        )
    return proc.stdout


def _live_group_members(pgid: int, proc_root: Path = Path("/proc")) -> list[int]:
    """PIDs of non-zombie processes in process group ``pgid`` (Linux ``/proc``)."""
    members: list[int] = []
    # glob("[0-9]*/stat") calls exists() on each stat file *before* yielding it;
    # a process exiting during that probe can raise ESRCH outside our read guard.
    for process_dir in proc_root.iterdir():
        if not process_dir.name.isdigit():
            continue
        stat_file = process_dir / "stat"
        try:
            stat = stat_file.read_text(encoding="utf-8", errors="replace")
        except (FileNotFoundError, ProcessLookupError):
            continue  # exited while scanning
        # Fields after "(comm)": state ppid pgrp ...; comm itself may contain ")".
        fields = stat[stat.rindex(")") + 2 :].split()
        if int(fields[2]) == pgid and fields[0] != "Z":
            members.append(int(stat_file.parent.name))
    return members


def _wait_group_gone(
    proc: subprocess.Popen[str] | subprocess.Popen[bytes] | None,
    pgid: int,
    seconds: float,
) -> bool:
    deadline = time.monotonic() + seconds
    while True:
        if proc is not None:
            proc.poll()  # reap the leader so it does not linger as a zombie
        if not _live_group_members(pgid):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)


def _terminate_group(
    proc: subprocess.Popen[str] | subprocess.Popen[bytes] | None,
    pgid: int,
    grace: float,
) -> list[int]:
    """Stop every process in ``pgid`` (TERM, then KILL), reap the leader, and return
    the PIDs that were still alive. Raises if anything survives SIGKILL."""
    alive = _live_group_members(pgid)
    if alive:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pgid, signal.SIGTERM)
        if not _wait_group_gone(proc, pgid, grace):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pgid, signal.SIGKILL)
            if not _wait_group_gone(proc, pgid, grace):
                raise CommandError(
                    f"process group {pgid} survived SIGKILL: {_live_group_members(pgid)}"
                )
    if proc is not None:
        proc.wait()
    return alive


def run_process_group(
    cmd: Sequence[str],
    *,
    cwd: Path,
    timeout: float | None,
    env: Mapping[str, str] | None = None,
    term_grace: float = DEFAULT_TERM_GRACE_SECONDS,
    stdout_file: TextIO | None = None,
    stdin_file: TextIO | None = None,
    cancel: Event | None = None,
    reap_descendants: bool = False,
    pass_fds: tuple[int, ...] = (),
    launch_context: Callable[[], AbstractContextManager[None]] = nullcontext,
) -> str:
    """Run ``cmd`` in its own process group and return stdout.

    Agent CLIs spawn descendants (``research_run.sh`` -> claude/codex -> tools);
    killing only the direct child on timeout would leave them running. On timeout,
    error or exit, the whole group is terminated (SIGTERM, then SIGKILL after
    ``term_grace`` seconds) and reaped.
    If ``stdout_file`` is supplied, stream directly to that caller-owned file
    and return an empty string; partial output survives errors and timeouts.
    ``stdin_file`` provides caller-owned input without a large argv or pipe write.
    A supplied ``cancel`` event also interrupts communication and reaps the group.
    A dedicated job process can become a subreaper and also clean up detached children
    before waiting for inherited output pipes to close.
    Use ``pass_fds`` for descriptors the immediate child must retain across exec.
    ``launch_context`` covers Popen and releases its locks before waiting for the child.
    """
    if cancel is not None and cancel.is_set():
        raise ProcessCancelled("process cancelled before launch")
    if reap_descendants:
        enable_child_subreaper()
    with launch_context():
        try:
            proc = subprocess.Popen(
                list(cmd),
                cwd=cwd,
                text=True,
                stdin=stdin_file,
                stdout=subprocess.PIPE if stdout_file is None else stdout_file,
                stderr=subprocess.PIPE,
                start_new_session=True,
                env=None if env is None else dict(env),
                pass_fds=pass_fds,
            )
        except FileNotFoundError as exc:
            raise CommandError(f"{cmd[0]}: command not found") from exc
    pgid = proc.pid  # session leader: its pid is the process group id

    def cleanup() -> list[int]:
        killed = _terminate_group(proc, pgid, term_grace)
        if reap_descendants:
            killed.extend(terminate_descendants(term_grace))
        return killed

    deadline = None if timeout is None else time.monotonic() + timeout
    try:
        if cancel is None:
            stdout, stderr = proc.communicate(timeout=timeout)
        else:
            while True:
                if cancel.is_set():
                    raise ProcessCancelled("process cancelled")
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    assert timeout is not None
                    raise subprocess.TimeoutExpired(cmd, timeout)
                try:
                    stdout, stderr = proc.communicate(
                        timeout=0.1 if remaining is None else min(0.1, remaining)
                    )
                    break
                except subprocess.TimeoutExpired:
                    continue
    except subprocess.TimeoutExpired as exc:
        killed = cleanup()
        proc.communicate()
        raise CommandError(
            f"{shlex.join(cmd)} timed out after {timeout}s (killed {killed})"
        ) from exc
    except BaseException:
        cleanup()
        raise
    leftover = cleanup()
    if leftover:
        LOG.warning("killed processes left behind by %s: %s", cmd[0], leftover)
    if proc.returncode != 0:
        raise CommandError(
            f"{shlex.join(cmd)} exited {proc.returncode}: {stderr.strip()}"
        )
    return stdout or ""
