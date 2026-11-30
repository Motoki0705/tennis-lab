"""Coordinate checkout replacement with job lifetimes and dispatcher controls."""

from __future__ import annotations

import argparse
import atexit
import fcntl
import importlib
import json
import os
import re
import stat
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, NoReturn

from lib.git_environment import git_environment
from runtime.context import RuntimeContextError, code_root, current, launcher_active

CHECKOUT_ROOT_ENV = "TENNIS_LAB_CHECKOUT_ROOT"
CHECKOUT_FD_ENV = "TENNIS_LAB_CHECKOUT_FD"
_cli_lock: ExitStack | None = None
_cli_context: tuple[Path, int, str] | None = None
_cli_inherited = False
_registry_context: ContextVar[tuple[Path, int, str] | None] = ContextVar(
    "checkout_registry", default=None
)
_CAP_FD = "TENNIS_LAB_CHECKOUT_PARENT_FD"
_CAP_DIRECTORY = "TENNIS_LAB_CHECKOUT_PARENT_DIRECTORY"
_registry_stacks: dict[int, ExitStack] = {}


@dataclass(slots=True)
class LockRecord:
    """One acquisition of a checkout lock file, in CLOCK_MONOTONIC seconds."""

    name: str
    exclusive: bool
    wait: float
    acquired: float
    released: float | None = None


_lock_records: list[LockRecord] | None = None


def record_locks(enabled: bool) -> None:
    """Start (keeping earlier records) or stop and drop lock recording."""
    global _lock_records
    if not enabled:
        _lock_records = None
    elif _lock_records is None:
        _lock_records = []


def lock_records() -> list[LockRecord]:
    return list(_lock_records or ())


class CheckoutRefused(SystemExit):
    """Stop the CLI while retaining the reason for durable waiters."""

    def __init__(self, reason: str) -> None:
        super().__init__(75)
        self.reason = reason


def _release_cli_lock() -> None:
    global _cli_lock, _cli_context, _cli_inherited
    if _cli_lock is not None:
        _cli_lock.close()
        _cli_lock = None
        _cli_context = None
        _cli_inherited = False


def _source_git_directory(
    root: Path, *, include_worktrees: bool = False
) -> Path | None:
    """Locate the bootstrap's Git metadata without invoking caller-supplied tools."""
    marker = root / ".git"
    if marker.is_dir():
        directory = marker.resolve()
    else:
        location = marker.read_text(encoding="utf-8").strip()
        prefix = "gitdir: "
        if (
            not location.startswith(prefix)
            or "\n" in location
            or not location[len(prefix) :]
        ):
            raise ValueError("invalid source checkout gitfile")
        directory = (root / location[len(prefix) :]).resolve()
    if not (directory / "HEAD").is_file():
        raise ValueError("source checkout Git directory has no HEAD")
    common = directory / "commondir"
    if common.exists():
        location = common.read_text(encoding="utf-8").strip()
        if not location or "\n" in location:
            raise ValueError("invalid source checkout commondir")
        shared = (directory / location).resolve()
        if not (shared / "objects").is_dir():
            raise ValueError("source checkout commondir is not a Git directory")
        if shared != directory:
            return shared if include_worktrees else None
    return directory


def _descriptor_mode(directory: Path, descriptor: int) -> str:
    actual = os.fstat(descriptor)
    expected = (directory / "ops-code.lock").stat()
    if not stat.S_ISREG(actual.st_mode) or (actual.st_dev, actual.st_ino) != (
        expected.st_dev,
        expected.st_ino,
    ):
        raise ValueError("not the inherited checkout lock descriptor")
    for line in Path(f"/proc/self/fdinfo/{descriptor}").read_text().splitlines():
        fields = line.split()
        if (
            len(fields) >= 6
            and fields[0] == "lock:"
            and fields[2:4] == ["FLOCK", "ADVISORY"]
            and fields[4] in {"READ", "WRITE"}
        ):
            return fields[4].lower()
    raise ValueError("inherited descriptor does not hold a checkout flock")


def checkout_subprocess_options(
    *, directory: Path | None = None, descriptor: int | None = None
) -> dict[str, Any]:
    """Explicit synchronous lifecycle calls alone inherit the parent's lock."""
    context = _registry_context.get() or _cli_context
    if descriptor is not None:
        if directory is None:
            raise ValueError("checkout descriptor needs its Git directory")
        context = (directory, descriptor, _descriptor_mode(directory, descriptor))
    if context is None:
        return {}
    common, fd, _ = context
    return {
        "pass_fds": (fd,),
        "env": {**os.environ, _CAP_FD: str(fd), _CAP_DIRECTORY: str(common)},
    }


@contextmanager
def registry_checkout_lock(*, blocking: bool = True) -> Iterator[bool]:
    """Protect mutable checkout code before registry access during migration."""
    if launcher_active():
        current()
        yield True
        return
    directory = _source_git_directory(code_root(), include_worktrees=True)
    assert directory is not None
    existing = _registry_context.get() or _cli_context
    if existing is not None and existing[0] == directory:
        token = _registry_context.set(existing)
        try:
            yield True
        finally:
            _registry_context.reset(token)
        return
    with ExitStack() as stack:
        descriptor = stack.enter_context(
            _file_lock(directory / "ops-code.lock", blocking=False)
        )
        if descriptor is None:
            if not blocking:
                yield False
                return
            print(
                "checkout registry waiting for git-sync before registry acquisition",
                file=sys.stderr,
                flush=True,
            )
            descriptor = stack.enter_context(_file_lock(directory / "ops-code.lock"))
        assert descriptor is not None
        _registry_stacks[descriptor] = stack
        token = _registry_context.set((directory, descriptor, "read"))
        try:
            yield True
        finally:
            _registry_context.reset(token)
            _registry_stacks.pop(descriptor, None)


def source_checkout_barrier() -> Path:
    directory = _source_git_directory(code_root(), include_worktrees=True)
    assert directory is not None
    return directory / "ops-code.blocked"


def _refuse_cli(exc: Exception) -> NoReturn:
    print(
        f"checkout CLI refused: {exc}; inspect spin ops status git-sync",
        file=sys.stderr,
    )
    raise CheckoutRefused(str(exc)) from exc


def interactive_checkout_is_pinned() -> bool:
    return _cli_context is not None


def guard_interactive_cli(
    *, allow_exclusive: bool = False, recovery_owner: bool = False
) -> None:
    """Pin this module's main checkout before importing operational code.

    Linked worktrees use their own source and do not hold the main checkout.
    The descriptor is process-local: neither exec nor fork may extend its life.
    """
    global _cli_lock, _cli_context, _cli_inherited
    if _cli_lock is not None:
        return
    root = code_root()
    try:
        directory = _source_git_directory(root)
        inherited_fd = os.environ.pop(_CAP_FD, None)
        inherited_directory = os.environ.pop(_CAP_DIRECTORY, None)
        mode = "read"
        descriptor: int | None
        with ExitStack() as stack:
            if inherited_fd is not None or inherited_directory is not None:
                common = _source_git_directory(root, include_worktrees=True)
                if (
                    inherited_fd is None
                    or inherited_directory is None
                    or common != Path(inherited_directory)
                ):
                    raise ValueError(
                        "inherited checkout context belongs to another repository"
                    )
                descriptor = int(inherited_fd)
                mode = _descriptor_mode(common, descriptor)
                if mode == "write" and not allow_exclusive:
                    raise ValueError(
                        "exclusive checkout context is only for maintenance status/stop"
                    )
                directory = common
                stack.callback(os.close, descriptor)
            else:
                if directory is None:
                    return
                path = directory / "ops-code.lock"
                descriptor = stack.enter_context(_file_lock(path, blocking=False))
                if descriptor is None:
                    print(
                        "checkout CLI waiting for git-sync to release the checkout lock",
                        file=sys.stderr,
                        flush=True,
                    )
                    descriptor = stack.enter_context(_file_lock(path))
            assert directory is not None
            if (
                mode != "write"
                and not recovery_owner
                and (directory / "ops-code.blocked").exists()
            ):
                raise ValueError("checkout recovery pending")
            assert descriptor is not None
            os.set_inheritable(descriptor, False)
            _cli_lock = stack.pop_all()
            _cli_context = (directory, descriptor, mode)
            _cli_inherited = inherited_fd is not None
    except (OSError, ValueError, OverflowError) as exc:
        _refuse_cli(exc)


def _source_head(root: Path) -> str:
    try:
        head = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--verify", "HEAD^{commit}"],
            text=True,
            stderr=subprocess.PIPE,
            env=git_environment(),
            timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        _refuse_cli(ValueError(f"cannot verify checkout HEAD for wait: {exc}"))
    if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", head):
        _refuse_cli(ValueError("invalid checkout HEAD for wait"))
    return head


@contextmanager
def checkout_wait() -> Iterator[None]:
    """Unpin an interactive CLI only around a wait that uses no checkout code."""
    context = _cli_context
    if context is None or _cli_inherited:
        yield
        return
    if _registry_context.get() is not None:
        raise RuntimeError("checkout wait cannot release a registry transaction lock")

    root = code_root()
    before = _source_head(root)
    _release_cli_lock()
    try:
        yield
    finally:
        guard_interactive_cli()
        if _cli_context is None or _cli_context[0] != context[0]:
            _refuse_cli(
                ValueError(
                    "source Git directory changed during wait; restart the command"
                )
            )
        after = _source_head(root)
        if after != before:
            _refuse_cli(
                ValueError(
                    f"checkout HEAD changed during wait ({before} -> {after}); restart the command"
                )
            )


def _untimed(_name: str) -> AbstractContextManager[None]:
    return nullcontext()


def _command_index(arguments: list[str], root_options: tuple[str, ...]) -> int | None:
    """Position of the operation name, skipping root options and their values."""
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument == "--":
            return None
        if argument == "-" or not argument.startswith("-"):
            return index
        # A root option (or argparse's abbreviation of one) takes the next value.
        takes_value = "=" not in argument and any(
            option.startswith(argument) for option in root_options
        )
        index += 2 if takes_value else 1
    return None


def run_cli(
    module: str,
    *,
    root_options: tuple[str, ...] = (),
    finite_commands: tuple[str, ...] = (),
    maintenance_commands: tuple[str, ...] = (),
    passthrough_commands: tuple[str, ...] = (),
    release_before_main: bool = False,
    metrics: str | None = None,
    metrics_env: str | None = None,
    started: tuple[int, float] | None = None,
) -> None:
    """Thin entries load all operational implementation only after the guard.

    An entry that can measure itself passes the ``metrics`` module, the
    ``metrics_env`` variable that enables it and ``started``, its first
    statement's (CLOCK_MONOTONIC ns, thread CPU seconds). Only when that
    variable is set does this read a clock or record a lock; the module is
    then imported once the guard holds the lock (or, for a launcher start,
    once the runtime is validated), ``begin(started, marks)`` gets the end of
    each phase so far, and the implementation is imported and run through its
    ``run_on_own_stack``.

    Arguments after a passthrough command belong to the CLI it forwards to, so
    only the root options before it are parsed here.
    """
    if len({metrics is None, metrics_env is None, started is None}) != 1:
        raise ValueError("run_cli takes metrics, metrics_env and started together")
    measured = metrics_env is not None and bool(os.environ.get(metrics_env))
    if measured:
        entered = time.monotonic_ns(), time.thread_time()
        record_locks(True)
    if launcher_active():
        _validate_runtime()
        if measured:
            assert metrics is not None
            validated = time.monotonic_ns(), time.thread_time()
            recorder = importlib.import_module(metrics)
            recorder.begin(
                started,
                (("entry_import", *entered), ("runtime_validate", *validated)),
            )
            raise SystemExit(
                recorder.run_on_own_stack(_load_and_run, module, recorder.phase, False)
            )
        raise SystemExit(importlib.import_module(module).main())
    parser = argparse.ArgumentParser(add_help=False)
    for option in root_options:
        parser.add_argument(option)
    arguments = sys.argv[1:]
    index = _command_index(arguments, root_options)
    if index is not None and arguments[index] in passthrough_commands:
        parser.parse_known_args(arguments[:index])
        command = arguments[index]
    else:
        _, remaining = parser.parse_known_args(arguments)
        command = remaining[0] if remaining else ""
    guard_interactive_cli(
        allow_exclusive=command in maintenance_commands,
        recovery_owner=release_before_main,
    )
    if command in finite_commands:
        require_checkout_job()
    if measured:
        assert metrics is not None
        guarded = time.monotonic_ns(), time.thread_time()
        recorder = importlib.import_module(metrics)
        recorder.begin(
            started, (("entry_import", *entered), ("checkout_guard", *guarded))
        )
        # The recorder's frames must not move CPython's frame-stack chunk
        # boundaries under the command (see the recorder's run_on_own_stack).
        raise SystemExit(
            recorder.run_on_own_stack(
                _load_and_run, module, recorder.phase, release_before_main
            )
        )
    # Unmeasured commands run directly from this frame, with no extra frame.
    with _untimed("implementation_import"):
        implementation = importlib.import_module(module)
    if release_before_main:
        _release_cli_lock()
    raise SystemExit(implementation.main())


def _load_and_run(
    module: str,
    phase: Callable[[str], AbstractContextManager[None]],
    release_before_main: bool,
) -> Any:
    with phase("implementation_import"):
        implementation = importlib.import_module(module)
    if release_before_main:
        _release_cli_lock()
    return implementation.main()


def _process_command(root: Path, pid: int) -> tuple[str, list[str]]:
    process = Path(f"/proc/{pid}")
    arguments = (process / "cmdline").read_bytes().decode(errors="replace").split("\0")
    for index, argument in enumerate(arguments[1:], start=1):
        if argument == "-m":
            module = arguments[index + 1]
            if re.fullmatch(r"[\w.]+", module):
                return f"python -m {module}", arguments[index + 2 :]
            break
        if argument == "-c":
            break
        if argument.endswith((".py", ".sh")):
            path = Path(argument)
            if not path.is_absolute():
                path = (process / "cwd").resolve() / path
            if path.is_relative_to(root / ".agents/ops"):
                return str(path.relative_to(root / ".agents/ops")), arguments[
                    index + 1 :
                ]
        if argument and not argument.startswith("-"):
            break
    return Path(arguments[0]).name or "unavailable", []


def _parent_issue(entry: str, arguments: list[str]) -> int | None:
    # Only the numeric issue identifier from known entry options is reportable.
    if entry in {"python -m parent", "python -m parent.cli"}:
        option = "--parent"
        pattern = r"(?:#?|https://github\.com/[\w.-]+/[\w.-]+/issues/)([1-9][0-9]{0,9})"
    elif entry == "review/merge_gate.py":
        option = "--state"
        pattern = (
            r"(?:.*/)?progressions/parent-([1-9][0-9]{0,9})-[0-9a-f]{32}/state\.json"
        )
    else:
        return None
    for argument, following in reversed(list(pairwise(arguments))):
        flag, separator, value = argument.partition("=")
        if flag == option:
            match = re.fullmatch(pattern, value if separator else following)
            return int(match[1]) if match else None
    return None


def checkout_lock_holders(root: Path) -> list[dict[str, Any]]:
    """Read the kernel's live flock owners; no PID files survive a crash."""
    lock = (common_directory(root) / "ops-code.lock").stat()
    identity = (os.major(lock.st_dev), os.minor(lock.st_dev), lock.st_ino)
    holders = []
    for row in Path("/proc/locks").read_text().splitlines():
        fields = row.split()
        if len(fields) < 6 or fields[1] != "FLOCK":
            continue
        device, minor, inode = fields[5].split(":")
        if (int(device, 16), int(minor, 16), int(inode)) != identity:
            continue
        pid = int(fields[4])
        holder: dict[str, Any] = {"pid": pid, "mode": fields[3].lower()}
        if pid < 0:
            holder["entry"] = "inherited lock; original owner exited"
            holders.append(holder)
            continue
        try:
            entry, arguments = _process_command(root, pid)
            holder["entry"] = entry
            if (parent := _parent_issue(entry, arguments)) is not None:
                holder["parent_issue"] = parent
        except FileNotFoundError:
            # The lock can disappear between the kernel snapshot and /proc read.
            continue
        except OSError as exc:
            holder.update(entry="unavailable", inspection_error=str(exc))
        holders.append(holder)
    return sorted(holders, key=lambda holder: holder["pid"])


def _validate_runtime() -> None:
    try:
        current()
    except RuntimeContextError as exc:
        print(
            json.dumps({"error": "runtime_context_invalid", "code": exc.code, "detail": str(exc)}),
            file=sys.stderr,
        )
        raise SystemExit(78) from exc


def required_job_repo() -> Path:
    """Repository of a finite job admitted by either launch mechanism."""
    if launcher_active():
        return current().repo_root
    return Path(os.environ[CHECKOUT_ROOT_ENV])


def require_checkout_job() -> None:
    """Require a fixed runtime or the legacy launcher's real checkout lock FD."""
    if launcher_active():
        _validate_runtime()
        return
    try:
        root = required_job_repo()
        descriptor = int(os.environ[CHECKOUT_FD_ENV])
        if not root.is_absolute():
            raise ValueError("checkout root must be absolute")
        actual = os.fstat(descriptor)
        expected = (common_directory(root) / "ops-code.lock").stat()
        if not stat.S_ISREG(actual.st_mode) or (actual.st_dev, actual.st_ino) != (
            expected.st_dev,
            expected.st_ino,
        ):
            raise ValueError("not the checkout lock descriptor")
        fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
        if checkout_barrier(root).exists():
            raise ValueError("checkout recovery pending")
    except (KeyError, ValueError, OSError, OverflowError) as exc:
        print(
            f"checkout job refused: {exc}; use checkout_job.py --repo <main> -- <command...>",
            file=sys.stderr,
        )
        raise SystemExit(75) from exc


def state_root() -> Path:
    base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    if not base.is_absolute():
        raise ValueError("XDG_STATE_HOME must be absolute")
    return base / "tennis-lab-agents"


class CheckoutUnavailable(ValueError):
    """Git could not identify a checkout's common directory."""


def common_directory(root: Path) -> Path:
    try:
        common = subprocess.check_output(
            [
                "git",
                "-C",
                str(root),
                "rev-parse",
                "--path-format=absolute",
                "--git-common-dir",
            ],
            text=True,
            stderr=subprocess.PIPE,
            env=git_environment(),
        ).strip()
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise CheckoutUnavailable("Git could not locate the checkout") from exc
    return Path(common)


def checkout_barrier(root: Path) -> Path:
    return common_directory(root) / "ops-code.blocked"


@contextmanager
def checkout_lock(
    root: Path,
    *,
    name: str = "ops-code",
    exclusive: bool = False,
    blocking: bool = True,
) -> Iterator[int | None]:
    """Never unlink these files: all checkouts must refer to the same inode."""
    with _file_lock(
        common_directory(root) / f"{name}.lock",
        exclusive=exclusive,
        blocking=blocking,
    ) as descriptor:
        yield descriptor


@contextmanager
def _file_lock(
    path: Path,
    *,
    exclusive: bool = False,
    blocking: bool = True,
) -> Iterator[int | None]:
    with path.open("a", encoding="utf-8") as stream:
        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        # Without recording no clock is read.
        records = _lock_records
        started = time.monotonic() if records is not None else 0.0
        try:
            fcntl.flock(stream, mode | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield None
        else:
            if records is None:
                yield stream.fileno()
                return
            now = time.monotonic()
            record = LockRecord(path.name, exclusive, now - started, now)
            records.append(record)
            try:
                yield stream.fileno()
            finally:
                record.released = time.monotonic()


def _release_forked_locks() -> None:
    _release_cli_lock()
    for stack in list(_registry_stacks.values()):
        stack.close()
    _registry_stacks.clear()
    _registry_context.set(None)


os.register_at_fork(after_in_child=_release_forked_locks)
atexit.register(_release_cli_lock)
