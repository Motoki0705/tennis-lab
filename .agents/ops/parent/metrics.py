"""Opt-in, private command timings; no request bodies or identities are logged.

Schema 2 keeps every v1 field and adds, only while ``PARENT_METRICS_FILE`` is
set, the process timeline from launch (T0-T3), registry I/O (T4), per-lock
waits and holds (T5), GitHub requests by endpoint template (T6), child
processes by program (T7), state-file reads (T8) and resource usage (T9).
Components are exclusive: a nested section's time is charged to it alone.
Field definitions are in the parent README.
"""

from __future__ import annotations

import builtins
import fcntl
import json
import os
import re
import resource
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 2
LAUNCH_ENV = "TL_RUNTIME_LAUNCH_NS"
LARGE_READ_BYTES = 256 * 1024
_current: dict[str, Any] | None = None
_process: _Process | None = None
_GITHUB_WORDS = frozenset(
    [
        "actions",
        "artifacts",
        "assignees",
        "attempts",
        "blocked_by",
        "branches",
        "check-runs",
        "check-suites",
        "comments",
        "commits",
        "compare",
        "contents",
        "dependencies",
        "dispatches",
        "events",
        "files",
        "git",
        "graphql",
        "heads",
        "issues",
        "jobs",
        "labels",
        "logs",
        "merge",
        "members",
        "parent",
        "pulls",
        "rate_limit",
        "reactions",
        "refs",
        "releases",
        "repos",
        "requested_reviewers",
        "reviews",
        "runs",
        "search",
        "status",
        "statuses",
        "sub_issue",
        "sub_issues",
        "tags",
        "timeline",
        "user",
        "users",
        "variables",
        "workflows",
        "zip",
    ]
)
_GIT_WORDS = frozenset(
    [
        "add",
        "archive",
        "branch",
        "cat-file",
        "check-ref-format",
        "checkout",
        "clone",
        "commit",
        "commit-tree",
        "config",
        "diff",
        "diff-tree",
        "fetch",
        "for-each-ref",
        "hash-object",
        "init",
        "log",
        "ls-files",
        "ls-remote",
        "ls-tree",
        "merge",
        "merge-base",
        "merge-tree",
        "push",
        "read-tree",
        "remote",
        "reset",
        "rev-list",
        "rev-parse",
        "show",
        "show-ref",
        "status",
        "switch",
        "symbolic-ref",
        "update-ref",
        "worktree",
        "write-tree",
    ]
)
_GIT_VALUE_OPTIONS = frozenset({"-C", "-c", "--git-dir", "--work-tree"})
_PROGRAM = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,39}")


class _Section:
    """Exclusive wall/CPU time of one component on the main thread."""

    __slots__ = ("process", "name", "wall", "cpu", "child_wall", "child_cpu")

    def __init__(self, process: _Process, name: str) -> None:
        self.process = process
        self.name = name

    def __enter__(self) -> _Section:
        self.child_wall = self.child_cpu = 0.0
        self.process.stack.append(self)
        self.wall = time.perf_counter()
        self.cpu = time.thread_time()
        return self

    def __exit__(self, *_: object) -> None:
        cpu = time.thread_time() - self.cpu
        wall = time.perf_counter() - self.wall
        stack = self.process.stack
        if stack and stack[-1] is self:
            stack.pop()
        else:
            stack.remove(self)
        if stack:
            stack[-1].child_wall += wall
            stack[-1].child_cpu += cpu
        self.process.add(self.name, wall - self.child_wall, cpu - self.child_cpu)


class _Disabled:
    __slots__ = ()

    def __enter__(self) -> _Disabled:
        return self

    def __exit__(self, *_: object) -> None:
        return None


_DISABLED = _Disabled()


class _Process:
    """Per-process accumulators, started before implementation imports."""

    def __init__(self, started_ns: int, started_cpu: float | None) -> None:
        self.entry = started_cpu is not None
        self.started_ns = started_ns
        self.thread = threading.get_ident()
        # The main thread's CPU before the entry ran is interpreter startup.
        self.startup_cpu = started_cpu
        self.launch_seconds, self.launch_source = (
            _launch_seconds(started_ns) if self.entry else (None, None)
        )
        self.psi_start = _psi()
        self.stack: list[_Section] = []
        self.components: dict[str, dict[str, Any]] = {}
        self.phases: dict[str, dict[str, float]] = {}
        self.locks: dict[str, dict[str, Any]] = {}
        self.open_holds: dict[int, tuple[str, float]] = {}
        self.file_locks: dict[int, tuple[str, int | None]] = {}
        self.github: dict[str, dict[str, Any]] = {}
        self.subprocesses: dict[str, dict[str, Any]] = {}
        self.files: dict[str, dict[str, Any]] = {}
        self.import_depth = 0
        self.next_token = 0
        self.unattached = {"lib.checkout_lock", "lib.state_files"}

    def add(self, name: str, wall: float, cpu: float, count: int = 1) -> None:
        entry = self.components.get(name)
        if entry is None:
            entry = self.components[name] = {
                "count": 0,
                "wall_seconds": 0.0,
                "cpu_seconds": 0.0,
            }
        entry["count"] += count
        entry["wall_seconds"] += wall
        entry["cpu_seconds"] += cpu

    def lock_entry(self, kind: str) -> dict[str, Any]:
        entry = self.locks.get(kind)
        if entry is None:
            entry = self.locks[kind] = {
                "acquisitions": 0,
                "wait_seconds": 0.0,
                "max_wait_seconds": 0.0,
                "hold_seconds": 0.0,
                "max_hold_seconds": 0.0,
                "held_at_exit": 0,
            }
        return entry

    def acquired(self, kind: str, wait: float) -> int:
        entry = self.lock_entry(kind)
        entry["acquisitions"] += 1
        entry["wait_seconds"] += wait
        entry["max_wait_seconds"] = max(entry["max_wait_seconds"], wait)
        self.next_token += 1
        self.open_holds[self.next_token] = (kind, time.monotonic())
        return self.next_token

    def released(self, token: int, *, at_exit: bool = False) -> None:
        hold = self.open_holds.pop(token, None)
        if hold is None:
            return
        kind, started = hold
        seconds = time.monotonic() - started
        entry = self.locks[kind]
        entry["hold_seconds"] += seconds
        entry["max_hold_seconds"] = max(entry["max_hold_seconds"], seconds)
        if at_exit:
            entry["held_at_exit"] += 1


def _launch_seconds(started_ns: int) -> tuple[float | None, str | None]:
    """T0: launcher (or kernel process start) to the entry's first statement."""
    value = os.environ.get(LAUNCH_ENV)
    if value is not None:
        if not value.isdigit():
            raise ValueError(f"{LAUNCH_ENV} must be CLOCK_MONOTONIC nanoseconds")
        launched = int(value)
        if launched > started_ns:
            raise ValueError(f"{LAUNCH_ENV} is later than the Python entry")
        return (started_ns - launched) / 1e9, "tl_runtime"
    try:
        stat = Path("/proc/self/stat").read_text()
        # Field 22 counts clock ticks from boot; comm may contain spaces.
        ticks = int(stat.rpartition(")")[2].split()[19])
        booted = time.clock_gettime(time.CLOCK_BOOTTIME)
    except (OSError, ValueError, IndexError):
        return None, None
    since_entry = (time.monotonic_ns() - started_ns) / 1e9
    seconds = booted - since_entry - ticks / os.sysconf("SC_CLK_TCK")
    return max(0.0, seconds), "proc_stat"


def _psi() -> dict[str, float] | None:
    try:
        lines = Path("/proc/pressure/cpu").read_text().splitlines()
    except OSError:
        return None
    values: dict[str, float] = {}
    for line in lines:
        kind, *fields = line.split()
        for field in fields:
            key, _, number = field.partition("=")
            if key in {"avg10", "avg60", "total"}:
                values[f"{kind}_{key}"] = float(number)
    return values


def _usage(who: int) -> dict[str, float]:
    usage = resource.getrusage(who)
    return {
        "user_seconds": usage.ru_utime,
        "system_seconds": usage.ru_stime,
        "max_rss_kib": usage.ru_maxrss,
        "voluntary_switches": usage.ru_nvcsw,
        "involuntary_switches": usage.ru_nivcsw,
        "minor_faults": usage.ru_minflt,
        "major_faults": usage.ru_majflt,
        "block_input": usage.ru_inblock,
        "block_output": usage.ru_oublock,
    }


def _peak_rss_kib() -> int | None:
    """VmHWM of this program; ru_maxrss also keeps the pre-exec parent's peak."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def _children_cpu() -> float:
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def endpoint_template(method: str, url: str, api_url: str) -> str:
    """GitHub endpoint shape without repository, numbers, names or query."""
    if not url.startswith(api_url):
        return f"{method} download"
    path = url[len(api_url) :].partition("?")[0].split("/")
    if len(path) >= 3 and path[0] == "repos":
        path[1:3] = [":repo"]
    words = [
        word
        if word in _GITHUB_WORDS or word == ":repo"
        else ":n"
        if word.isdigit()
        else ":x"
        for word in path
    ]
    return f"{method} {'/'.join(words)}"


def program_name(args: Any) -> str:
    """Executable basename, plus the git subcommand or python module."""
    if isinstance(args, (str, bytes, os.PathLike)):
        argv = [os.fsdecode(args)]
    else:
        argv = [os.fsdecode(a) for a in args]
    name = Path(argv[0]).name if argv else ""
    if not _PROGRAM.fullmatch(name):
        return "other"
    rest = iter(argv[1:])
    if name == "git":
        for argument in rest:
            if argument in _GIT_VALUE_OPTIONS:
                next(rest, None)
            elif not argument.startswith("-"):
                return f"git {argument if argument in _GIT_WORDS else ':x'}"
    elif name.startswith("python"):
        for argument in rest:
            if argument == "-m":
                module = next(rest, "")
                if re.fullmatch(r"[A-Za-z_][\w.]{0,60}", module):
                    return f"python -m {module}"
                break
            if not argument.startswith("-"):
                return f"python {Path(argument).name if _PROGRAM.fullmatch(Path(argument).name) else ':x'}"
    return name


def _file_kind(path: Path) -> str:
    if path.name == "registry.json":
        return "registry_index"
    if path.parent.name == "parents" and re.fullmatch(r"[0-9a-f]{64}\.json", path.name):
        return "registry_record"
    if path.name == "state.json" and path.parent.parent.name == "progressions":
        return "progression_state"
    suffix = path.suffix.lower()
    return f"other{suffix}" if re.fullmatch(r"(\.[a-z0-9]{1,8})?", suffix) else "other"


def _observe_read(path: Path, size: int, seconds: float) -> None:
    process = _process
    if process is None:
        return
    kind = _file_kind(path)
    entry = process.files.get(kind)
    if entry is None:
        entry = process.files[kind] = {
            "count": 0,
            "bytes": 0,
            "seconds": 0.0,
            "large_count": 0,
            "large_bytes": 0,
            "max_bytes": 0,
        }
    entry["count"] += 1
    entry["bytes"] += size
    entry["seconds"] += seconds
    entry["max_bytes"] = max(entry["max_bytes"], size)
    if size >= LARGE_READ_BYTES:
        entry["large_count"] += 1
        entry["large_bytes"] += size


class _TimedPopen(subprocess.Popen[Any]):
    """Count each child, its lifetime and the CPU it used once reaped."""

    def __init__(self, args: Any, *rest: Any, **options: Any) -> None:
        self._metrics_program = program_name(args)
        self._metrics_started = time.perf_counter()
        self._metrics_done = False
        with timed("subprocess.spawn"):
            super().__init__(args, *rest, **options)

    def _metrics_reaped(self, children_before: float) -> None:
        process = _process
        if self._metrics_done or self.returncode is None or process is None:
            return
        self._metrics_done = True
        entry = process.subprocesses.get(self._metrics_program)
        if entry is None:
            entry = process.subprocesses[self._metrics_program] = {
                "count": 0,
                "seconds": 0.0,
                "children_cpu_seconds": 0.0,
            }
        entry["count"] += 1
        entry["seconds"] += time.perf_counter() - self._metrics_started
        entry["children_cpu_seconds"] += _children_cpu() - children_before

    def wait(self, timeout: float | None = None) -> int:
        before = _children_cpu()
        with timed("subprocess.wait"):
            code = super().wait(timeout)
        self._metrics_reaped(before)
        return code

    def poll(self) -> int | None:
        before = _children_cpu()
        code = super().poll()
        self._metrics_reaped(before)
        return code


_original_import = builtins.__import__
_original_popen = subprocess.Popen


def _imported(name: str, fromlist: Any) -> bool:
    module = sys.modules.get(name)
    return module is not None and all(
        item == "*" or hasattr(module, item) for item in fromlist or ()
    )


def _timed_import(
    name: str,
    globals: Any = None,
    locals: Any = None,
    fromlist: Any = (),
    level: int = 0,
) -> Any:
    process = _process
    if (
        process is None
        or process.import_depth
        or threading.get_ident() != process.thread
        or (level == 0 and _imported(name, fromlist))
    ):
        return _original_import(name, globals, locals, fromlist, level)
    process.import_depth += 1
    try:
        with _Section(process, "import"):
            return _original_import(name, globals, locals, fromlist, level)
    finally:
        process.import_depth -= 1
        _attach(process)


def _enable(process: _Process) -> None:
    global _process
    _process = process
    builtins.__import__ = _timed_import
    subprocess.Popen = _TimedPopen  # type: ignore[misc]
    _attach(process)


def _attach(process: _Process) -> None:
    """Hook lib modules once the command loads them; never import them early.

    The checkout fixtures of the entry tests carry only the bootstrap modules.
    """
    if not process.unattached:
        return
    checkout = sys.modules.get("lib.checkout_lock")
    if "lib.checkout_lock" in process.unattached and checkout is not None:
        # The entry's run_cli already records its guard lock; keep that.
        checkout.record_locks(True)
        process.unattached.discard("lib.checkout_lock")
    files = sys.modules.get("lib.state_files")
    if "lib.state_files" in process.unattached and files is not None:
        files.observe_reads(_observe_read)
        process.unattached.discard("lib.state_files")


def _disable() -> None:
    global _process
    if (checkout := sys.modules.get("lib.checkout_lock")) is not None:
        checkout.record_locks(False)
    if (files := sys.modules.get("lib.state_files")) is not None:
        files.observe_reads(None)
    subprocess.Popen = _original_popen  # type: ignore[misc]
    builtins.__import__ = _original_import
    _process = None


def begin(
    started: tuple[int, float], marks: tuple[tuple[str, int, float], ...]
) -> None:
    """Start measuring from an entry's first statement; called by ``run_cli``.

    ``started`` is (CLOCK_MONOTONIC ns, main-thread CPU seconds) read before
    the entry imported anything but ``time``. Each mark is (phase, ns, CPU)
    at that phase's end, in order. ``run_cli`` imports this module and calls
    this only once its guard holds the checkout lock.
    """
    if not os.environ.get("PARENT_METRICS_FILE"):
        if (checkout := sys.modules.get("lib.checkout_lock")) is not None:
            checkout.record_locks(False)
        return
    if _process is not None:
        raise ValueError("parent metrics already started in this process")
    started_ns, started_cpu = started
    process = _Process(started_ns, started_cpu)
    previous = started
    for name, ns, cpu in (*marks, ("metrics_import", *_now())):
        process.phases[name] = {
            "wall_seconds": (ns - previous[0]) / 1e9,
            "cpu_seconds": cpu - previous[1],
        }
        previous = (ns, cpu)
    _enable(process)


def _now() -> tuple[int, float]:
    return time.monotonic_ns(), time.thread_time()


def timed(name: str) -> _Section | _Disabled:
    """Exclusive component section; a no-op unless metrics are enabled."""
    process = _process
    if process is None or threading.get_ident() != process.thread:
        return _DISABLED
    return _Section(process, name)


@contextmanager
def phase(name: str) -> Iterator[None]:
    """Inclusive top-level phase (T1-T3) of this process's timeline."""
    process = _process
    if process is None:
        yield
        return
    wall, cpu = time.perf_counter(), time.thread_time()
    try:
        yield
    finally:
        process.phases[name] = {
            "wall_seconds": time.perf_counter() - wall,
            "cpu_seconds": time.thread_time() - cpu,
        }


def count(field: str, value: float | int = 1) -> None:
    if _current is not None:
        _current[field] = _current.get(field, 0) + value


def _github_entry(process: _Process, key: str) -> dict[str, Any]:
    entry = process.github.get(key)
    if entry is None:
        entry = process.github[key] = {
            "requests": 0,
            "seconds": 0.0,
            "bytes": 0,
            "status": {},
            "rate_limited": 0,
            "rate_limit_wait_seconds": 0.0,
        }
    return entry


def github_exchange(
    method: str, url: str, api_url: str, status: int | None, seconds: float, size: int
) -> None:
    process = _process
    if process is None:
        return
    entry = _github_entry(process, endpoint_template(method, url, api_url))
    entry["requests"] += 1
    entry["seconds"] += seconds
    entry["bytes"] += size
    label = str(status) if status is not None else "none"
    entry["status"][label] = entry["status"].get(label, 0) + 1


def github_rate_limit(method: str, endpoint: str, wait_seconds: float) -> None:
    """A rate-limited response and the wait it announced, by endpoint shape."""
    count("github_rate_limited")
    process = _process
    if process is not None:
        entry = _github_entry(process, endpoint_template(method, endpoint, ""))
        entry["rate_limited"] += 1
        entry["rate_limit_wait_seconds"] += max(0.0, wait_seconds)


def flock(file: Any, operation: int, *, kind: str | None = None) -> None:
    started = time.monotonic()
    fcntl.flock(file, operation)
    waited = time.monotonic() - started
    if operation & fcntl.LOCK_EX:
        count("lock_wait_seconds", waited)
    process = _process
    if process is None:
        return
    key = id(file)
    known, token = process.file_locks.get(key, (kind or "unknown", None))
    if token is not None:
        process.released(token)
    if operation & fcntl.LOCK_UN:
        process.file_locks[key] = (known, None)
        return
    mode = "ex" if operation & fcntl.LOCK_EX else "sh"
    process.file_locks[key] = (known, process.acquired(f"{known}:{mode}", waited))


def closed(file: Any) -> None:
    """Closing the descriptor releases a flock that was never unlocked."""
    process = _process
    if process is not None:
        _, token = process.file_locks.pop(id(file), ("", None))
        if token is not None:
            process.released(token)


def _checkout_locks(process: _Process) -> None:
    """Fold the checkout lock records of lib.checkout_lock into ``locks``."""
    checkout = sys.modules.get("lib.checkout_lock")
    if checkout is None:
        return
    now = time.monotonic()
    for record in checkout.lock_records():
        kind = (
            f"{record.name.removesuffix('.lock')}:{'ex' if record.exclusive else 'sh'}"
        )
        entry = process.lock_entry(kind)
        hold = (
            record.released if record.released is not None else now
        ) - record.acquired
        entry["acquisitions"] += 1
        entry["wait_seconds"] += record.wait
        entry["max_wait_seconds"] = max(entry["max_wait_seconds"], record.wait)
        entry["hold_seconds"] += hold
        entry["max_hold_seconds"] = max(entry["max_hold_seconds"], hold)
        entry["held_at_exit"] += record.released is None


def _process_fields(process: _Process, command_cpu: float) -> dict[str, Any]:
    for token in list(process.open_holds):
        process.released(token, at_exit=True)
    _checkout_locks(process)
    now_ns = time.monotonic_ns()
    python_elapsed = (now_ns - process.started_ns) / 1e9
    own = _usage(resource.RUSAGE_SELF)
    measured = sum(c["cpu_seconds"] for c in process.components.values())
    total_cpu = own["user_seconds"] + own["system_seconds"]
    startup = process.startup_cpu
    return {
        "entry": process.entry,
        "launch_source": process.launch_source,
        "launch_seconds": process.launch_seconds,
        "python_elapsed_seconds": python_elapsed,
        "process_elapsed_seconds": (
            python_elapsed + process.launch_seconds
            if process.launch_seconds is not None
            else None
        ),
        "startup_cpu_seconds": startup,
        "command_cpu_seconds": command_cpu,
        "phases": process.phases,
        "components": process.components,
        "unattributed_cpu_seconds": total_cpu - measured - (startup or 0.0),
        "locks": process.locks,
        "github_endpoints": process.github,
        "subprocesses": process.subprocesses,
        "files": process.files,
        "resources": {
            "peak_rss_kib": _peak_rss_kib(),
            "self": own,
            "children": _usage(resource.RUSAGE_CHILDREN),
            "psi_cpu_start": process.psi_start,
            "psi_cpu_end": _psi(),
        },
    }


@contextmanager
def command(name: str, path: Path | None) -> Iterator[dict[str, Any]]:
    global _current, _process
    row: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "command": name,
        "started_at": time.time(),
        "lock_wait_seconds": 0.0,
        "github_seconds": 0.0,
        "github_requests": 0,
        "github_get_requests": 0,
        "github_get_200": 0,
        "github_get_304": 0,
        "github_get_without_etag": 0,
        "github_pages": 0,
        "github_rate_limited": 0,
        "github_retry_wait_seconds": 0.0,
        "cache_hits": 0,
        "conflicts": 0,
        "exit_code": None,
        "attempt": int(os.environ.get("PARENT_METRICS_ATTEMPT", "1")),
    }
    if row["attempt"] < 1:
        raise ValueError("PARENT_METRICS_ATTEMPT must be positive")
    row["retry_count"] = row["attempt"] - 1
    owned = path is not None and _process is None
    if owned:
        # A direct main() call has no entry timeline; T0-T2 stay null and
        # the hooks are removed again when this command ends.
        _enable(_Process(time.monotonic_ns(), None))
    previous, _current = _current, row
    started = time.monotonic()
    command_cpu = time.thread_time()
    try:
        yield row
    finally:
        row["elapsed_seconds"] = time.monotonic() - started
        row["processing_seconds"] = max(
            0.0,
            row["elapsed_seconds"] - row["github_seconds"] - row["lock_wait_seconds"],
        )
        _current = previous
        if path is not None:
            assert _process is not None
            row.update(_process_fields(_process, time.thread_time() - command_cpu))
            if owned:
                _disable()
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd = os.open(
                path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600
            )
            with os.fdopen(fd, "a", encoding="utf-8") as stream:
                fcntl.flock(stream, fcntl.LOCK_EX)
                stream.write(json.dumps(row, sort_keys=True) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
