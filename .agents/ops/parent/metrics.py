"""Opt-in, private command timings; no request bodies or identities are logged.

Schema 2 keeps every v1 field and adds, only while ``PARENT_METRICS_FILE`` is
set, the process timeline from launch (T0-T3), registry I/O (T4), per-lock
waits and holds (T5), GitHub requests by fixed route category (T6), child
processes by fixed program category (T7), state-file reads (T8) and resource
usage (T9). Category keys never carry arguments, paths or file names: unknown
values become ``other`` and dynamic route positions ``:n``, ``{name}`` or
``{path}``.
Components are exclusive: a nested section's time is charged to it alone.
The command wall breakdown also tracks time spent inside publication sections.
Field definitions are in the parent README.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import resource
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 2
LAUNCH_ENV = "TL_RUNTIME_LAUNCH_NS"
LARGE_READ_BYTES = 256 * 1024
_current: dict[str, Any] | None = None
_process: _Process | None = None
_METHODS = frozenset({"GET", "POST", "PATCH", "PUT", "DELETE"})
# GitHub REST routes that the ops code calls. Each route is one fixed category:
# ":repo" stands for owner/name, ":n" for a number, "{name}" for one other
# segment and "{path}" for the rest of the path. Any other path is "other".
_GITHUB_ROUTES = (
    "graphql",
    "rate_limit",
    "search/issues",
    "user",
    "users/{name}",
    "repos/:repo",
    "repos/:repo/actions/artifacts/:n",
    "repos/:repo/actions/artifacts/:n/zip",
    "repos/:repo/actions/jobs/:n",
    "repos/:repo/actions/jobs/:n/logs",
    "repos/:repo/actions/runs",
    "repos/:repo/actions/runs/:n",
    "repos/:repo/actions/runs/:n/artifacts",
    "repos/:repo/actions/runs/:n/attempts/:n/jobs",
    "repos/:repo/actions/runs/:n/jobs",
    "repos/:repo/actions/variables/{name}",
    "repos/:repo/actions/workflows/{name}/dispatches",
    "repos/:repo/actions/workflows/{name}/runs",
    "repos/:repo/branches/{name}",
    "repos/:repo/check-runs/:n",
    "repos/:repo/commits/{name}",
    "repos/:repo/commits/{name}/check-runs",
    "repos/:repo/commits/{name}/check-suites",
    "repos/:repo/commits/{name}/status",
    "repos/:repo/commits/{name}/statuses",
    "repos/:repo/compare/{name}",
    "repos/:repo/contents/{path}",
    "repos/:repo/dispatches",
    "repos/:repo/git/ref/{path}",
    "repos/:repo/git/refs",
    "repos/:repo/git/refs/{path}",
    "repos/:repo/issues",
    "repos/:repo/issues/comments/:n",
    "repos/:repo/issues/comments/:n/reactions",
    "repos/:repo/issues/:n",
    "repos/:repo/issues/:n/assignees",
    "repos/:repo/issues/:n/comments",
    "repos/:repo/issues/:n/dependencies/blocked_by",
    "repos/:repo/issues/:n/dependencies/blocked_by/:n",
    "repos/:repo/issues/:n/dependencies/blocking",
    "repos/:repo/issues/:n/events",
    "repos/:repo/issues/:n/labels",
    "repos/:repo/issues/:n/labels/{name}",
    "repos/:repo/issues/:n/parent",
    "repos/:repo/issues/:n/reactions",
    "repos/:repo/issues/:n/sub_issue",
    "repos/:repo/issues/:n/sub_issues",
    "repos/:repo/issues/:n/sub_issues/priority",
    "repos/:repo/issues/:n/timeline",
    "repos/:repo/labels",
    "repos/:repo/labels/{name}",
    "repos/:repo/pulls",
    "repos/:repo/pulls/comments/:n",
    "repos/:repo/pulls/:n",
    "repos/:repo/pulls/:n/comments",
    "repos/:repo/pulls/:n/commits",
    "repos/:repo/pulls/:n/files",
    "repos/:repo/pulls/:n/merge",
    "repos/:repo/pulls/:n/requested_reviewers",
    "repos/:repo/pulls/:n/reviews",
    "repos/:repo/pulls/:n/reviews/:n",
    "repos/:repo/releases",
    "repos/:repo/tags",
)
_ROUTES = tuple((route, tuple(route.split("/"))) for route in _GITHUB_ROUTES)
# Child programs by category; any other executable is "other".
_PROGRAMS = frozenset(
    {
        "agy",
        "bash",
        "claude",
        "codex",
        "env",
        "flock",
        "gh",
        "herdr",
        "journalctl",
        "setsid",
        "sh",
        "systemctl",
        "systemd-run",
        "timeout",
        "tl-registry",
        "tmux",
        "uv",
    }
)
_PYTHON = re.compile(r"python(3(\.[0-9]{1,2})?)?")
_PYTHON_VALUE_OPTIONS = frozenset({"-W", "-X", "--check-hash-based-pycs"})
_PYTHON_MODULES = frozenset(
    {
        "dispatcher",
        "parent",
        "parent.cli",
        "parent.local_jobs",
        "parent.worker_monitor",
        "storage_tier",
    }
)
_PYTHON_SCRIPTS = frozenset({"merge_gate.py"})
# ``tl`` launches by entry name; the names come from the entry table of the
# launched code root (runtime/entries.json), read once on the first ``tl`` child.
_TL_VALUE_OPTIONS = frozenset({"--generation", "--dev"})
_tl_entries: frozenset[str] | None = None
# State-file suffixes and lock names by category; others are "other".
_FILE_SUFFIXES = frozenset(
    {".job", ".json", ".jsonl", ".lock", ".log", ".md", ".state", ".toml", ".txt"}
)
_LOCK_NAMES = frozenset(
    {
        "controller",
        "operation",
        "ops-control",
        "ownership",
        "pr-lease",
        "registry",
    }
)
_GITHUB_WALL_COMPONENTS = frozenset(
    {
        "github.auth",
        "github.decode",
        "github.fetch",
        "github.http",
        "github.redact",
        "github.retry_wait",
    }
)
_WALL_BREAKDOWN_COMMANDS = frozenset(
    {
        "create-child",
        "handoff",
        "merge-knowledge",
        "publish-decision-log",
        "publish-worker-log",
        "release",
        "review-preflight",
        "review-request",
    }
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
        "update-index",
        "update-ref",
        "worktree",
        "write-tree",
    ]
)
_GIT_VALUE_OPTIONS = frozenset({"-C", "-c", "--git-dir", "--work-tree"})


class _Section:
    """Exclusive wall/CPU time of one component on the main thread."""

    __slots__ = (
        "process",
        "name",
        "count",
        "wall",
        "cpu",
        "child_wall",
        "child_cpu",
        "publishing",
    )

    def __init__(self, process: _Process, name: str, count: int = 1) -> None:
        self.process = process
        self.name = name
        # Sections that only add time to one counted event pass 0.
        self.count = count

    def __enter__(self) -> _Section:
        self.child_wall = self.child_cpu = 0.0
        stack = self.process.stack
        self.publishing = self.name.startswith("publication.") or bool(
            stack and stack[-1].publishing
        )
        stack.append(self)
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
        own_wall = wall - self.child_wall
        self.process.add(self.name, own_wall, cpu - self.child_cpu, self.count)
        breakdown = self.process.wall_breakdown
        if breakdown is not None:
            if self.name == "lock.wait":
                breakdown["lock_wait"] += own_wall
            elif self.publishing:
                breakdown["publication"] += own_wall
            elif self.name in _GITHUB_WALL_COMPONENTS:
                breakdown["github"] += own_wall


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
        self.wall_breakdown: dict[str, float] | None = None
        self.components: dict[str, dict[str, Any]] = {}
        self.phases: dict[str, dict[str, float]] = {}
        self.locks: dict[str, dict[str, Any]] = {}
        self.open_holds: dict[int, tuple[str, float]] = {}
        self.file_locks: dict[int, tuple[str, int | None]] = {}
        self.github: dict[str, dict[str, Any]] = {}
        self.subprocesses: dict[str, dict[str, Any]] = {}
        self.files: dict[str, dict[str, Any]] = {}
        self.next_token = 0
        self.unattached = {"lib.state_files"}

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


def _route_matches(route: tuple[str, ...], path: list[str]) -> bool:
    position = 0
    for part in route:
        if part == "{path}":
            return position < len(path) and all(path[position:])
        width = 2 if part == ":repo" else 1
        segments = path[position : position + width]
        if len(segments) < width or not all(segments):
            return False
        segment = segments[0]
        if part == ":n":
            if not (segment.isascii() and segment.isdigit()):
                return False
        elif part not in {":repo", "{name}"} and part != segment:
            return False
        position += width
    return position == len(path)


def endpoint_template(method: str, url: str, api_url: str) -> str:
    """The request's fixed route category; never a repository, number or name."""
    verb = method if method in _METHODS else "OTHER"
    if not url.startswith(api_url):
        return f"{verb} download"
    path = url[len(api_url) :].partition("?")[0].partition("#")[0].strip("/")
    parts = path.split("/")
    for route, pattern in _ROUTES:
        if _route_matches(pattern, parts):
            return f"{verb} {route}"
    return f"{verb} other"


def program_name(args: Any) -> str:
    """A child's fixed program category (git subcommand, python module/script, tl entry)."""
    if isinstance(args, (str, bytes, os.PathLike)):
        argv = [os.fsdecode(args)]
    else:
        argv = [os.fsdecode(a) for a in args]
    name = Path(argv[0]).name if argv else ""
    rest = iter(argv[1:])
    if name == "git":
        for argument in rest:
            if argument in _GIT_VALUE_OPTIONS:
                next(rest, None)
            elif not argument.startswith("-"):
                return f"git {argument if argument in _GIT_WORDS else 'other'}"
        return "git"
    if _PYTHON.fullmatch(name):
        for argument in rest:
            if argument in _PYTHON_VALUE_OPTIONS:
                next(rest, None)
            elif argument == "-m":
                module = next(rest, "")
                return f"python -m {module if module in _PYTHON_MODULES else 'other'}"
            elif argument == "-c":
                return "python -c"
            elif not argument.startswith("-"):
                script = Path(argument).name
                return f"python {script if script in _PYTHON_SCRIPTS else 'other'}"
        return "python"
    if name == "tl":
        for argument in rest:
            if argument in _TL_VALUE_OPTIONS:
                next(rest, None)
            elif not argument.startswith("-"):
                return f"tl {argument if argument in _launcher_entries() else 'other'}"
        return "tl"
    return name if name in _PROGRAMS else "other"


def _launcher_entries() -> frozenset[str]:
    global _tl_entries
    if _tl_entries is None:
        from runtime.context import code_root
        from runtime.entries import read

        _tl_entries = frozenset(read(code_root()))
    return _tl_entries


def lock_kind(name: str) -> str:
    """A lock file's fixed category, from its name before any key suffix."""
    base = name.removesuffix(".lock")
    for known in _LOCK_NAMES:
        if base == known or base.startswith(f"{known}-"):
            return known
    return "other"


def _file_kind(path: Path) -> str:
    if path.name == "registry.json":
        return "registry_index"
    if path.parent.name == "parents" and re.fullmatch(r"[0-9a-f]{64}\.json", path.name):
        return "registry_record"
    if path.name == "state.json" and path.parent.parent.name == "progressions":
        return "progression_state"
    suffix = path.suffix.lower()
    return f"other{suffix}" if suffix in _FILE_SUFFIXES else "other"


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


_original_popen = subprocess.Popen


class _TimedLoader:
    """Charges one module's creation and execution to the import component.

    The import count is one per executed module; finding and creating it add
    time only.

    Once the module has run, its ``__loader__`` and ``__spec__.loader`` are the
    original loader again; every other attribute is the original's meanwhile.
    """

    def __init__(self, loader: Any, process: _Process) -> None:
        self.loader = loader
        self.process = process

    def __getattr__(self, name: str) -> Any:
        return getattr(self.loader, name)

    def _section(self, count: int) -> _Section | _Disabled:
        process = self.process
        if _process is not process or threading.get_ident() != process.thread:
            return _DISABLED
        return _Section(process, "import", count)

    def create_module(self, spec: Any) -> Any:
        create = getattr(self.loader, "create_module", None)
        if create is None:
            return None
        with self._section(0):
            return create(spec)

    def exec_module(self, module: Any) -> None:
        try:
            with self._section(1):
                self.loader.exec_module(module)
        finally:
            module.__loader__ = self.loader
            spec = getattr(module, "__spec__", None)
            if spec is not None and spec.loader is self:
                spec.loader = self.loader
        if module.__name__ in self.process.unattached and _process is self.process:
            _attach(self.process)


class _ImportTimer:
    """First ``sys.meta_path`` finder: times only modules that are not loaded yet.

    An ``import`` of a module already in ``sys.modules`` never reaches a finder,
    so repeated imports inside functions cost nothing extra.
    """

    def __init__(self, process: _Process) -> None:
        self.process = process

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        process = self.process
        if _process is not process or threading.get_ident() != process.thread:
            return None
        spec = None
        with _Section(process, "import", 0):
            for finder in list(sys.meta_path):
                find = getattr(finder, "find_spec", None)
                if finder is self or find is None:
                    continue
                spec = find(fullname, path, target)
                if spec is not None:
                    break
        if spec is not None and hasattr(spec.loader, "exec_module"):
            spec.loader = _TimedLoader(spec.loader, process)
        return spec


def _enable(process: _Process) -> None:
    global _process
    _process = process
    sys.meta_path.insert(0, _ImportTimer(process))
    subprocess.Popen = _TimedPopen  # type: ignore[misc]
    _attach(process)


def _attach(process: _Process) -> None:
    """Hook lib modules once the command loads them; never import them early.

    The copied trees of the entry tests carry only the bootstrap modules.
    """
    if not process.unattached:
        return
    files = sys.modules.get("lib.state_files")
    if "lib.state_files" in process.unattached and files is not None:
        files.observe_reads(_observe_read)
        process.unattached.discard("lib.state_files")


def _disable() -> None:
    global _process
    if (files := sys.modules.get("lib.state_files")) is not None:
        files.observe_reads(None)
    subprocess.Popen = _original_popen  # type: ignore[misc]
    sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, _ImportTimer)]
    _process = None


def enabled() -> bool:
    """Whether this process records schema 2 fields (a no-op check otherwise)."""
    return _process is not None


def begin(
    started: tuple[int, float], marks: tuple[tuple[str, int, float], ...]
) -> None:
    """Start measuring from an entry's first statement; called by ``runtime.entry.run``.

    ``started`` is (CLOCK_MONOTONIC ns, main-thread CPU seconds) read before
    the entry imported anything but ``time``. Each mark is (phase, ns, CPU)
    at that phase's end, in order. ``runtime.entry.run`` imports this module
    and calls this only once the launch is validated, and only when
    ``PARENT_METRICS_FILE`` is set; disabled metrics never reach this module.
    """
    if not os.environ.get("PARENT_METRICS_FILE"):
        raise ValueError("parent metrics begin without PARENT_METRICS_FILE")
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


def run_on_own_stack(function: Callable[..., Any], *args: Any) -> Any:
    """Call ``function`` from a frame at the start of its own frame-stack chunk.

    CPython 3.11 keeps Python frames in 16 KiB chunks and unmaps a chunk as
    soon as the first frame in it returns. A loop that calls across a chunk
    boundary therefore maps and faults in a new chunk on every call, about
    15 µs each here. The import timer puts one frame under every module it
    runs, which moves those boundaries: without this, an import-time loop
    that stayed inside one chunk with metrics off crossed one with them on,
    adding about 2900 page faults and 10-20% CPU to the short commands. This
    frame declares a 512 KiB value stack that it never uses, so CPython gives
    it a new 1 MiB chunk; the command's frames fill the other half and cross
    no boundary short of that depth. Pages the command never reaches are not
    faulted in. ``runtime.entry.run`` uses this only when metrics are enabled.
    """
    return function(*args)


# The unused value stack (8-byte slots); see run_on_own_stack.
run_on_own_stack.__code__ = run_on_own_stack.__code__.replace(co_stacksize=1 << 16)


def _now() -> tuple[int, float]:
    return time.monotonic_ns(), time.thread_time()


def timed(name: str) -> _Section | _Disabled:
    """Exclusive component section; a no-op unless metrics are enabled."""
    process = _process
    if process is None or threading.get_ident() != process.thread:
        return _DISABLED
    return _Section(process, name)


def observing() -> bool:
    return _process is not None and threading.get_ident() == _process.thread


def registry_file_read(path: Path, size: int, seconds: float) -> None:
    _observe_read(path, size, seconds)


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
    method: str,
    url: str,
    api_url: str,
    response: Any,
    seconds: float,
    received_bytes: int,
) -> None:
    """One HTTP exchange by route: status, received body bytes and rate limits.

    ``received_bytes`` is the body length before decoding and redaction. A
    403/429 that GitHub marks as a rate limit adds the wait it announced
    (``Retry-After`` or ``x-ratelimit-reset``); a limit without either, or with
    an unreadable one, is counted with no wait.
    """
    process = _process
    if process is None:
        return
    entry = _github_entry(process, endpoint_template(method, url, api_url))
    entry["requests"] += 1
    entry["seconds"] += seconds
    entry["bytes"] += received_bytes
    status = response.status if response is not None else None
    label = str(status) if status is not None else "none"
    entry["status"][label] = entry["status"].get(label, 0) + 1
    if status not in {403, 429}:
        return
    from issues.polling import rate_limit

    now = time.time()
    try:
        limit = rate_limit(response, now=now, secondary_attempt=1)
    except ValueError:
        # A primary limit without a valid reset: the request path reports it.
        wait = 0.0
    else:
        if limit is None:
            return
        announced = limit.reason != "secondary_exponential_backoff"
        wait = max(0.0, limit.resume_at - now) if announced else 0.0
    count("github_rate_limited")
    entry["rate_limited"] += 1
    entry["rate_limit_wait_seconds"] += wait


def flock(file: Any, operation: int, *, kind: str | None = None) -> None:
    """``fcntl.flock`` that charges its wait to the active command and process.

    Outside a command (a controller service, for example) it reads no clock.
    """
    process = _process
    if _current is None and process is None:
        fcntl.flock(file, operation)
        return
    started = time.monotonic()
    with timed("lock.wait") if not operation & fcntl.LOCK_UN else _DISABLED:
        fcntl.flock(file, operation)
    waited = time.monotonic() - started
    if operation & fcntl.LOCK_EX:
        count("lock_wait_seconds", waited)
    if process is None:
        return
    key = id(file)
    known, token = process.file_locks.get(key, (lock_kind(kind or ""), None))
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


def _process_fields(process: _Process, command_cpu: float) -> dict[str, Any]:
    for token in list(process.open_holds):
        process.released(token, at_exit=True)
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
    process = _process
    previous_breakdown = process.wall_breakdown if process is not None else None
    if process is not None and path is not None:
        process.wall_breakdown = (
            dict.fromkeys(("github", "lock_wait", "publication"), 0.0)
            if name in _WALL_BREAKDOWN_COMMANDS
            else None
        )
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
            assert process is not None
            if (breakdown := process.wall_breakdown) is not None:
                breakdown["local"] = row["elapsed_seconds"] - sum(breakdown.values())
                row["wall_breakdown_seconds"] = breakdown
            process.wall_breakdown = previous_breakdown
            row.update(_process_fields(process, time.thread_time() - command_cpu))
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
