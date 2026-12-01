"""Admission for CPU-heavy jobs sharing one Linux user's host."""

from __future__ import annotations

import fcntl
import json
import os
import re
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from .opsproc import process_identity
from .state_files import (
    StateDirectory,
    atomic_state_writer,
    open_state_directory,
    open_state_lock,
    read_state_lock,
    read_state_text,
)

LEASE_FD_ENV = "TL_LOCAL_RESOURCE_LEASE_FD"
TEST_POOL_ENV = "TL_LOCAL_RESOURCE_TEST_DIR"
LEASE_NAME = re.compile(r"lease-([1-9][0-9]*)-([1-9][0-9]*)-[0-9a-f]{32}")
RETRY_SECONDS = 0.5
CGROUP_ROOT = Path("/sys/fs/cgroup")


@dataclass(frozen=True)
class Resources:
    cpu_slots: int
    memory_mib: int

    def as_dict(self) -> dict[str, int]:
        return {"cpu_slots": self.cpu_slots, "memory_mib": self.memory_mib}


@dataclass(frozen=True)
class CapacityWait:
    request: Resources
    in_use: Resources
    limit: Resources

    def reasons(self) -> dict[str, str]:
        used = self.in_use.as_dict()
        limits = self.limit.as_dict()
        return {
            key: f"{used[key]} reserved + {amount} requested > {limits[key]} limit"
            for key, amount in self.request.as_dict().items()
            if used[key] + amount > limits[key]
        }

    def message(self) -> str:
        return ", ".join(f"{key}: {detail}" for key, detail in self.reasons().items())


def pool_path() -> Path:
    if TEST_POOL_ENV in os.environ:
        path = Path(os.environ[TEST_POOL_ENV])
        if not path.is_absolute():
            raise ValueError(f"{TEST_POOL_ENV} must be absolute")
        return path
    runtime = Path(f"/run/user/{os.geteuid()}")
    try:
        with open_state_directory(runtime):
            pass
    except OSError as exc:
        raise ValueError(
            f"local resource runtime directory unavailable: {exc}"
        ) from exc
    return runtime / "tennis-lab-local-resources"


def capacity(directory: StateDirectory | None = None) -> Resources:
    path = pool_path() / "limits.json"
    try:
        raw = read_state_text(path, directory=directory)
    except FileNotFoundError:
        cpu = os.cpu_count()
        meminfo = Path("/proc/meminfo").read_text(encoding="ascii")
        memory = re.search(r"^MemTotal:\s+(\d+) kB$", meminfo, re.MULTILINE)
        if cpu is None or memory is None:
            raise ValueError(
                "could not determine host CPU and RAM for local resources"
            ) from None
        return Resources(max(1, cpu - 2), max(1, int(memory[1]) * 2 // (3 * 1024)))

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid local resources limits.json: {exc}") from exc
    keys = ("cpu_slots", "memory_mib")
    if (
        not isinstance(data, dict)
        or set(data) != set(keys)
        or any(type(data[key]) is not int or data[key] <= 0 for key in keys)
    ):
        raise ValueError(
            "local resources limits.json requires positive cpu_slots and memory_mib"
        )
    return Resources(data["cpu_slots"], data["memory_mib"])


def _scope_path(lease: Path) -> Path:
    return lease.with_name(f"scope-{lease.name.removeprefix('lease-')}.json")


def _cgroup_populated(cgroup: Path) -> bool:
    if not cgroup.is_relative_to(CGROUP_ROOT) or ".." in cgroup.parts:
        raise ValueError(f"invalid local job cgroup: {cgroup}")
    try:
        events = (cgroup / "cgroup.events").read_text(encoding="ascii").splitlines()
    except FileNotFoundError:
        if cgroup.exists():
            raise
        return False
    if "populated 1" in events:
        return True
    if "populated 0" in events:
        return False
    raise ValueError(f"no populated field in local job cgroup: {cgroup}")


def unit_cgroup(unit: str) -> Path | None:
    """Locate the running transient unit, with process groups for isolated tests."""
    if TEST_POOL_ENV in os.environ:
        return None
    for row in Path("/proc/self/cgroup").read_text(encoding="ascii").splitlines():
        if row.startswith("0::/"):
            cgroup = CGROUP_ROOT / row.removeprefix("0::/")
            if cgroup.name == f"{unit}.service" and _cgroup_populated(cgroup):
                return cgroup
    raise ValueError(f"local job must run in its own cgroup v2 user service: {unit}")


def _scope_alive(path: Path, directory: StateDirectory) -> bool:
    try:
        scope = json.loads(read_state_text(path, directory=directory))
    except FileNotFoundError:
        return False  # No command can exec before publishing this record.
    if isinstance(scope, dict):
        if set(scope) == {"cgroup"} and isinstance(scope["cgroup"], str):
            return _cgroup_populated(Path(scope["cgroup"]))
        if (
            set(scope) == {"pid", "start_ticks", "boot_id"}
            and type(scope["pid"]) is int
            and scope["pid"] > 0
            and isinstance(scope["start_ticks"], str)
            and isinstance(scope["boot_id"], str)
        ):
            pid = scope["pid"]
            leader = process_identity(pid)
            if leader is not None and leader != scope:
                return False
            try:
                # The kernel keeps the PGID allocated while any group member
                # remains, even after the original leader has been reaped.
                os.killpg(pid, 0)
            except ProcessLookupError:
                return False
            return True
    raise ValueError(f"invalid local resource scope record: {path}")


def _in_use(directory: StateDirectory) -> Resources:
    cpu_slots = memory_mib = 0
    for name in os.listdir(directory.fd):
        if not name.startswith("lease-"):
            continue
        match = LEASE_NAME.fullmatch(name)
        if match is None:
            raise ValueError(f"invalid local resource lease name: {name}")
        path = directory.path / name
        scope = _scope_path(path)
        with read_state_lock(path, directory=directory) as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                if not _scope_alive(scope, directory):
                    # Only admission removes expired reservations, under the gate.
                    os.unlink(name, dir_fd=directory.fd)
                    with suppress(FileNotFoundError):
                        os.unlink(scope.name, dir_fd=directory.fd)
                    continue
            cpu_slots += int(match[1])
            memory_mib += int(match[2])
    return Resources(cpu_slots, memory_mib)


@contextmanager
def reserve(
    request: Resources, on_wait: Callable[[CapacityWait], None]
) -> Iterator[int]:
    """Check both budgets atomically. A registered scope outlives its lease FD."""
    if min(request.cpu_slots, request.memory_mib) <= 0:
        raise ValueError("local resource requests must be positive")
    root = pool_path()
    gate = root / "admission.lock"
    name = f"lease-{request.cpu_slots}-{request.memory_mib}-{uuid4().hex}"
    previous = None
    with open_state_directory(root, create=True) as directory, ExitStack() as held:
        while True:
            with open_state_lock(gate, directory=directory) as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                directory.verify(gate)
                directory.verify_lock(gate, lock)
                limit = capacity(directory)
                oversized = CapacityWait(request, Resources(0, 0), limit)
                reason = oversized.message()
                if reason:
                    raise ValueError(
                        f"request exceeds the local resource budget ({reason})"
                    )
                wait = CapacityWait(request, _in_use(directory), limit)
                reasons = wait.reasons()
                if not reasons:
                    lease = held.enter_context(
                        open_state_lock(root / name, directory=directory)
                    )
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
            if reasons != previous:
                on_wait(wait)
                previous = reasons
            time.sleep(RETRY_SECONDS)
        yield lease.fileno()


def inherited_reservation() -> Resources | None:
    """Read a local-job parent's reservation from the live inherited lease."""
    if LEASE_FD_ENV not in os.environ:
        return None
    try:
        fd = int(os.environ[LEASE_FD_ENV])
        path = _lease_path(fd)
        match = LEASE_NAME.fullmatch(path.name)
        if match:
            with read_state_lock(path) as lease:
                if os.path.samestat(os.fstat(fd), os.fstat(lease.fileno())):
                    try:
                        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        return Resources(int(match[1]), int(match[2]))
    except (OSError, ValueError) as exc:
        raise ValueError("local job resource lease was not inherited") from exc
    raise ValueError("local job resource lease was not inherited")


def _lease_path(fd: int) -> Path:
    path = Path(os.readlink(f"/proc/self/fd/{fd}"))
    if path.parent != pool_path() or LEASE_NAME.fullmatch(path.name) is None:
        raise ValueError("invalid local resource lease descriptor")
    return path


def _record_scope(fd: int, scope: dict[str, str | int]) -> None:
    with atomic_state_writer(_scope_path(_lease_path(fd))) as stream:
        json.dump(scope, stream)
        stream.write("\n")


def scope_command(
    command: list[str], fd: int, cgroup: Path | None, *, ops_directory: str
) -> list[str]:
    """Register a cgroup, or arrange to publish the new group before exec."""
    if cgroup is not None:
        _record_scope(fd, {"cgroup": str(cgroup)})
        return command
    return [
        sys.executable,
        "-IB",
        "-c",
        "import sys; sys.path.insert(0, sys.argv.pop(1)); "
        "from lib.local_resources import exec_scoped; "
        "raise SystemExit(exec_scoped(int(sys.argv[1]), sys.argv[2:]))",
        ops_directory,
        str(fd),
        *command,
    ]


def exec_scoped(fd: int, command: list[str]) -> int:
    """Run as the leader of the dedicated process group created by Popen."""
    try:
        identity = process_identity(os.getpid())
        if identity is None or os.getpgrp() != os.getpid():
            raise ValueError("local command has no dedicated process group")
        _record_scope(fd, identity)
    except (OSError, ValueError) as exc:
        print(
            f"local resources: could not register command group: {exc}", file=sys.stderr
        )
        return 2
    try:
        os.execvpe(command[0], command, os.environ)
    except OSError as exc:
        print(f"local resources: failed to execute command: {exc}", file=sys.stderr)
        return 126 if isinstance(exc, PermissionError) else 127
