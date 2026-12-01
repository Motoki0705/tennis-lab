"""Admission for CPU-heavy jobs sharing one Linux user's host."""

from __future__ import annotations

import fcntl
import json
import os
import re
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from .state_files import (
    StateDirectory,
    open_state_directory,
    open_state_lock,
    read_state_lock,
    read_state_text,
    state_root,
)

LEASE_FD_ENV = "TL_LOCAL_RESOURCE_LEASE_FD"
LEASE_NAME = re.compile(r"lease-([1-9][0-9]*)-([1-9][0-9]*)-[0-9a-f]{32}")
RETRY_SECONDS = 0.5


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
    return state_root() / "local-resources"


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


def _in_use(directory: StateDirectory) -> Resources:
    cpu_slots = memory_mib = 0
    for name in os.listdir(directory.fd):
        if not name.startswith("lease-"):
            continue
        match = LEASE_NAME.fullmatch(name)
        if match is None:
            raise ValueError(f"invalid local resource lease name: {name}")
        with read_state_lock(directory.path / name, directory=directory) as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                cpu_slots += int(match[1])
                memory_mib += int(match[2])
            else:
                # Only admission can create or remove lease files, under the gate.
                os.unlink(name, dir_fd=directory.fd)
    return Resources(cpu_slots, memory_mib)


@contextmanager
def reserve(
    request: Resources, on_wait: Callable[[CapacityWait], None]
) -> Iterator[int]:
    """Check both budgets atomically and hold a lease until its last fd closes."""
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
        path = Path(os.readlink(f"/proc/self/fd/{fd}"))
        match = LEASE_NAME.fullmatch(path.name)
        if path.parent == pool_path() and match:
            with read_state_lock(path) as lease:
                if os.path.samestat(os.fstat(fd), os.fstat(lease.fileno())):
                    try:
                        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        return Resources(int(match[1]), int(match[2]))
    except (OSError, ValueError) as exc:
        raise ValueError("local job resource lease was not inherited") from exc
    raise ValueError("local job resource lease was not inherited")
