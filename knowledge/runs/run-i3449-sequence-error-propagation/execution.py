"""Reference access and resource checks for the Meiji comparison jobs."""

from __future__ import annotations

import os
import resource
import shutil
import signal
import subprocess
import sys
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from time import monotonic, process_time

WALL_LIMIT_S = 6 * 60 * 60
DATABASE_LIMIT_BYTES = 8 * 1024**3
DP_LIMIT_S = 120
DP_LIMIT_RSS_KIB = 3 * 1024**2

_REFERENCE_NAMES = frozenset(
    {
        "projects.json",
        "terminal_cause_gt.v1.json",
        "serves.tsv",
        "hitter-reference-v6.csv",
        "development-reference.json",
        "test-reference.json",
    }
)


def guard_reference_files(*, allowed: Path | None = None) -> None:
    """Fail a job at the actual file-open boundary when a reference is forbidden."""
    allowed = allowed.resolve(strict=True) if allowed is not None else None

    def check(event: str, args: tuple) -> None:
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        path = Path(os.fsdecode(args[0]))
        if (path.name in _REFERENCE_NAMES or "point_outcome_gt" in path.parts) and (
            allowed is None or path.resolve() != allowed
        ):
            raise PermissionError(
                f"Scoring reference opened in an isolated job: {path.name}"
            )

    sys.addaudithook(check)


def fixed_bytes(path: Path, expected: str) -> bytes:
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected:
        raise ValueError(f"SHA-256 differs from the registered input: {path}")
    return content


class DPBudget:
    def __init__(self) -> None:
        self.arcs = self.states = 0
        self.started = monotonic()
        self.cpu = process_time()

    def receipt(self) -> dict[str, int | float]:
        return {
            "wall_seconds": monotonic() - self.started,
            "cpu_seconds": process_time() - self.cpu,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "arcs": self.arcs,
            "states": self.states,
        }

    def check(self, arcs: int, states: int) -> None:
        self.arcs, self.states = arcs, states
        usage = self.receipt()
        if (
            usage["wall_seconds"] > DP_LIMIT_S
            or usage["peak_rss_kib"] > DP_LIMIT_RSS_KIB
        ):
            raise RuntimeError(f"DP budget exceeded: {usage}")

    @contextmanager
    def alarm(self):
        def expire(*_args: object) -> None:
            raise RuntimeError(f"DP timeout: {self.receipt()}")

        previous = signal.signal(signal.SIGALRM, expire)
        try:
            signal.setitimer(signal.ITIMER_REAL, DP_LIMIT_S)
            yield
            self.check(self.arcs, self.states)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)


def database_space(engine, compose_project: str, output: Path) -> dict[str, int]:
    """Query database bytes and the actual PostgreSQL and output filesystems."""
    from sqlalchemy import text

    space = subprocess.check_output(
        [
            "docker",
            "compose",
            "--project-name",
            compose_project,
            "exec",
            "-T",
            "postgres",
            "df",
            "-P",
            "-B1",
            "/var/lib/postgresql/data",
        ],
        text=True,
    )
    free_db = int(space.splitlines()[-1].split()[3])
    with engine.connect() as connection:
        database, wal = connection.execute(
            text(
                "SELECT pg_database_size(current_database()), "
                "(SELECT coalesce(sum(size), 0) FROM pg_ls_waldir())"
            )
        ).one()
    return {
        "database_bytes": int(database),
        "wal_bytes": int(wal),
        "database_volume_free_bytes": free_db,
        "output_volume_free_bytes": shutil.disk_usage(output).free,
    }


def check_space(receipt: dict[str, int], next_scope_bytes: int) -> None:
    if (
        receipt["database_bytes"] + next_scope_bytes > DATABASE_LIMIT_BYTES
        or receipt["database_volume_free_bytes"]
        < next_scope_bytes + receipt["wal_bytes"]
        or receipt["output_volume_free_bytes"] < next_scope_bytes
    ):
        raise RuntimeError(f"Insufficient storage for next comparison scope: {receipt}")
