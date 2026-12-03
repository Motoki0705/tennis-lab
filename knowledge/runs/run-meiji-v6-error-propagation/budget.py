"""Account for wall time, condition count, and PostgreSQL growth across stages."""

from __future__ import annotations

import json
import os
import resource
import shutil
from pathlib import Path
from subprocess import check_output
from time import monotonic_ns
from typing import Any

from plan import Plan
from sqlalchemy import Engine


def docker(*args: str) -> str:
    return check_output(
        ["docker", "exec", os.environ["PG_CONTAINER"], *args], text=True
    )


class Budget:
    def __init__(
        self,
        engine: Engine,
        directory: Path,
        plan: Plan,
        control: dict[str, Any],
        recovery: dict[str, Any] | None = None,
    ):
        self.engine = engine
        self.directory = directory
        self.path = directory / "budget.jsonl"
        self.settings = plan.settings
        self.records = (
            [json.loads(line) for line in self.path.read_text().splitlines()]
            if self.path.exists()
            else []
        )
        self.completed = {
            row["condition"]: row for row in self.records if row["event"] == "completed"
        }
        started = [
            row["condition"] for row in self.records if row["event"] == "started"
        ]
        pending = {recovery["condition"]} if recovery is not None else set()
        if (
            set(started) != self.completed.keys() | pending
            or len(started) != len(self.completed) + len(pending)
            or (
                pending
                and (
                    not self.records
                    or self.records[-1]["event"] != "started"
                    or self.records[-1]["condition"] not in pending
                )
            )
        ):
            raise ValueError(
                "An unfinished or repeated condition requires parent review"
            )
        self.recovery = recovery
        self.previous_wall = (
            self.records[-1]["cumulative_wall_seconds"]
            if self.records
            else control["cumulative_wall_seconds"]
        )
        if recovery is not None:
            self.previous_wall = max(self.previous_wall, recovery["prior_wall_seconds"])
        self.start_ns = int(os.environ["C22_STARTED_NS"])

    def measure(self) -> dict[str, Any]:
        with self.engine.connect() as db:
            measured = dict(
                db.exec_driver_sql(
                    """
                SELECT datname, pg_database_size(datname)
                FROM pg_database
                WHERE datname IN ('c22_control', 'c22_development', 'c22_confirmation')
                """
                ).all()
            )
            scopes = db.exec_driver_sql(
                "SELECT COUNT(*) FROM match_contexts"
            ).scalar_one()
        stats = docker(
            "sh",
            "-ec",
            "df -Pk /var/lib/postgresql/data; du -sk /var/lib/postgresql/data/pg_wal; "
            "cat /sys/fs/cgroup/cpu.stat",
        ).splitlines()
        database_free_bytes = int(stats[1].split()[3]) * 1024
        wal_bytes = int(stats[2].split()[0]) * 1024
        pg_cpu = int(dict(line.split() for line in stats[3:])["usage_usec"]) / 1e6
        cpu = resource.getrusage(resource.RUSAGE_SELF)
        return {
            "database_by_name": measured,
            "database_bytes": sum(measured.values()),
            "database_free_bytes": database_free_bytes,
            "output_free_bytes": shutil.disk_usage(self.directory).free,
            "wal_bytes": wal_bytes,
            "scopes_in_scope_database": scopes,
            "process_cpu_seconds": cpu.ru_utime + cpu.ru_stime,
            "postgres_cpu_seconds": pg_cpu,
            "cumulative_wall_seconds": self.previous_wall
            + (monotonic_ns() - self.start_ns) / 1e9,
        }

    def _append(self, record: dict[str, Any]) -> None:
        elapsed, size = record["cumulative_wall_seconds"], record["database_bytes"]
        record.update(
            wall_seconds_left=self.settings["max_wall_seconds"] - elapsed,
            database_bytes_left=self.settings["max_database_bytes"] - size,
            conditions_completed=len(self.completed),
            conditions_left=self.settings["max_conditions"] - len(self.completed),
        )
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def start_case(
        self,
        key: str,
        estimated_seconds: float,
        *,
        expected_scopes: int,
        minimum_database_increment_bytes: int = 0,
        reserved_wall_seconds: float = 0,
    ) -> dict[str, Any]:
        if (
            self.recovery is not None
            or key in self.completed
            or len(self.completed) >= self.settings["max_conditions"]
        ):
            raise ValueError(
                f"Condition is repeated or outside the registered count: {key}"
            )
        measured = self.measure()
        if measured["scopes_in_scope_database"] != expected_scopes:
            raise ValueError(
                "Stored scopes differ from the completed-condition receipts"
            )
        stage = key.split("/", 1)[0]
        prior = [
            row for name, row in self.completed.items() if name.startswith(f"{stage}/")
        ]
        projected_bytes = max(
            minimum_database_increment_bytes,
            max(
                (row["condition_database_bytes"] for row in prior),
                default=round(1.9 * 1024**3 / self.settings["max_conditions"]),
            ),
        )
        axis = key.split("/", 1)[1].rsplit("-", 2)[0]
        same_axis = [
            row["condition_wall_seconds"] for row in prior if row["axis"] == axis
        ]
        if same_axis:
            estimated_seconds = max(estimated_seconds, *same_axis)
        planned = dict(
            measured,
            condition=key,
            axis=axis,
            estimated_seconds=estimated_seconds,
            projected_database_increment_bytes=projected_bytes,
            reserved_wall_seconds=reserved_wall_seconds,
        )
        if (
            measured["cumulative_wall_seconds"]
            + estimated_seconds
            + reserved_wall_seconds
            > self.settings["max_wall_seconds"]
            or measured["database_bytes"] + projected_bytes
            > self.settings["max_database_bytes"]
            or measured["database_free_bytes"] < projected_bytes + measured["wal_bytes"]
            or measured["output_free_bytes"] < projected_bytes
        ):
            self._append(dict(planned, event="budget_stop"))
            raise ValueError(
                f"The next condition could exceed the registered budget: {key}"
            )
        self._append(dict(planned, event="started"))
        return planned

    def finish_case(
        self, started: dict[str, Any], result_sha256: str
    ) -> dict[str, Any]:
        measured = self.measure()
        key = started["condition"]
        if (
            measured["scopes_in_scope_database"]
            != started["scopes_in_scope_database"] + 2
        ):
            raise ValueError(f"Condition did not create one scope per boundary: {key}")
        complete = dict(
            measured,
            condition=key,
            axis=started["axis"],
            event="completed",
            condition_database_bytes=measured["database_bytes"]
            - started["database_bytes"],
            condition_wall_seconds=measured["cumulative_wall_seconds"]
            - started["cumulative_wall_seconds"],
            condition_process_cpu_seconds=measured["process_cpu_seconds"]
            - started["process_cpu_seconds"],
            condition_postgres_cpu_seconds=measured["postgres_cpu_seconds"]
            - started["postgres_cpu_seconds"],
            result_sha256=result_sha256,
        )
        if self.recovery is not None:
            if key != self.recovery["condition"] or started != self.records[-1]:
                raise ValueError(
                    "Only the authorized stopped condition can be recovered"
                )
            complete.update(
                recovered_from_job=self.recovery["failed_job_id"],
                condition_wall_seconds=self.recovery["stopped_wall_seconds"]
                - started["cumulative_wall_seconds"],
                condition_process_cpu_seconds=None,
                condition_postgres_cpu_seconds=None,
            )
            self.recovery = None
        self.completed[key] = complete
        self._append(complete)
        if complete["wall_seconds_left"] < 0 or complete["database_bytes_left"] < 0:
            raise ValueError(f"The registered budget was exceeded during {key}")
        return complete
