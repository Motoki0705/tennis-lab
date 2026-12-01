"""Pure transitions from ordered main observations to failure and recovery records."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any

from lib.ci_log import SECTION, SUMMARY_SECTION, output_lines

from .store import encode

CPU_SHARD = re.compile(r"CPU tests \(\d+\)")
PASS = re.compile(r"PASSED (.+\.py::.+)")


def utc(stamp: str) -> datetime:
    value = datetime.fromisoformat(stamp)
    if value.tzinfo is None:
        raise ValueError("expected a timezone in the Actions timestamp")
    return value.astimezone(UTC)


def pytest_passes(log: str) -> dict[str, int]:
    """Identify pytest's explicit -rp results, with line numbers in the raw log."""
    passed: dict[str, int] = {}
    summary = False
    for number, line in enumerate(output_lines(log), 1):
        if section := SECTION.fullmatch(line):
            summary = section[1] == SUMMARY_SECTION
        elif summary and (match := PASS.fullmatch(line)):
            passed.setdefault(match[1], number)
    return passed


def same_job(failure: Mapping[str, Any], job: str) -> bool:
    previous = failure["job"]
    return previous == job or (
        failure["test_id"] is not None
        and failure["workflow"] == "ci.yml"
        and CPU_SHARD.fullmatch(previous) is not None
        and CPU_SHARD.fullmatch(job) is not None
    )


def candidate_range(
    commits: list[dict[str, Any]],
    order: Mapping[str, int],
    attempts: Iterable[dict[str, Any]],
    failure: dict[str, Any],
) -> tuple[str | None, list[str]]:
    end = order[failure["sha"]]
    failed_at = utc(failure["completed_at"])
    latest: dict[int, dict[str, Any]] = {}
    for row in attempts:
        if (
            row["workflow"] == failure["workflow"]
            and order[row["sha"]] < end
            and utc(row["completed_at"]) <= failed_at
            and (
                row["run_id"] not in latest
                or row["attempt"] > latest[row["run_id"]]["attempt"]
            )
        ):
            latest[row["run_id"]] = row
    successful = [
        order[row["sha"]]
        for row in latest.values()
        if row["state"] == "success"
        and (
            failure["job"] == "<workflow>"
            or any(
                same_job(failure, job["name"]) and job["conclusion"] == "success"
                for job in row["jobs"]
            )
        )
    ]
    start = max(successful, default=-1)
    return (
        commits[start]["sha"] if start >= 0 else None,
        [commit["sha"] for commit in commits[start + 1 : end + 1]],
    )


def occurrence_key(failure: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        encode(
            [
                failure[key]
                for key in ("signature", "sha", "run_id", "attempt", "job_id")
            ]
        ).encode()
    ).hexdigest()


def record_failure(
    episodes: list[dict[str, Any]],
    failure: dict[str, Any],
    order: Mapping[str, int],
    baseline: str | None,
    candidates: list[str],
    now: str,
) -> dict[str, Any]:
    """A completion arriving late can add evidence to an already recovered episode."""
    position = order[failure["sha"]]
    for incident in episodes:
        recovery = incident["recovery"]
        if recovery is None or position < order[recovery["sha"]]:
            return {**incident, "occurrences": [*incident["occurrences"], failure]}
    return {
        "id": occurrence_key(failure),
        "signature": failure["signature"],
        "first_seen_at": now,
        "occurrences": [failure],
        "baseline_sha": baseline,
        "candidate_shas": candidates,
        "recovery": None,
    }


def recovery_jobs(
    incident: Mapping[str, Any], attempt: Mapping[str, Any], order: Mapping[str, int]
) -> list[dict[str, Any]]:
    failure = incident["occurrences"][0]
    if (
        attempt["workflow"] != failure["workflow"]
        or attempt["state"] not in {"success", "failure"}
        or order[attempt["sha"]]
        <= max(order[row["sha"]] for row in incident["occurrences"])
    ):
        return []
    nodeid = failure["test_id"]
    if nodeid is not None and any(
        row["test_id"] == nodeid and same_job(failure, row["job"])
        for row in attempt["failures"]
    ):
        return []
    return [
        job
        for job in attempt["jobs"]
        if same_job(failure, job["name"])
        and (
            job["conclusion"] == "success"
            or (nodeid is not None and job["conclusion"] == "failure")
        )
    ]


def recovery(
    incident: Mapping[str, Any],
    attempt: Mapping[str, Any],
    order: Mapping[str, int],
    passes: Mapping[int, dict[str, Any]],
) -> dict[str, Any] | None:
    failure = incident["occurrences"][0]
    if attempt["workflow"] != failure["workflow"] or order[attempt["sha"]] <= max(
        order[row["sha"]] for row in incident["occurrences"]
    ):
        return None
    evidence = {
        key: attempt[key] for key in ("sha", "run_id", "attempt", "url", "completed_at")
    }
    if failure["job"] == "<workflow>" and attempt["state"] == "success":
        return {**evidence, "scope": "workflow", "source": attempt["source"]}
    for job in recovery_jobs(incident, attempt, order):
        if failure["test_id"] is not None:
            proof = passes.get(job["id"])
            if proof is not None and (line := proof["nodes"].get(failure["test_id"])):
                return {
                    **evidence,
                    "scope": "pytest_node",
                    "test_id": failure["test_id"],
                    "job_id": job["id"],
                    "source": proof["source"],
                    "line": line,
                }
        elif all(
            step
            in {row["name"] for row in job["steps"] if row["conclusion"] == "success"}
            for step in failure["failed_steps"]
        ):
            return {
                **evidence,
                "scope": "job",
                "job_id": job["id"],
                "source": job["source"],
            }
    return None
