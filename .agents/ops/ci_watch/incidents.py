"""Pure transitions from ordered main observations to failure and recovery records."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any

from .store import encode

CPU_SHARD = re.compile(r"CPU tests \((\d+)\)")


def utc(stamp: str) -> datetime:
    value = datetime.fromisoformat(stamp)
    if value.tzinfo is None:
        raise ValueError("expected a timezone in the Actions timestamp")
    return value.astimezone(UTC)


def job_scope(failure: Mapping[str, Any], job: str) -> str:
    if (
        failure["test_id"] is not None
        and failure["workflow"] == "ci.yml"
        and CPU_SHARD.fullmatch(job)
    ):
        return "CPU tests"
    return job


def same_job(failure: Mapping[str, Any], job: str) -> bool:
    previous = failure["job"]
    return previous == job or (
        job_scope(failure, previous) != previous
        and CPU_SHARD.fullmatch(job) is not None
    )


def signature(failure: Mapping[str, Any]) -> str:
    job = job_scope(failure, failure["job"])
    if job == failure["job"]:
        return str(failure["signature"])
    return (
        "main-ci-failure-v1:"
        + hashlib.sha256(
            encode(
                [failure["workflow"], job, failure["test_id"], failure["error"]]
            ).encode()
        ).hexdigest()
    )


def failure_scope(failure: Mapping[str, Any]) -> str:
    if (test := failure["test_id"]) is not None:
        return "pytest_node" if "::" in test else "pytest_collection"
    return "workflow" if failure["job"] == "<workflow>" else "job"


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


def episode(
    failure: dict[str, Any],
    grouping: str,
    baseline: str | None,
    candidates: list[str],
    now: str,
) -> dict[str, Any]:
    return {
        "id": occurrence_key(failure),
        "signature": grouping,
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
    jobs = [
        job
        for job in attempt["jobs"]
        if same_job(failure, job["name"])
        and (
            job["conclusion"] == "success"
            or (nodeid is not None and job["conclusion"] == "failure")
        )
    ]
    return sorted(jobs, key=lambda job: (job["name"] != failure["job"], job["name"]))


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
        if (test := failure["test_id"]) is not None:
            proof = passes.get(job["id"])
            if proof is None:
                continue
            scope = failure_scope(failure)
            node = (
                proof["collected"].get(test) if scope == "pytest_collection" else test
            )
            if node is not None and (
                scope == "pytest_collection" or node in proof["nodes"]
            ):
                return {
                    **evidence,
                    "scope": scope,
                    "test_id": test,
                    "nodeid": node,
                    "job_id": job["id"],
                    "evidence_kind": proof["kind"],
                    "source": proof["source"],
                    **(
                        {"artifact_id": proof["artifact_id"]}
                        if "artifact_id" in proof
                        else {}
                    ),
                    **(
                        {"line": proof["nodes"][node]}
                        if proof["kind"] == "job_log"
                        else {}
                    ),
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
