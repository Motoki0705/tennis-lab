"""Validate worker reports and continuation evidence."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from lib.agent_events import parse_json

PREFIX = "PARENT_RESULT"
JOB = re.compile(r"(?:0-[0-9]{19}_[0-9TZ-]+_[0-9]+|[0-9]+_[0-9]+)_[A-Za-z0-9._-]+\.job")
LOCAL_JOB = re.compile(r"[0-9]{8}T[0-9]{6}Z_[0-9a-f]{12}_[A-Za-z0-9._-]+")
MAX_LOCAL_JOB_LEN = 200
HEAD = re.compile(r"[0-9a-f]{40}")
REPORTED_TERMINALS = frozenset({"done", "needs_parent"})
TERMINAL_STATES = REPORTED_TERMINALS | {"error", "runtime_failed"}
PUBLIC_REASONS = frozenset(
    {
        "automatic_resume_limit",
        "automatic_resume_refused",
        "capacity_blocked",
        "event_already_consumed",
        "followup_controller_lost",
        "legacy_ci_wait",
        "monitor_exited_before_terminal",
        "monitor_start_failed",
        "rejected_before_start",
        "runtime_unconfirmed",
        "worker_runtime_failed",
        "worker_stopped",
    }
)


def has_resumable_session(record: dict[str, Any]) -> bool:
    runtime = record.get("runtime")
    session = runtime.get("session_id") if isinstance(runtime, dict) else None
    return (
        isinstance(session, str)
        and bool(session.strip())
        and not record.get("recovery_error")
    )


def notice_reason(reason: str | None) -> str | None:
    if reason is None:
        return None
    code = reason.partition(":")[0]
    return code if code in PUBLIC_REASONS else "details_in_worker_result"


def is_valid_local_job_id(job: Any) -> bool:
    return (
        isinstance(job, str)
        and len(job) <= MAX_LOCAL_JOB_LEN
        and ".." not in job
        and bool(LOCAL_JOB.fullmatch(job))
    )


def parse_report(text: str) -> dict[str, Any]:
    lines = text.rstrip().splitlines()
    marked = [i for i, line in enumerate(lines) if line.lstrip().startswith(PREFIX)]
    if len(marked) != 1:
        raise ValueError(f"{PREFIX}: expected exactly one declaration")
    if marked[0] != len(lines) - 1 or not lines[-1].startswith(PREFIX + " "):
        raise ValueError(f"{PREFIX}: declaration must be the final unindented line")
    try:
        report = parse_json(lines[-1][len(PREFIX) + 1 :])
    except (RecursionError, ValueError) as exc:
        raise ValueError(f"{PREFIX}: invalid JSON") from exc
    if (
        not isinstance(report, dict)
        or type(report.get("schema_version")) is not int
        or report["schema_version"] not in (1, 2)
    ):
        raise ValueError(f"{PREFIX}: invalid fields or schema_version")
    fields = {"schema_version", "state", "wait"}
    if report["schema_version"] == 2:
        fields |= {"pr", "head", "verification"}
    if set(report) != fields:
        raise ValueError(f"{PREFIX}: invalid fields")
    if report["schema_version"] == 2:
        _validate_evidence(report)
    state, wait = report["state"], report["wait"]
    if isinstance(state, str) and state in REPORTED_TERMINALS and wait is None:
        return report
    if state != "waiting":
        raise ValueError(f"{PREFIX}: invalid state or wait")
    validate_wait(wait, legacy=report["schema_version"] == 1)
    return report


def validate_wait(wait: Any, *, legacy: bool = False) -> None:
    if not isinstance(wait, dict):
        raise ValueError(f"{PREFIX}: invalid state or wait")
    if wait.get("kind") == "queue":
        _validate_job_ids(
            wait,
            lambda job: isinstance(job, str) and bool(JOB.fullmatch(job)),
            "queue requires unique training-queue job_ids",
        )
    elif wait.get("kind") == "local":
        _validate_job_ids(
            wait,
            is_valid_local_job_id,
            "local requires unique local job_ids",
        )
    elif wait.get("kind") == "ci" and legacy:
        _validate_legacy_ci(wait)
    else:
        raise ValueError(f"{PREFIX}: unknown wait kind")


def _validate_evidence(report: dict[str, Any]) -> None:
    head, pr = report["head"], report["pr"]
    if head is not None and (not isinstance(head, str) or not HEAD.fullmatch(head)):
        raise ValueError(f"{PREFIX}: head must be a full commit SHA or null")
    if pr is not None and (type(pr) is not int or pr < 1 or head is None):
        raise ValueError(f"{PREFIX}: pr requires a positive number and full head")
    validate_verification(report["verification"])


def validate_verification(checks: Any) -> None:
    if not isinstance(checks, list) or any(
        not isinstance(check, dict)
        or set(check) != {"status", "summary"}
        or check["status"] not in ("passed", "failed", "not_run")
        or not isinstance(check["summary"], str)
        or not check["summary"].strip()
        for check in checks
    ):
        raise ValueError(f"{PREFIX}: invalid verification")


def validate_successful_verification(checks: Any) -> None:
    validate_verification(checks)
    statuses = {check["status"] for check in checks}
    if "passed" not in statuses or "failed" in statuses:
        raise ValueError("blocker fix requires successful verification")


def _validate_legacy_ci(wait: dict[str, Any]) -> None:
    fields = {"kind", "pr", "head", "resume_on_success"}
    if wait.get("resume_on_success") is True:
        fields.add("next_step")
    if (
        set(wait) != fields
        or type(wait["pr"]) is not int
        or wait["pr"] < 1
        or not isinstance(wait["head"], str)
        or not HEAD.fullmatch(wait["head"])
        or type(wait["resume_on_success"]) is not bool
        or (
            "next_step" in wait
            and (
                not isinstance(wait["next_step"], str) or not wait["next_step"].strip()
            )
        )
    ):
        raise ValueError(f"{PREFIX}: invalid saved CI wait")


def _validate_job_ids(
    wait: dict[str, Any], valid_id: Callable[[Any], bool], message: str
) -> None:
    jobs = wait.get("job_ids")
    if (
        set(wait) != {"kind", "job_ids"}
        or not isinstance(jobs, list)
        or not jobs
        or any(not valid_id(job) for job in jobs)
        or len(set(jobs)) != len(jobs)
    ):
        raise ValueError(f"{PREFIX}: {message}")
