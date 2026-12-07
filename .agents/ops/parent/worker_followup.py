"""Durable state of a manual worker's turns and CLI-owned follow-ups."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, cast

from dispatcher.runtime import alive, process_identity
from herdr_labels.coordination import owner_token

from . import notification_owners, worker_notifications, worker_result
from .policy import digest

ACTIVE = ("running", "waiting", "resuming")
RESUME_LIMIT = 10


def event_key(wait: dict[str, Any]) -> str:
    kind = wait["kind"]
    if kind == "ci":
        # A saved automatic launch admitted by the previous generation may
        # still need to roll back the exact CI event it reserved.
        return str(digest([kind, wait["pr"], wait["head"]]))
    if kind in ("queue", "local"):
        return str(digest([kind, sorted(wait["job_ids"])]))
    raise ValueError(f"unknown wait kind: {kind}")


def current(task: dict[str, Any]) -> dict[str, Any] | None:
    record = task.get("manual_followup")
    if record is None:
        return None
    if not isinstance(record, dict):
        raise ValueError("invalid manual worker follow-up record")
    if record["delegation_id"] != task.get("delegation_id"):
        return None
    return cast(dict[str, Any], record)


def for_run(
    task: dict[str, Any], directories: list[Path], index: int
) -> dict[str, Any] | None:
    history = task.get("manual_followup_history", {})
    if not isinstance(history, dict):
        raise ValueError("invalid manual worker follow-up history")
    latest = current(task)
    matches = []
    first = directories[index]
    successors = {str(path) for path in directories[index:]}
    for record in [latest, *history.values()]:
        if record is None:
            continue
        if not isinstance(record, dict):
            raise ValueError("invalid saved manual worker follow-up")
        end = record.get("run_dir")
        if (
            record.get("delegation_id") != task["delegation_id"]
            or end not in successors
        ):
            continue
        members = record.get("run_dirs")
        # Older records only name the first and current directories. Automatic
        # resumes are contiguous while that follow-up owns the worker.
        if members is None:
            belongs = end == str(first) or any(
                path.name == record["id"] for path in directories[: index + 1]
            )
        else:
            if (
                not isinstance(members, list)
                or any(not isinstance(path, str) for path in members)
                or end not in members
            ):
                raise ValueError("invalid manual follow-up run directories")
            belongs = str(first) in members
        if belongs:
            matches.append(record)
    if len(matches) > 1:
        raise ValueError("ambiguous manual worker follow-up")
    return matches[0] if matches else None


def same_owner(row: dict[str, Any], record: dict[str, Any]) -> bool:
    return (
        row.get("status") == "active"
        and row.get("session") == record["owner"]
        and row.get("generation") == record["generation"]
    )


def inherited_owner(row: dict[str, Any], record: dict[str, Any]) -> bool:
    return row.get("status") == "active" and notification_owners.matches(
        notification_owners.sources(row),
        {"owner": owner_token(record["owner"]), "generation": record["generation"]},
    )


def check_admission(
    row: dict[str, Any], task: dict[str, Any], automatic: str | None
) -> None:
    record = current(task)
    if automatic is not None:
        if (
            record is None
            or record["id"] != automatic
            or record["state"] != "resuming"
            or record["process"] != process_identity(os.getpid())
            or not same_owner(row, record)
        ):
            raise ValueError("automatic worker resume no longer owns its reservation")
    elif record and record["state"] in ACTIVE and same_owner(row, record):
        raise ValueError(
            "worker follow-up is active; use receive-worker or stop-worker"
        )


def reserve(
    row: dict[str, Any],
    task: dict[str, Any],
    directory: Path,
    automatic: str | None,
    phase: str,
) -> None:
    record = current(task)
    if automatic is None:
        if record is not None:
            task.setdefault("manual_followup_history", {})[record["id"]] = record
        # Keep consumed events from earlier series for deduplication.
        resumptions = list(record["resumptions"]) if record else []
        record = {
            "id": directory.name,
            "delegation_id": task["delegation_id"],
            "owner": row["session"],
            "generation": row["generation"],
            "resumptions": resumptions,
            "resumptions_at_start": len(resumptions),
            "wait": None,
            "monitor_started": False,
            "run_dirs": [],
        }
        task["manual_followup"] = record
    assert record is not None
    if automatic is not None:
        # Reserve the event together with the slot and turn. A confirmed
        # pre-start rejection releases it with the rest of the reservation.
        record["resumptions"].append(event_key(record["wait"]))
    if "run_dirs" in record:
        record["run_dirs"].append(str(directory))
    record.update(
        state="running",
        run_dir=str(directory),
        process=process_identity(os.getpid()),
        phase=phase,
        reason=None,
    )


def finish(record: dict[str, Any], directory: Path, exit_code: int) -> int:
    if record["state"] != "running" or record["run_dir"] != str(directory):
        raise ValueError("worker follow-up changed before reading the final report")
    if exit_code:
        record.update(state="runtime_failed", reason="worker_runtime_failed", wait=None)
        return exit_code
    try:
        result = worker_result.parse_report(
            (directory / "final.md").read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        record.update(state="error", reason=str(exc), wait=None)
        return 2
    wait = result["wait"]
    if wait and wait["kind"] == "ci":
        record.update(state="needs_parent", wait=wait, reason="legacy_ci_wait")
    else:
        record.update(state=result["state"], wait=wait, reason=None)
    return 0


def terminal_notice(
    row: dict[str, Any],
    record: dict[str, Any] | None,
    child: int,
    worker: str,
    *,
    recovered: bool = False,
) -> dict[str, Any] | None:
    if (
        record is not None
        and record["run_dir"] is not None
        and record["state"] in worker_result.TERMINAL_STATES
        and (inherited_owner(row, record) if recovered else same_owner(row, record))
        and not row.get("dispatch")
    ):
        return worker_notifications.record(row, record, child, worker)
    return None


def finish_orphan(record: dict[str, Any], directory: Path, exit_code: int) -> None:
    if record["state"] == "running":
        finish(record, directory, exit_code)
    if record["state"] in ACTIVE:
        # Retain the job request, any observation, and the spent resume events.
        record.update(state="needs_parent", reason="followup_controller_lost")


def reject_reserved_launch(
    record: dict[str, Any],
    directory: Path,
    previous: Path | None,
    *,
    automatic: bool,
    reason: str,
) -> None:
    if record["run_dir"] != str(directory):
        raise ValueError("worker follow-up changed before rejecting its launch")
    if automatic:
        if record["resumptions"][-1:] != [event_key(record["wait"])]:
            raise ValueError("automatic resume event does not match the rejected turn")
        record["resumptions"].pop()
    if "run_dirs" in record:
        record["run_dirs"].remove(str(directory))
    record["run_dir"] = str(previous) if previous is not None else None
    if record["reason"] != "worker_stopped":
        state = "needs_parent" if automatic or reason == "capacity_blocked" else "error"
        record.update(state=state, reason=reason)


def stop(task: dict[str, Any], directory: Path) -> dict[str, Any] | None:
    record = current(task)
    if (
        record is not None
        and record["run_dir"] == str(directory)
        and record["state"] in ACTIVE
    ):
        record.update(state="needs_parent", reason="worker_stopped")
        return record
    return None


def automatic_resume_count(record: dict[str, Any]) -> int:
    # Old series keep their cumulative count until the next manual launch.
    resumptions_at_start: int = record.get("resumptions_at_start", 0)
    return len(record["resumptions"]) - resumptions_at_start


def public_view(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": record["id"],
        "state": record["state"],
        "auto_resumes": automatic_resume_count(record),
        "wait": record["wait"],
        "reason": record["reason"],
        "observation": record.get("observation"),
    }


def live(record: dict[str, Any]) -> bool:
    identity = record["process"]
    return identity is not None and alive(identity)
