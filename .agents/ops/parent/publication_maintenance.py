"""Retry retained publication work independently of the parent session."""

from __future__ import annotations

import fcntl
import os
import re
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from decision_logs.navigation import ROOT, missing_worker_navigation
from worker_logs.journal import PublicationError, atomic, decode, locked, require
from worker_logs.lifecycle import record_exit
from worker_logs.ownership import publication_owner
from worker_logs.publication import Publisher as GitTransport
from worker_logs.reconciliation import (
    RemainingPublication,
    continue_workers,
    remaining_worker_publications,
)
from worker_logs.safety import Guard
from worker_logs.schema import sha

from .log_publication import publish_decision_boundary
from .publication_deadline import PublicationBudgetExpired, publication_budget
from .publication_inventory import decision_inventory
from .state import Store

FAILURES = (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError)
SWEEP_BUDGET_SECONDS = 120
REPORT_FIELDS = ("status", "stage", "parent", "checked", "total", "error", "updated_at")


def failure(exc: Exception) -> str:
    return str(exc) if isinstance(exc, PublicationError) else "publication_failed"


def report_path(repo: str, directory: Path, parent: int | None) -> Path:
    scope = f"parent-{parent}" if parent is not None else "sweep"
    return (
        directory
        / "publication-maintenance"
        / sha(repo.casefold().encode())
        / (scope + ".json")
    )


def read_report(path: Path) -> dict[str, Any] | None:
    require(
        not any(p.is_symlink() for p in (path, *path.parents)),
        "private_storage_symlink",
    )
    try:
        report = decode(path.read_bytes())
    except FileNotFoundError:
        return None
    require(
        report.get("version") == 1
        and set(REPORT_FIELDS) <= report.keys()
        and isinstance(report.get("parent_errors"), dict),
        "journal_invalid",
    )
    return report


def public_report(report: dict[str, Any], parent: int | None = None) -> dict[str, Any]:
    value = {field: report[field] for field in REPORT_FIELDS}
    if "checked_this_run" in report:
        value["checked_this_run"] = report["checked_this_run"]
    value["unchecked"] = (
        report["total"] - report["checked"] if report["total"] is not None else None
    )
    if parent is not None and (error := report["parent_errors"].get(str(parent))):
        value["parent_error"] = error
    if report.get("previous_failure"):
        value["previous_failure"] = report["previous_failure"]
    Guard().check(value)
    return value


def observed_report(path: Path) -> dict[str, Any] | None:
    report = read_report(path)
    if report is None or report["status"] != "running":
        return report
    # A manual abort or host shutdown can leave a receipt without ExecStopPost.
    # Check for a live writer without taking the publication lock or writing.
    try:
        fd = os.open(path.with_suffix(".run.lock"), os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        report.update(status="failed", error="maintenance_interrupted")
        return report
    with os.fdopen(fd, "rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return report
        report = read_report(path)
        if report is not None and report["status"] == "running":
            report.update(status="failed", error="maintenance_interrupted")
        return report


def status(repo: str, directory: Path, parent: int) -> dict[str, Any]:
    """Read receipts without running maintenance or consulting the live unit."""
    result = {}
    for key, target in (("sweep", None), ("targeted", parent)):
        try:
            report = observed_report(report_path(repo, directory, target))
            if report is not None:
                result[key] = public_report(report, parent)
        except FAILURES:
            result[key] = {"status": "failed", "error": "maintenance_state_unavailable"}
    return result


def new_report(invocation: str | None) -> dict[str, Any]:
    return {
        "version": 1,
        "invocation": invocation,
        "status": "running",
        "stage": "registry",
        "parent": None,
        "checked": 0,
        "checked_this_run": 0,
        "checked_owners": {},
        "total": None,
        "error": None,
        "parent_errors": {},
        "updated_at": datetime.now(UTC).isoformat(),
    }


def save_report(path: Path, report: dict[str, Any]) -> None:
    report["updated_at"] = datetime.now(UTC).isoformat()
    atomic(path, report)


def record_service_exit(
    repo: str, directory: Path, invocation: str, service_result: str
) -> dict[str, Any] | None:
    """Complete the same systemd invocation after ExecStart is terminated."""
    if not re.fullmatch(r"[a-f0-9]{32}", invocation) or not re.fullmatch(
        r"[a-z][a-z-]{0,39}", service_result
    ):
        raise ValueError(
            "maintenance service exit requires systemd invocation and result"
        )
    path = report_path(repo, directory, None)
    with locked(path):
        report = read_report(path) or new_report(invocation)
        if report["invocation"] != invocation or report["status"] != "running":
            return None
        reason = (
            "maintenance_completion_unconfirmed"
            if service_result == "success"
            else f"service_{service_result.replace('-', '_')}"
        )
        report.update(status="failed", error=reason)
        save_report(path, report)
        return public_report(report)


def recover_parent(
    repo: str,
    store: Store,
    root: Path,
    parent: int,
    owner: dict[str, Any],
    stage: Callable[[str], None],
    *,
    refresh_navigation: bool = False,
) -> dict[str, Any]:
    current = publication_owner(
        store, repo, parent, owner["session"], owner["generation"]
    )
    error = None
    pending = None
    directory = store.directory
    cache = report_path(repo, directory, None).with_name("inventory") / f"{parent}.json"

    def decisions_remaining() -> RemainingPublication | None:
        return decision_inventory(
            repo,
            parent,
            state_dir=directory,
            cache_path=cache,
            on_miss=lambda: stage("inventory"),
        )

    def worker_action(item: dict[str, Any]) -> bool:
        return item["state"] in {"captured", "ready", "pending"} or (
            item["state"] == "blocked"
            and "journal_reason" not in item
            and "next_action" not in item
        )

    try:
        workers = remaining_worker_publications(repo, parent, state_dir=directory)
        pending = list(workers)
        attempted = any(worker_action(item) for item in workers)
        if attempted:
            stage("worker_logs")
            logs = continue_workers(
                repo, parent, state_dir=directory, owner_check=current
            )
            error = next((log["error"] for log in logs if log.get("error")), None)
            pending = remaining_worker_publications(repo, parent, state_dir=directory)
        decision = decisions_remaining()
        if decision:
            pending.append(decision)
        refresh = refresh_navigation and (
            decision is None or decision["stage"] == "readme_refresh_required"
        )
        if (
            refresh
            or decision
            and "journal_reason" not in decision
            and "next_action" not in decision
        ):
            attempted = True
            stage("decision_logs")
            decisions = publish_decision_boundary(
                repo,
                parent,
                state_dir=store.directory,
                root=root,
                retry=refresh,
                owner_check=current,
            )
            error = error or decisions.get("error")
            decision = decisions_remaining()
            if pending and pending[-1]["kind"] == "decision_log":
                pending.pop()
            if decision:
                pending.append(decision)
        error = error or next(
            (item["error"] for item in pending if item.get("error")), None
        )
        if owner["status"] == "ended" and attempted:
            stage("publication_exit")
            record_exit(
                repo,
                parent,
                owner["generation"],
                "ended",
                state_dir=store.directory,
                root=root,
                publication_error=error,
                owner_check=current,
            )
    except FAILURES as exc:
        error = error or failure(exc)
    return {"parent": parent, "remaining": pending, "error": error}


def maintain(repo: str, store: Store, root: Path, parent: int | None) -> dict[str, Any]:
    try:
        with publication_budget(SWEEP_BUDGET_SECONDS):
            return _maintain(repo, store, root, parent)
    except PublicationBudgetExpired:
        # A competing process can hold the sweep lock before our first receipt.
        report = new_report(None)
        report.update(status="partial", error="maintenance_budget_exhausted")
        return {"checked": 0, "remaining": [], "maintenance": public_report(report)}


def pending_navigation(root: Path, path: Path) -> frozenset[int]:
    transport = GitTransport(root, path)
    if b"origin" not in transport.git("remote").splitlines():
        return frozenset()
    head = transport.main()
    raw = transport.git("ls-tree", "-r", "-z", "--name-only", head, "--", ROOT)
    return missing_worker_navigation(frozenset(raw.decode().rstrip("\0").split("\0")))


def _maintain(
    repo: str, store: Store, root: Path, parent: int | None
) -> dict[str, Any]:
    path = report_path(repo, store.directory, parent)
    # Serialize sweeps of the same scope. The exit hook takes only the short
    # report lock, so it can record systemd's result even after a hard kill.
    with locked(path.with_suffix(".run.json")):
        with locked(path):
            previous = read_report(path)
            report = new_report(os.environ.get("INVOCATION_ID"))
            if previous and previous["status"] == "running":
                previous.update(status="failed", error="maintenance_interrupted")
            if previous and previous["checked"] != previous["total"]:
                for field in (
                    "checked",
                    "total",
                    "parent",
                    "checked_owners",
                    "parent_errors",
                ):
                    if field in previous:
                        report[field] = previous[field]
            if previous and previous["error"]:
                previous.pop("previous_failure", None)
                report["previous_failure"] = public_report(previous)
            save_report(path, report)

        def stage(name: str) -> None:
            with locked(path):
                report["stage"] = name
                save_report(path, report)

        results = []
        try:
            with store.snapshot():
                owners = {
                    int(key.rpartition("#")[2]): row
                    for key, row in store.ownership_index().items()
                    if key.rpartition("#")[0] == repo.casefold()
                    and (parent is None or key == f"{repo.casefold()}#{parent}")
                }
            order = sorted(
                owners,
                key=lambda n: (
                    owners[n]["status"] not in {"active", "handoff_pending"},
                    -n,
                ),
            )
            # Only unfinished sweeps carry a checkpoint into the next run.
            # An owner change invalidates that parent's completed check.
            identities = {
                str(n): [owner["generation"], owner["status"], owner["session"]]
                for n, owner in owners.items()
            }
            if previous and previous["checked"] != previous["total"]:
                report["checked_owners"] = {
                    n: identity
                    for n, identity in previous.get("checked_owners", {}).items()
                    if identities.get(n) == identity
                }
                report["parent_errors"] = {
                    n: error
                    for n, error in previous["parent_errors"].items()
                    if n in report["checked_owners"]
                }
            if (
                previous
                and previous["checked"] != previous["total"]
                and previous["parent"] in owners
            ):
                # An interrupted parent can use the first slot next time.
                # Rotate past it after an entire pass with no progress.
                pivot = order.index(previous["parent"])
                if (
                    not previous.get("checked_this_run", previous["checked"])
                    or previous["stage"] == "finished"
                ):
                    pivot += 1
                order = order[pivot:] + order[:pivot]
            report["total"] = len(order)
            report["checked"] = len(report["checked_owners"])
            stage("navigation_inventory")
            navigation = pending_navigation(root, path) if order else frozenset()
            for n in order:
                if str(n) in report["checked_owners"]:
                    continue
                report["parent"] = n
                report["stage"] = "inventory"
                result = recover_parent(
                    repo,
                    store,
                    root,
                    n,
                    owners[n],
                    stage,
                    refresh_navigation=n in navigation,
                )
                if result["remaining"] or result["error"]:
                    results.append(result)
                if result["error"]:
                    report["parent_errors"][str(n)] = result["error"]
                report["checked_owners"][str(n)] = identities[str(n)]
                report["checked"] += 1
                report["checked_this_run"] += 1
                with locked(path):
                    save_report(path, report)
            if report["parent_errors"]:
                report.update(status="failed", error="publication_failed")
            else:
                report.update(status="completed", error=None)
            report["stage"] = "finished"
        except PublicationBudgetExpired:
            report.update(status="partial", error="maintenance_budget_exhausted")
        except FAILURES as exc:
            report.update(status="failed", error=failure(exc))
            raise
        finally:
            if report["status"] != "running":
                report.pop("previous_failure", None)
                with locked(path):
                    save_report(path, report)
    return {
        "checked": report["checked"],
        "remaining": results,
        "maintenance": public_report(report),
    }
