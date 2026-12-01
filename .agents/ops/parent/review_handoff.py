"""One explicit handoff: runner completion, results, fixed targets and instruction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from runtime.context import repo_root

from . import worker_followup, worker_notifications
from .policy import closing_issues, object_value
from .session import ParentSession


def require_ready_pr(pr: dict[str, Any]) -> None:
    number = pr["number"]
    draft = pr.get("draft")
    if draft is True:
        raise ValueError(
            f"PR #{number} is a draft. Mark it ready for review before using review-request."
        )
    if draft is not False:
        raise ValueError(f"PR #{number}: draft status is unavailable")


def runner_ended(session: ParentSession, child: int, *, persist: bool = True) -> None:
    task = session.worker_task(child)
    if not task.get("delegated"):
        return
    from .development import Runtime, managed, worker_jobs

    dispatch = managed(session.row)
    expected_task: str
    if dispatch:
        if task.get("worker_ended", {}).get("delegation_id") == task.get(
            "delegation_id"
        ):
            return
        jobs = worker_jobs(dispatch, child, session.worker)
        if not jobs or jobs[-1]["delegation_id"] != task["delegation_id"]:
            raise ValueError("no runtime for the current delegation")
        job = jobs[-1]
        directories = [Path(job["directory"]) / "runtime"]
        runner = Path(job["runner"])
        expected_task = job["task_id"]
    else:
        from .manual_workers import RUNNER, current_runs, validate_run

        directories = current_runs(session, task)
        for directory in directories:
            validate_run(task, directory)
        runner = RUNNER
        expected_task = task["delegation_id"]
    runtime = Runtime(runner)
    with session.gh.io_scope():
        for directory in directories:
            proof = runtime.inspect(directory)
            contract = object_value(proof["record"].get("contract"))
            if (
                not runtime.ended(proof)
                or contract.get("task_id") != expected_task
                or Path(contract.get("cwd", "")).resolve()
                != Path(task["worktree"]).resolve()
                or contract.get("branch") != task["branch"]
            ):
                raise ValueError(
                    f"#{child}: runner completion does not match the current delegation"
                )
    if task.get("worker_ended", {}).get("delegation_id") == task["delegation_id"]:
        return
    if not persist:
        return
    task["worker_ended"] = {
        "delegation_id": task["delegation_id"],
        "evidence": "Common runner confirmed termination and cleanup.",
    }
    session.store.save()


def request(
    session: ParentSession,
    prs: list[int],
    instruction: str,
    evidence: str,
    reason: str | None,
    *,
    review_selection: dict[str, Any],
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    session.gh.targeted_history = True
    session.agreed()
    from lib.ops_review import knowledge_records
    from lib.ops_review.merge_gate_impl import registered

    previous = registered(session, prs, allow_knowledge_transfer=True)
    if previous:
        return _acknowledge_reviewed_worker_results(session, previous)
    parent, children = session.work_items()
    targets = set(children)
    linked: set[int] = set()
    for n in prs:
        pr = object_value(session.gh.get(f"repos/{session.gh.repo}/pulls/{n}"))
        from .work_targets import require_separate_self_prs

        if pr.get("number") != n:
            raise ValueError("PR identity differs from request")
        require_ready_pr(pr)
        with session.gh.io_scope():
            scope, _ = knowledge_records.assess(repo_root(), session.gh.repo, pr)
        if scope.records_only:
            raise ValueError(
                f"PR #{n}: knowledge records only; use merge-knowledge --prs {n}"
            )
        require_separate_self_prs(parent, [pr], session.gh.repo)
        relevant = closing_issues(pr.get("body") or "", session.gh.repo) & targets
        if not relevant or pr.get("state") != "open":
            raise ValueError("review requires related open PRs")
        linked.update(relevant)
    for child in sorted(linked):
        require_followup_ended(session.row, child)
        runner_ended(session, child)
    session.record_results(sorted(linked), evidence)
    from lib.ops_review.merge_gate_impl import register

    result = register(
        session, prs, instruction, reason, review_selection, options or {}
    )
    return _acknowledge_reviewed_worker_results(session, result)


def _acknowledge_reviewed_worker_results(
    session: ParentSession, result: dict[str, Any]
) -> dict[str, Any]:
    """Use the creating-worker source frozen into the registered review request."""
    row = session.owner()
    if not worker_notifications.pending(row, session.session):
        return result
    from .manual_workers import current_runs

    request = next(
        item["request"]
        for item in row["reviews"]
        if item["request"].get("review_run_id") == result["review_run_id"]
    )
    handled = []
    for pr in request["prs"]:
        worker = pr.get("worker")
        if not worker or worker["kind"] != "manual" or worker.get("source") is None:
            continue
        child = worker["child"]
        task = row["tasks"].get(str(child), {})
        if task.get("delegation_id") != worker["delegation_id"]:
            continue
        source = Path(worker["source"]["directory"])
        directories = current_runs(session, task)
        if source not in directories:
            continue
        followup = worker_followup.for_run(task, directories, directories.index(source))
        identifier = worker_notifications.for_run(
            row, session.session, child, "primary", followup, source
        )
        if worker_notifications.mark_handled(row, session.session, identifier):
            handled.append(identifier)
    if handled:
        session.store.save()
        return {**result, "acknowledged_worker_results": handled}
    return result


def require_followup_ended(row: dict[str, Any], child: int) -> None:
    task = row.get("tasks", {}).get(str(child), {})
    followup = worker_followup.current(task)
    if (
        followup
        and followup["state"] in worker_followup.ACTIVE
        and worker_followup.same_owner(row, followup)
    ):
        raise ValueError(f"#{child}: worker follow-up is active; use wait-worker")
