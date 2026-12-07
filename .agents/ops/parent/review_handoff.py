"""One explicit handoff: runner completion, results, fixed targets and instruction."""

from __future__ import annotations

import os
import subprocess
from functools import partial
from pathlib import Path
from typing import Any

from issues import Issue
from issues.format import raw_section
from runtime.context import repo_root
from worker_logs.safety import Guard

from . import worker_followup, worker_notifications, worker_receipt
from .policy import (
    child_stopped,
    closing_issues,
    closing_references,
    digest,
    number,
    object_value,
)
from .session import ParentSession
from .work_targets import require_separate_self_prs, stopped_self_work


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


def formal_pr_checks(
    session: ParentSession,
    parent: Issue | None,
    work: set[int] | None,
    pr: dict[str, Any],
) -> tuple[set[int], list[str]]:
    from lib.ops_review import knowledge_records

    n, repo = pr["number"], session.gh.repo
    errors = []
    try:
        require_ready_pr(pr)
    except ValueError as exc:
        errors.append(str(exc))
    declared = closing_references(pr.get("body") or "", repo)
    issues = {i for r, i in declared if r == repo.casefold()}
    if any(r != repo.casefold() for r, _ in declared):
        errors.append(
            f"PR #{n}: PR body declares a closing target in another repository"
        )
    if pr.get("state") != "open" or pr.get("merged") or not issues:
        errors.append("review requires related open PRs")
    if work is not None and issues - work:
        errors.append(
            f"PR #{n}: closing Issues outside the current work targets: {sorted(issues - work)}"
        )
    if any(
        pr[side]["repo"]["full_name"].casefold() != repo.casefold()
        for side in ("head", "base")
    ):
        errors.append("review requires same-repository PRs")
    if parent is not None:
        try:
            require_separate_self_prs(parent, [pr], repo)
        except ValueError as exc:
            errors.append(str(exc))
    with session.gh.io_scope():
        scope, _ = knowledge_records.assess(repo_root(), repo, pr)
    if scope.records_only:
        errors.append(f"PR #{n}: knowledge records only; use merge-knowledge --prs {n}")
    return issues, errors


def creating_workers(
    row: dict[str, Any], issues: set[int], number: int, branch: str
) -> list[tuple[int, dict[str, Any]]]:
    workers = [
        (n, row["tasks"][str(n)])
        for n in sorted(issues)
        if row["tasks"].get(str(n), {}).get("delegated")
    ]
    if len(workers) > 1:
        raise ValueError(
            "PR has multiple creating workers; identify one before requesting review"
        )
    if any(
        task.get("agent") != "codex"
        or task["branch"] != branch
        or task.get("adopted_pr", number) != number
        for _, task in workers
    ):
        raise ValueError("PR does not belong to the registered creating Codex worker")
    return workers


def control_errors(
    session: ParentSession,
    parent: Issue,
    work: dict[int, Issue],
    related: set[int],
    pr: dict[str, Any],
    *,
    knowledge: bool,
) -> list[str]:
    errors = []
    tasks = session.row.get("tasks", {})
    for n in sorted(related | {parent.number}):
        item = parent if n == parent.number else work.get(n)
        if item is None:
            continue
        if "needs-human" in item.labels:
            errors.append(f"needs-human: issues/{n}")
        task = tasks.get(str(n), {})
        if (n in related or knowledge) and child_stopped(
            item.body, task.get("stopped", False)
        ):
            if (
                n == parent.number
                and n not in related
                and parent.children
                and stopped_self_work(task)
            ):
                continue
            errors.append(f"target_stopped: #{n}")
    if "needs-human" in {label["name"] for label in pr.get("labels", [])}:
        errors.append(f"needs-human: pulls/{pr['number']}")
    return errors


INSPECTION_ERRORS = (ValueError, OSError, subprocess.SubprocessError)


def verification_evidence(
    session: ParentSession, pr: dict[str, Any], issues: set[int]
) -> dict[str, Any]:
    n, head, body = pr["number"], pr["head"]["sha"], pr.get("body") or ""
    checks = None
    for child, _ in creating_workers(session.row, issues, n, pr["head"]["ref"]):
        checks = worker_receipt.received_verification(
            session.store, session.row, session.owner()["session"], child, n, head
        )
    guard = Guard()

    def safe_text(value: str) -> str:
        try:
            text = guard.sanitize(value).text
            session.public(text)
            return text
        except ValueError:
            return "公開用テキストの検査で詳細を省略。元の受領結果またはPR本文を参照。"

    report = (
        "\n".join(
            f"- {check['status']} — {safe_text(check['summary'])}" for check in checks
        )
        if checks
        else "対象HEADの構造化された検証結果は未確認。"
    )
    verification_headings = (
        "実行証拠",
        "検証",
        "検証結果",
        "テスト",
        "Verification",
        "Testing",
        "Tests",
    )
    sections = {
        heading: safe_text(content)
        for heading in (*verification_headings, "未確認事項", "未実施", "残課題")
        if (content := raw_section(body, heading))
    }
    pr_body = (
        "\n\n".join(
            f"### {heading}\n{content}" for heading, content in sections.items()
        )
        or "検証の節なし。レビュー資料のPR本文を参照。"
    )
    evidence = (
        f"PR #{n} / HEAD {head}\n\n"
        f"受領済みワーカー結果\n{report}\n\n"
        f"PR本文の記載\n{pr_body}"
    )
    return {
        "head": head,
        "body_sha256": digest(body),
        "text": evidence,
        "has_evidence": any(check["status"] == "passed" for check in checks or [])
        or any(heading in sections for heading in verification_headings),
    }


def preflight(
    session: ParentSession,
    operation: str,
    prs: list[int],
    planned: list[int],
    evidence: str | None,
) -> dict[str, Any]:
    from lib.ops_review.knowledge_evidence import inspect_evidence
    from lib.ops_review.knowledge_progression import inspect_pr, transfer_blockers
    from lib.ops_review.merge_gate_impl import registered
    from lib.ops_review.merge_gate_policy import auto_merge

    from .execution import observed_authorization
    from .worker_preflight import require_implementation

    if (
        not (prs or planned)
        or len(set(prs)) != len(prs)
        or len(set(planned)) != len(planned)
    ):
        raise ValueError("preflight requires unique --prs and/or --issues")
    for n in prs + planned:
        number(n)
    gh = session.gh
    gh.targeted_history = True
    knowledge = operation == "merge-knowledge"
    errors: list[str] = []
    if prs and not auto_merge(os.environ.get("AGENT_AUTO_MERGE")):
        errors.append("auto_merge_disabled")
    auth = None
    try:
        if session.row.get("status") != "active":
            raise ValueError("the parent has no active owner")
        auth = observed_authorization(session)
    except INSPECTION_ERRORS as exc:
        errors.append(str(exc))
    parent, work = None, {}
    try:
        parent, work = session.work_items()
        if outside := set(planned) - work.keys():
            errors.append(
                f"planned closing Issues outside the current work targets: {sorted(outside)}"
            )
    except INSPECTION_ERRORS as exc:
        errors.append(str(exc))
    previous = None
    if prs:
        try:
            previous = registered(
                session,
                prs,
                kind="knowledge_merge" if knowledge else "review_and_merge",
                allow_knowledge_transfer=not knowledge,
            )
        except INSPECTION_ERRORS as exc:
            errors.append(str(exc))
    proofs = {}
    if knowledge:
        try:
            if evidence is None:
                raise ValueError("knowledge acceptance evidence is required")
            proofs, diagnostics = inspect_evidence(evidence, prs)
            errors.extend(diagnostics)
        except INSPECTION_ERRORS as exc:
            errors.append(str(exc))
    rows = []
    linked: set[int] = set()
    transfers = []
    for n in sorted(prs):
        pr_errors: list[str] = []
        row: dict[str, Any] = {"number": n, "errors": pr_errors}
        rows.append(row)
        try:
            pr = object_value(gh.get(f"repos/{gh.repo}/pulls/{n}"))
            if pr.get("number") != n:
                raise ValueError("PR identity differs from request")
            row.update(
                head_sha=pr["head"]["sha"],
                base_ref=pr["base"]["ref"],
                base_sha=pr["base"]["sha"],
            )
            issues = closing_issues(pr.get("body") or "", gh.repo)
            related = issues
            if knowledge:
                entry, diagnostics = inspect_pr(
                    session, parent, work if parent else None, pr, proofs.get(n)
                )
                pr_errors.extend(diagnostics)
                if entry:
                    related = set(entry["related_issues"])
            else:
                issues, diagnostics = formal_pr_checks(
                    session, parent, set(work) if parent else None, pr
                )
                pr_errors.extend(diagnostics)
                try:
                    creating_workers(
                        session.row, issues & work.keys(), n, pr["head"]["ref"]
                    )
                except INSPECTION_ERRORS as exc:
                    pr_errors.append(str(exc))
            row["issues"] = sorted(issues)
            linked.update(issues & work.keys())
            if not knowledge and issues and pr.get("state") == "open":
                transfers.append(row)
            if planned and (unplanned := issues - set(planned)):
                pr_errors.append(f"unexpected closing Issues: {sorted(unplanned)}")
            if parent is not None:
                pr_errors.extend(
                    control_errors(
                        session, parent, work, related, pr, knowledge=knowledge
                    )
                )
            for child in sorted(issues & work.keys()):
                for check in (
                    partial(require_followup_ended, session.row, child),
                    partial(require_implementation, session, child, persist=False),
                ):
                    try:
                        check()
                    except INSPECTION_ERRORS as exc:
                        pr_errors.append(f"Issue #{child}: {exc}")
        except (*INSPECTION_ERRORS, KeyError, TypeError) as exc:
            pr_errors.append(str(exc))
    if parent is not None and linked:
        try:
            session.result_prs(parent, sorted(linked))
        except INSPECTION_ERRORS as exc:
            errors.extend(str(exc).splitlines())
    if transfers and previous is None:
        try:
            errors.extend(transfer_blockers(session, transfers))
        except INSPECTION_ERRORS as exc:
            errors.append(str(exc))
    if (
        planned
        and rows
        and (
            missing := set(planned) - {i for row in rows for i in row.get("issues", [])}
        )
    ):
        errors.append(
            f"planned closing Issues not declared by selected PRs: {sorted(missing)}"
        )
    return {
        "ready": not errors and not any(row["errors"] for row in rows),
        "operation": operation,
        "authorization": auth,
        "work_issues": sorted(work),
        "existing_progression": previous,
        "errors": errors,
        "prs": rows,
    }


def request(
    session: ParentSession,
    prs: list[int],
    instruction: str | None,
    reason: str | None,
    *,
    review_selection: dict[str, Any],
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    session.gh.targeted_history = True
    session.agreed()
    from lib.ops_review.knowledge_progression import transfer_blockers
    from lib.ops_review.merge_gate_impl import registered

    previous = registered(session, prs, allow_knowledge_transfer=True)
    if previous:
        return _acknowledge_reviewed_worker_results(session, previous)
    parent, children = session.work_items()
    targets = set(children)
    linked: set[int] = set()
    proofs: dict[int, dict[str, Any]] = {}
    entries = []
    for n in prs:
        pr = object_value(session.gh.get(f"repos/{session.gh.repo}/pulls/{n}"))
        if pr.get("number") != n:
            raise ValueError("PR identity differs from request")
        issues, errors = formal_pr_checks(session, parent, targets, pr)
        if errors:
            raise ValueError("\n".join(errors))
        proofs[n] = verification_evidence(session, pr, issues)
        linked.update(issues)
        entries.append(
            {"number": n, "issues": sorted(issues), "head_sha": pr["head"]["sha"]}
        )
    if errors := transfer_blockers(session, entries):
        raise ValueError("\n".join(errors))
    for child in sorted(linked):
        require_followup_ended(session.row, child)
        runner_ended(session, child)
    from lib.ops_review.merge_gate_impl import register

    result = register(
        session,
        prs,
        instruction,
        reason,
        review_selection,
        options or {},
        verification=proofs,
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
        raise ValueError(f"#{child}: worker follow-up is active; use receive-worker")
