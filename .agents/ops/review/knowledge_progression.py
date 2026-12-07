"""Register the parent's evidence and targets for a records-only merge."""

from __future__ import annotations

import uuid
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any

from issues import Issue
from lib.ops_review import knowledge_evidence, knowledge_records
from lib.ops_review.merge_gate_impl import (
    controller_lock,
    dependency_numbers,
    knowledge_states,
    registered,
    state_path,
)
from lib.ops_review.progression import (
    KNOWLEDGE_MERGE,
    new_state,
    read,
    read_progression_state,
    save,
)
from lib.ops_review.review_locks import pr_lease
from parent.execution import authorization
from parent.policy import closing_issues, closing_references, object_value
from parent.review_handoff import (
    INSPECTION_ERRORS,
    require_followup_ended,
    runner_ended,
)
from parent.work_targets import require_separate_self_prs
from runtime.context import repo_root

if TYPE_CHECKING:
    from lib.ops_review.progression_backend import LiveBackend
    from parent.github import GitHub
    from parent.session import ParentSession

PRE_MERGE_STAGES = {"gate_wait", "dependency_wait"}


def related_targets(
    gh: GitHub, pr: dict[str, Any], closing: set[int], work: set[int]
) -> tuple[set[int], int | None]:
    n = pr["number"]
    if closing - work:
        raise ValueError(
            f"PR #{n}: closing Issues outside the current work targets: {sorted(closing - work)}"
        )
    refs = knowledge_records.references(pr.get("body") or "", gh.repo)
    linked = (refs | closing) & work
    mentioned_prs = refs - work - {n}
    implementations = []
    if linked and mentioned_prs:
        for candidate in gh.pulls(linked):
            if candidate["number"] in mentioned_prs:
                issues = closing_issues(candidate.get("body") or "", gh.repo) & linked
                if issues:
                    implementations.append((candidate, issues))
    if closing:
        if implementations:
            raise ValueError(f"PR #{n}: a companion knowledge PR cannot close Issues")
        return closing, None
    if len(implementations) != 1:
        raise ValueError(f"PR #{n}: reference the work Issue and its implementation PR")
    implementation, issues = implementations[0]
    if (
        implementation.get("state") != "open"
        and implementation.get("merged") is not True
    ):
        raise ValueError(
            f"PR #{n}: referenced implementation PR is neither open nor merged"
        )
    return issues, implementation["number"]


def inspect_pr(
    session: ParentSession,
    parent: Issue | None,
    items: dict[int, Issue] | None,
    pr: dict[str, Any],
    proof: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Check records, evidence and closing scope independently when observable."""
    root, repo, n = repo_root(), session.gh.repo, pr["number"]
    errors = []
    ready = (
        pr.get("state") == "open"
        and pr.get("draft") is False
        and pr["base"]["ref"] == "main"
    )
    if not ready:
        errors.append(f"PR #{n}: knowledge merge requires an open ready PR to main")
    if parent is not None:
        try:
            require_separate_self_prs(parent, [pr], repo)
        except ValueError as exc:
            errors.append(str(exc))
    declared = closing_references(pr.get("body") or "", repo)
    closing = {issue for name, issue in declared if name == repo.casefold()}
    if any(name != repo.casefold() for name, _ in declared):
        errors.append("PR body declares a closing target in another repository")
    verified = None
    with session.gh.io_scope():
        scope, comparison = knowledge_records.assess(root, repo, pr)
        if comparison is None:
            errors.append(
                f"PR #{n}: {scope.reason}; use the formal review path for ordinary PRs"
            )
        else:
            if ready:
                try:
                    closing = knowledge_records.closing_targets(
                        session.gh.detached(),
                        root,
                        pr,
                        head=comparison.head,
                        base=comparison.base,
                    )
                except INSPECTION_ERRORS as exc:
                    errors.append(str(exc))
            if proof is not None:
                try:
                    verified = knowledge_evidence.bind(root, pr, comparison, proof)
                except INSPECTION_ERRORS as exc:
                    errors.append(str(exc))
        if verified is None:
            try:
                knowledge_evidence._execution_body(
                    pr.get("body") or "", pr["head"]["sha"]
                )
            except ValueError as exc:
                errors.append(str(exc))
        if proof is not None and proof["head_sha"] != pr["head"]["sha"]:
            errors.append(
                f"PR #{n}: acceptance evidence does not match the PR and its current HEAD"
            )
    if items is None:
        return None, list(dict.fromkeys(errors))
    try:
        related, implementation = related_targets(session.gh, pr, closing, set(items))
    except INSPECTION_ERRORS as exc:
        errors.append(str(exc))
        return None, list(dict.fromkeys(errors))
    if comparison is None:
        return None, list(dict.fromkeys(errors))
    return {
        "number": n,
        "issues": sorted(closing),
        "related_issues": sorted(related),
        "implementation_pr": implementation,
        "worker": None,
        "head_sha": comparison.head,
        "base_sha": comparison.base,
        "verified_evidence": verified,
        "branch": pr["head"]["ref"],
        "base_ref": pr["base"]["ref"],
    }, list(dict.fromkeys(errors))


def transfer_plan(
    session: ParentSession,
    entries: list[dict[str, Any]],
    locks: ExitStack,
    *,
    read_only: bool,
) -> tuple[list[tuple[Path, dict[str, Any], list[str]]], list[str]]:
    """Observe every transfer prerequisite without changing any progression."""
    selected = {str(entry["number"]): entry for entry in entries}
    candidates = sorted(
        state["id"]
        for state in knowledge_states(session.store, session.row)
        if any(
            n in selected and target["stage"] != "transferred"
            for n, target in state["targets"].items()
        )
    )
    if not candidates:
        return [], []
    repo = session.gh.repo
    errors = []
    plan = []
    # Match controller startup order. All acquisitions are nonblocking.
    for identifier in candidates:
        try:
            path = state_path(session.store, identifier)
            locks.enter_context(controller_lock(path, read_only=read_only))
            state = read_progression_state(path)
            plan.append(
                (
                    path,
                    state,
                    [
                        n
                        for n, target in state["targets"].items()
                        if n in selected and target["stage"] != "transferred"
                    ],
                )
            )
        except INSPECTION_ERRORS as exc:
            errors.append(str(exc))
    ready = []
    for _, state, numbers in plan:
        for n in numbers:
            target = state["targets"][n]
            try:
                receipt = locks.enter_context(
                    pr_lease(session.store.directory, repo, int(n), read_only=read_only)
                )
                if (
                    target["stage"] != "parent_wait"
                    or target.get("resume_stage") not in PRE_MERGE_STAGES
                    or {"merge_head", "merge_base", "merge_error", "merge_commit"}
                    & target.keys()
                    or (
                        receipt.exists() and read(receipt)["progression"] != state["id"]
                    )
                ):
                    raise ValueError(
                        f"PR #{n}: only a parked knowledge merge with no merge intent "
                        "can transfer to formal review"
                    )
                ready.append((n, target))
            except INSPECTION_ERRORS as exc:
                errors.append(str(exc))
    if not ready:
        return plan, list(dict.fromkeys(errors))
    gh = session.gh.detached()
    with session.gh.io_scope():
        for n, target in ready:
            try:
                pr = object_value(gh.get(f"repos/{repo}/pulls/{n}"))
                if (
                    pr.get("number") != int(n)
                    or pr.get("state") != "open"
                    or pr.get("merged") is not False
                    or pr.get("merged_at") is not None
                    or pr["head"]["ref"] != target["branch"]
                    or pr["head"]["sha"] != selected[n]["head_sha"]
                    or pr["base"]["ref"] != target["base_ref"]
                    or not set(selected[n]["issues"])
                    <= closing_issues(pr.get("body") or "", repo)
                ):
                    raise ValueError(
                        f"PR #{n}: open unmerged PR changed during transfer"
                    )
                scope, _ = knowledge_records.assess(repo_root(), repo, pr)
                if scope.records_only:
                    raise ValueError(
                        f"PR #{n}: knowledge records only; continue its dedicated merge"
                    )
            except INSPECTION_ERRORS as exc:
                errors.append(str(exc))
    return plan, list(dict.fromkeys(errors))


def transfer_blockers(
    session: ParentSession, entries: list[dict[str, Any]]
) -> list[str]:
    with ExitStack() as locks:
        _, errors = transfer_plan(session, entries, locks, read_only=True)
    return errors


def transfer_parked(session: ParentSession, entries: list[dict[str, Any]]) -> None:
    """Retire reservations only after rechecking the plan under actual leases."""
    with ExitStack() as locks:
        plan, errors = transfer_plan(session, entries, locks, read_only=False)
        if errors:
            raise ValueError("\n".join(errors))
        for path, state, numbers in plan:
            for n in numbers:
                target = state["targets"][n]
                target.pop("resume_stage")
                target.update(
                    stage="transferred", reason="transferred_to_formal_review"
                )
            stages = {t["stage"] for t in state["targets"].values()}
            if stages == {"transferred"}:
                state["status"] = "transferred"
            elif stages <= {"completed", "transferred"}:
                state["status"] = "completed"
            if numbers:
                save(path, state)


def register(
    session: ParentSession, numbers: list[int], evidence: str
) -> dict[str, Any]:
    proofs = knowledge_evidence.read_evidence(evidence, numbers)
    session.gh.targeted_history = True
    row = session.agreed()
    auth = authorization(session)
    if previous := registered(session, numbers, kind=KNOWLEDGE_MERGE):
        return previous
    root = repo_root()
    parent, items = session.work_items()
    entries = []
    for n in sorted(numbers):
        pr = object_value(session.gh.get(f"repos/{session.gh.repo}/pulls/{n}"))
        if pr.get("number") != n:
            raise ValueError("PR identity differs from request")
        entry, errors = inspect_pr(session, parent, items, pr, proofs[n])
        if errors:
            raise ValueError("\n".join(errors))
        assert entry is not None and entry["verified_evidence"] is not None
        closing = set(entry["issues"])
        for child in sorted(closing):
            require_followup_ended(row, child)
        deps = dependency_numbers(session, [items[child] for child in closing])
        entries.append({**entry, "dependencies": [{"issue": d} for d in deps]})
    closing_targets = sorted({n for entry in entries for n in entry["issues"]})
    if closing_targets:
        session.record_results(closing_targets, evidence)
        for child in closing_targets:
            runner_ended(session, child)
    if authorization(session) != auth:
        raise ValueError(
            "knowledge merge execution authority changed during registration"
        )
    if previous := registered(session, numbers, kind=KNOWLEDGE_MERGE):
        return previous
    identifier = f"parent-{session.parent}-{uuid.uuid4().hex}"
    request = {
        "schema_version": 4,
        "kind": KNOWLEDGE_MERGE,
        "review_run_id": identifier,
        "repo": session.gh.repo,
        "parent_issue": session.parent,
        "authorization": auth,
        "evidence": evidence,
        "prs": entries,
    }
    state = new_state(request, owner=row["session"], generation=row["generation"])
    state.update(checkout=str(root), options={})
    path = state_path(session.store, identifier)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=False)
    save(path, state)
    row.setdefault("knowledge_merges", []).append(identifier)
    row["latest_progression_id"] = identifier
    session.store.save()
    from decision_logs.review_capture import bind_request

    bind_request(identifier)
    return {"review_run_id": identifier, "reused": False, "status": "requested"}


def refresh_evidence(
    backend: LiveBackend, state: dict[str, Any], prs: list[int] | None, evidence: str
) -> None:
    pending = []
    for target in state["targets"].values():
        n = target["number"]
        stage = (
            target.get("resume_stage")
            if target["stage"] == "parent_wait"
            else target["stage"]
        )
        if stage in PRE_MERGE_STAGES and (prs is None or n in prs):
            pending.append(target)
    if not pending:
        return

    proofs = knowledge_evidence.read_evidence(evidence, [t["number"] for t in pending])
    root = Path(state["checkout"])
    for target in pending:
        n = target["number"]
        pr = backend.pr(n)
        if reason := backend.shape(target, pr):
            raise ValueError(f"PR #{n}: {reason}")
        scope, comparison = knowledge_records.assess(root, backend.repo, pr)
        if comparison is None:
            raise ValueError(f"PR #{n}: {scope.reason}")
        verified = knowledge_evidence.bind(root, pr, comparison, proofs[n])
        closing = knowledge_records.closing_targets(
            backend.gh, root, pr, head=comparison.head, base=comparison.base
        )
        if closing != set(target["issues"]):
            raise ValueError(f"PR #{n}: GitHub closing targets changed")
        related, implementation = related_targets(
            backend.gh, pr, closing, set(target["related_issues"])
        )
        if related != set(target["related_issues"]) or implementation != target.get(
            "implementation_pr"
        ):
            raise ValueError(f"PR #{n}: knowledge PR references changed")
        target.update(evidence_head=comparison.head, verified_evidence=verified)
