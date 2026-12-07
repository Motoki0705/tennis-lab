"""Explicit, numbered confirmation of artifacts merged before pipeline adoption."""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

from lib.ops_review.progression import new_state, read, read_progression_state, save
from lib.ops_review.review_locks import pr_lease
from parent.execution import authorization
from parent.policy import closing_issues, object_value
from parent.session import ParentSession
from runtime.context import repo_root


def register(session: ParentSession, numbers: list[int]) -> dict[str, Any]:
    from lib.ops_review.merge_gate_impl import state_path

    if not numbers or len(numbers) != len(set(numbers)):
        raise ValueError("confirmation requires unique merged PR numbers")
    session.gh.targeted_history = True
    row = session.agreed()
    _, items = session.work_items()
    auth = authorization(session)
    targets = []
    for n in numbers:
        pr = object_value(session.gh.get(f"repos/{session.gh.repo}/pulls/{n}"))
        issues = closing_issues(pr.get("body") or "", session.gh.repo)
        commit = pr.get("merge_commit_sha")
        if (
            pr.get("number") != n
            or pr.get("merged") is not True
            or pr.get("state") != "closed"
            or not pr.get("merged_at")
            or not issues
            or not issues <= set(items)
            or not isinstance(commit, str)
            or not re.fullmatch(r"[0-9a-f]{40}", commit)
            or pr["base"]["ref"] != pr["base"]["repo"].get("default_branch")
            or any(
                pr[side]["repo"]["full_name"].casefold() != session.gh.repo.casefold()
                for side in ("head", "base")
            )
        ):
            raise ValueError(
                f"PR #{n}: related default-branch merged artifact is required"
            )
        actual = object_value(
            session.gh.get(f"repos/{session.gh.repo}/commits/{commit}")
        )
        if actual.get("sha") != commit:
            raise ValueError(f"PR #{n}: merge commit is unavailable")
        targets.append(
            {
                "number": n,
                "issues": sorted(issues),
                "dependencies": [],
                "worker": None,
                "head_sha": pr["head"]["sha"],
                "branch": pr["head"]["ref"],
                "base_ref": pr["base"]["ref"],
                "merge_head": pr["head"]["sha"],
                "merge_commit": commit,
            }
        )
    for identifier in row.get("post_merge_confirmations", []):
        state = read_progression_state(state_path(session.store, identifier))
        if set(state["targets"]) == {str(n) for n in numbers}:
            if any(
                state["targets"][str(t["number"])]["merge_commit"] != t["merge_commit"]
                for t in targets
            ):
                raise ValueError("previously confirmed merge commit changed")
            # A confirmation saved before its PRs were handed over continues
            # with merge-continue once the paused progressions release them.
            with parked_claims(session, numbers, identifier) as retire:
                retire()
            return {
                "review_run_id": identifier,
                "reused": True,
                "status": state["status"],
            }
    identifier = f"parent-{session.parent}-{uuid.uuid4().hex}"
    request = {
        "schema_version": 4,
        "kind": "post_merge_confirmation",
        "review_run_id": identifier,
        "repo": session.gh.repo,
        "parent_issue": session.parent,
        "authorization": auth,
        "prs": targets,
    }
    state = new_state(request, owner=row["session"], generation=row["generation"])
    state.update(checkout=str(repo_root()), options={})
    state["review"] = {"stage": "not_required", "round": 0}
    for target in state["targets"].values():
        # The wait deadline starts when confirmation is first attempted, not at
        # the historical merge date. An interrupted run keeps that deadline.
        target.update(stage="post_merge_wait", merged_at=None)
    path = state_path(session.store, identifier)
    with parked_claims(session, numbers, identifier) as retire:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=False)
        save(path, state)
        row.setdefault("post_merge_confirmations", []).append(identifier)
        row["latest_progression_id"] = identifier
        session.store.save()
        retire()
    from decision_logs.review_capture import bind_request

    bind_request(identifier)
    return {"review_run_id": identifier, "reused": False, "status": "requested"}


@contextmanager
def parked_claims(
    session: ParentSession, numbers: list[int], identifier: str
) -> Iterator[Callable[[], None]]:
    """Hand merged PRs from paused progressions over to this confirmation.

    A progression that stopped in ``parent_wait`` keeps each PR's lease, so its
    manual merge could not be confirmed while it was unrecoverable. With its
    controller and the PR leases held, the yielded callback marks those
    targets ``transferred`` to ``identifier``. A running progression refuses.
    """
    from lib.ops_review.merge_gate_impl import (
        ControllerRunning,
        controller_lock,
        state_path,
    )

    repo = session.gh.repo
    claims: dict[str, tuple[Path, dict[str, Any], list[str]]] = {}
    with ExitStack() as locks:
        for n in numbers:
            receipt = locks.enter_context(pr_lease(session.store.directory, repo, n))
            if not receipt.exists():
                continue
            previous = read(receipt)["progression"]
            if previous == identifier:
                continue
            if previous not in claims:
                path = state_path(session.store, previous)
                try:
                    locks.enter_context(controller_lock(path))
                except ControllerRunning:
                    raise ValueError(
                        f"PR #{n}: progression {previous} is running; "
                        "confirm after it pauses"
                    ) from None
                claims[previous] = (path, read_progression_state(path), [])
            _, prior, retired = claims[previous]
            target = prior["targets"][str(n)]
            if target["stage"] == "completed" or (
                target["stage"] == "transferred"
                and target.get("transferred_to") == identifier
            ):
                continue
            if (
                prior["status"] != "parent_wait"
                or target["stage"] == "transferred"
                or prior["request"]["parent_issue"] != session.parent
                or prior["request"]["repo"].casefold() != repo.casefold()
            ):
                raise ValueError(
                    f"PR #{n}: progression {previous} is not paused for this parent; "
                    "continue that request"
                )
            retired.append(str(n))

        def retire() -> None:
            for path, prior, retired in claims.values():
                if not retired:
                    continue
                for n in retired:
                    target = prior["targets"][n]
                    target.pop("resume_stage", None)
                    target.update(
                        stage="transferred",
                        reason="transferred_to_post_merge_confirmation",
                        transferred_to=identifier,
                    )
                if all(
                    t["stage"] in {"completed", "transferred"}
                    for t in prior["targets"].values()
                ):
                    prior["status"] = "completed"
                save(path, prior)

        yield retire
