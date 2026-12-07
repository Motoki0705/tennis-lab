"""Automatic review-to-merge lifecycle and its detached controller entry point."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

from issues import Issue
from lib.ops_review import blocker_resolution
from lib.ops_review.progression import (
    KNOWLEDGE_MERGE,
    TERMINAL_STATUSES,
    Engine,
    display_event,
    new_state,
    read,
    read_controller_state,
    read_progression_state,
    repair_usage,
    review_attempt,
    review_launch_directory,
    save,
)
from lib.review_settings import run_id
from parent.execution import authorization, requirement_body
from parent.guidance import Refusal
from parent.policy import closing_issues, dependencies, digest, nonempty, object_value
from parent.session import ParentSession
from parent.snapshot import snapshot
from parent.state import Store
from runtime.context import repo_root


class ControllerRunning(ValueError):
    pass


def state_path(store: Store, identifier: str) -> Path:
    return store.directory / "progressions" / run_id(identifier) / "state.json"


@contextmanager
def controller_lock(path: Path, *, read_only: bool = False) -> Iterator[None]:
    from lib.ops_review.review_locks import exclusive_lock

    with ExitStack() as locks:
        try:
            locks.enter_context(
                exclusive_lock(
                    path.with_suffix(".lock"), kind="controller", read_only=read_only
                )
            )
        except BlockingIOError as exc:
            raise ControllerRunning(
                "automatic progression controller is already running"
            ) from exc
        yield


@contextmanager
def running_controller(path: Path) -> Iterator[None]:
    from lib.ops_review.review_locks import exclusive_lock

    # This lease advertises support only while this controller owns the
    # original lock. Legacy controllers know only the original lock.
    with (
        controller_lock(path),
        exclusive_lock(
            path.with_suffix(".hold-support.lock"), kind="hold-support", read_only=False
        ),
    ):
        yield


def knowledge_states(store: Store, row: dict[str, Any]) -> Iterator[dict[str, Any]]:
    for identifier in row.get("knowledge_merges", []):
        yield read_progression_state(state_path(store, identifier))


def registered(
    session: ParentSession,
    prs: list[int],
    *,
    kind: str = "review_and_merge",
    allow_knowledge_transfer: bool = False,
) -> dict[str, Any] | None:
    if not prs or len(set(prs)) != len(prs):
        raise ValueError("review needs a nonempty set of unique PRs")
    # Reusing the request cannot restart a paused controller. That always needs
    # merge-continue, even after the original process or WSL has disappeared.
    wanted = set(prs)
    for key, owner in session.store.review_refs(session.gh.repo):
        requests = [
            (prior["request"], {p["number"] for p in prior["request"]["prs"]})
            for prior in owner.get("reviews", [])
            if prior["request"].get("schema_version") == 4
        ]
        if not (key == session.key and allow_knowledge_transfer):
            requests.extend(
                (
                    state["request"],
                    {
                        t["number"]
                        for t in state["targets"].values()
                        if t["stage"] != "transferred"
                    },
                )
                for state in knowledge_states(session.store, owner)
            )
        for request, numbers in reversed(requests):
            if not wanted.intersection(numbers):
                continue
            if (
                key != session.key
                or wanted != numbers
                or request.get("kind", "review_and_merge") != kind
            ):
                raise ValueError(
                    f"PR is already managed by another progression: {request['review_run_id']}"
                )
            state = read_progression_state(
                state_path(session.store, request["review_run_id"])
            )
            return {
                "review_run_id": state["id"],
                "reused": True,
                "status": state["status"],
            }
    return None


def requirement_digests(parent: Issue, issues: list[Issue]) -> dict[str, str]:
    return {
        str(item.number): digest(requirement_body(item.body))
        for item in [parent, *issues]
    }


def dependency_numbers(session: ParentSession, issues: list[Issue]) -> list[int]:
    tasks = session.row["tasks"]
    numbers = {item.number for item in issues}
    deps = {
        dep
        for item in issues
        for dep in tasks.get(str(item.number), {}).get(
            "dependencies", dependencies(item.body)
        )
    } - numbers
    return sorted(deps)


def formal_dependencies(
    session: ParentSession, issues: list[Issue]
) -> list[dict[str, Any]]:
    return [
        {"issue": n, "prs": [p["number"] for p in session.gh.pulls({n})]}
        for n in dependency_numbers(session, issues)
    ]


def register(
    session: ParentSession,
    prs: list[int],
    instruction: str | None,
    reason: str | None,
    selection: dict[str, Any],
    options: dict[str, Any],
    *,
    verification: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    from lib.ops_review import knowledge_records
    from lib.ops_review.knowledge_progression import transfer_parked
    from parent.review_handoff import creating_workers, require_ready_pr

    timeout = options.get("agent_timeout", 1800)
    if type(timeout) not in {int, float} or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("agent timeout must be positive and finite")
    session.gh.targeted_history = True
    row = session.agreed()
    existing = registered(session, prs, allow_knowledge_transfer=True)
    if existing:
        return existing
    auth = authorization(session)
    parent, children = session.work_items()
    entries = []
    for n in sorted(prs):
        pr = object_value(session.gh.get(f"repos/{session.gh.repo}/pulls/{n}"))
        issues = sorted(
            closing_issues(pr.get("body") or "", session.gh.repo) & set(children)
        )
        if pr.get("number") != n or pr.get("state") != "open" or not issues:
            raise ValueError("review requires related open PRs")
        require_ready_pr(pr)
        if any(
            pr[side]["repo"]["full_name"].casefold() != session.gh.repo.casefold()
            for side in ("head", "base")
        ):
            raise ValueError("review requires same-repository PRs")
        with session.gh.io_scope():
            scope, _ = knowledge_records.assess(repo_root(), session.gh.repo, pr)
            if scope.records_only:
                raise ValueError(
                    f"PR #{n}: knowledge records only; use merge-knowledge --prs {n}"
                )
            entry, _ = snapshot(pr)
        entry["issues"] = issues
        entry["requirements_sha256"] = requirement_digests(
            parent, [children[i] for i in issues]
        )
        if verification is not None:
            proof = verification[n]
            if (
                proof["head"] != entry["head_sha"]
                or proof["body_sha256"] != digest(pr.get("body") or "")
            ):
                raise ValueError(
                    f"PR #{n}: HEAD or body changed during review registration"
                )
            entry["verification"] = proof["text"]
        entry["dependencies"] = formal_dependencies(
            session, [children[n] for n in issues]
        )
        workers = creating_workers(row, set(issues), n, entry["branch"])
        entry["worker"] = None
        if workers:
            child, task = workers[0]
            from lib.ops_review.progression_workers import source as worker_source

            entry["worker"] = {
                "kind": "dispatcher" if row.get("dispatch") else "manual",
                "child": child,
                "delegation_id": task["delegation_id"],
                "progression_id": uuid.uuid4().hex,
                "source": worker_source(session, child),
            }
        entries.append(entry)
    if verification is not None:
        evidenced = [
            entry for entry in entries if verification[entry["number"]]["has_evidence"]
        ]
        if evidenced:
            closing = sorted(
                {child for entry in evidenced for child in entry["issues"]}
            )
            session.record_results(
                closing,
                {
                    child: "\n\n".join(
                        entry["verification"]
                        for entry in evidenced
                        if child in entry["issues"]
                    )
                    for child in closing
                },
                reviewed_heads={
                    entry["number"]: entry["head_sha"] for entry in evidenced
                },
            )
    identifier = f"parent-{session.parent}-{uuid.uuid4().hex}"
    request = {
        "schema_version": 4,
        "review_run_id": identifier,
        "repo": session.gh.repo,
        "parent_issue": session.parent,
        "authorization": auth,
        "review_selection": selection,
        "prs": entries,
        "instruction": instruction or "親・子の要件、PRの差分と検証結果を確認してください。",
        "reason": reason or "親が対象PR全体のレビューと自動進行を依頼",
    }
    state = new_state(
        request,
        owner=nonempty(session.session, "parent identity"),
        generation=row["generation"],
    )
    state.update(checkout=str(repo_root()), options=options)
    # Parent registration serializes new requests. Existing legacy rows remain
    # untouched and can be inspected, but cannot authorize this progression.
    for entry in entries:
        worker = entry["worker"]
        if worker and worker["kind"] == "dispatcher":
            from dispatcher.repairs import register_progression

            if not options.get("dispatcher_state_dir"):
                raise ValueError(
                    "dispatcher progression requires --dispatcher-state-dir"
                )
            register_progression(
                session,
                worker["progression_id"],
                child=worker["child"],
                pr=entry["number"],
                review_run_id=identifier,
            )
    transfer_parked(session, entries)
    # Network reads released the registry lock. Recheck all owners immediately
    # before publishing the reservation, under the same lock as the registry save.
    existing = registered(session, prs)
    if existing:
        return existing
    path = state_path(session.store, identifier)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=False)
    save(path, state)
    row["reviews"].append({"request": request, "state": "requested"})
    row["latest_progression_id"] = identifier
    session.store.save()
    from decision_logs.review_capture import bind_request

    bind_request(identifier)
    return {"review_run_id": identifier, "reused": False, "status": "requested"}


def latest(store: Store, repo: str, parent: int, identifier: str | None = None) -> Path:
    with store.consistent_snapshot():
        row = store.parents.get(f"{repo.casefold()}#{parent}", {})
        found = progression_ids(row)
    if identifier is None:
        if not found:
            raise ValueError("no automatic progression is registered")
        identifier = row.get("latest_progression_id", found[-1])
    if identifier not in found:
        raise ValueError("progression is not registered with this parent")
    return state_path(store, identifier)


def progression_ids(row: dict[str, Any]) -> list[str]:
    return (
        [
            r["request"]["review_run_id"]
            for r in row.get("reviews", [])
            if r["request"].get("schema_version") == 4
        ]
        + row.get("post_merge_confirmations", [])
        + row.get("knowledge_merges", [])
    )


def withdrawn_prs(
    store: Store, row: dict[str, Any], child: int, numbers: set[int]
) -> set[int]:
    found = set()
    if not numbers:
        return found
    for review in row.get("reviews", []):
        request = review["request"]
        if request.get("schema_version") != 4:
            continue
        matching = numbers.intersection(p["number"] for p in request["prs"])
        if not matching:
            continue
        state = read_progression_state(state_path(store, request["review_run_id"]))
        for pr in matching:
            target = state["targets"].get(str(pr), {})
            if target.get("stage") == "withdrawn" and child in target["issues"]:
                found.add(pr)
    return found


def parked_operations(state: dict[str, Any], reason: str) -> list[str]:
    review = state["review"]
    operations = ["merge-status"]
    if reason.startswith("target_stopped:"):
        operations.append("resume")
    if "creating" in reason and "worker" in reason:
        operations.append("worker-diagnostics")
    if reason.startswith("needs-human:"):
        return operations
    if reason == "PR merged outside this progression":
        return [*operations, "merge-confirm"]
    if state["request"].get("kind", "review_and_merge") == "review_and_merge":
        operations.append("merge-abandon (closed without merge)")
    if reason.startswith("review_failed:") and "result" not in review:
        operations.append(f"merge-continue --retry-review {review['round']}")
    if reason != "progression rebound; use merge-continue":
        operations.append("merge-rebind")
    operations.append("merge-continue")
    return operations


def parked(store: Store, repo: str, parent: int | None) -> dict[str, Any]:
    """List parked runs using registry membership and saved state only."""
    runs, errors = [], []
    prefix = f"{repo.casefold()}#"
    with store.snapshot():
        registered_ids = [
            (int(key.removeprefix(prefix)), identifier)
            for key in store.parents
            if key.startswith(prefix) and (parent is None or key == f"{prefix}{parent}")
            for identifier in progression_ids(store.parents[key])
        ]
    for issue, identifier in sorted(set(registered_ids)):
        try:
            state = read_progression_state(state_path(store, identifier))
            request = state["request"]
            if (
                state["id"] != identifier
                or request["repo"].casefold() != repo.casefold()
                or request["parent_issue"] != issue
            ):
                raise ValueError("progression subject differs from registry")
            if state["status"] != "parent_wait":
                continue
            event = next(
                (
                    event
                    for raw in reversed(state["events"])
                    if (event := display_event(raw))["kind"] in {"blocker", "parent_wait"}
                ),
                {},
            )
            rows = []
            for target in state["targets"].values():
                if target["stage"] in blocker_resolution.TERMINAL_STAGES:
                    continue
                if not target.get("reason") and event.get("pr") not in (
                    None,
                    target["number"],
                ):
                    continue
                reason = (
                    target.get("reason")
                    or event.get("reason")
                    or "saved reason unavailable"
                )
                rows.append(
                    {
                        "number": target["number"],
                        "reason": reason,
                        "operations": parked_operations(state, reason),
                        **(
                            {"repair_usage": repair_usage(target["attempts"])}
                            if target["attempts"]
                            else {}
                        ),
                        **({"detail": target["error"]} if target.get("error") else {}),
                    }
                )
            if rows:
                runs.append(
                    {
                        "parent_issue": issue,
                        "review_run_id": identifier,
                        "kind": request.get("kind", "review_and_merge"),
                        "status": state["status"],
                        "prs": sorted(rows, key=lambda row: row["number"]),
                    }
                )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(
                {
                    "parent_issue": issue,
                    "review_run_id": identifier,
                    "reason": f"progression state unavailable ({type(exc).__name__})",
                }
            )
    return {"runs": runs, "errors": errors}


def review_tokens(record: dict[str, Any]) -> dict[str, Any]:
    """Total input, its cached part and output of one launch, or null if unmeasured.

    Codex counts cached input inside ``input_tokens``; Claude reports cache reads
    and writes apart from it.
    """
    usage = (record.get("runtime") or {}).get("usage", {}).get("value") or {}
    agent = ((record.get("contract") or {}).get("settings") or {}).get("agent")
    if agent == "claude":
        parts = [
            usage.get(key)
            for key in (
                "input_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
            )
        ]
        return {
            "input_tokens": sum(parts)
            if all(type(part) is int for part in parts)
            else None,
            "cached_input_tokens": usage.get("cache_read_input_tokens"),
            "output_tokens": usage.get("output_tokens"),
        }
    return {
        key: usage.get(key)
        for key in ("input_tokens", "cached_input_tokens", "output_tokens")
    }


def review_usage(path: Path, state: dict[str, Any]) -> dict[str, Any]:
    """One row per launch, including legacy rounds. Missing measurements stay null."""
    reviews = {row["round"]: row for row in state.get("review_history", [])}
    reviews[state["review"]["round"]] = state["review"]
    rounds = []
    for directory in sorted(path.parent.glob("review-*"), key=lambda d: d.name):
        execution_path = directory / "execution.json"
        if not execution_path.exists():
            continue
        review_round = int(directory.name.removeprefix("review-"))
        try:
            latest_attempt = review_attempt(execution_path)
        except (OSError, ValueError):
            rounds.append(
                {
                    "round": review_round,
                    "started_at": None,
                    "error": "execution_record_unavailable",
                }
            )
            continue
        for attempt in range(latest_attempt + 1):
            runtime = (
                review_launch_directory(directory, attempt)
                / "agent-runtime/result.json"
            )
            row: dict[str, Any] = {
                "round": review_round,
                "attempt": attempt,
                "started_at": None,
            }
            try:
                record = read(runtime) if runtime.is_file() else {}
            except (OSError, ValueError):
                row["error"] = "runtime_record_unavailable"
            else:
                start, finish = record.get("started_at"), record.get("finished_at")
                review = (
                    reviews.get(review_round, {}) if attempt == latest_attempt else {}
                )
                failure = review.get("failure", {})
                row.update(
                    started_at=start,
                    agent_spawned=record.get(
                        "agent_spawned", failure.get("agent_spawned")
                    ),
                    turn_end_reason=record.get("turn_end_reason")
                    or failure.get("turn_end_reason"),
                    error=record.get("error")
                    or failure.get("error")
                    or review.get("error"),
                    duration_seconds=finish - start
                    if finish is not None and start is not None
                    else None,
                    **review_tokens(record),
                )
            rounds.append(row)
    starts = [r["started_at"] for r in rounds if r["started_at"] is not None]
    return {
        "launch_intents": len(rounds),
        "confirmed_launches": sum(r.get("agent_spawned") is True for r in rounds),
        "rounds": rounds,
        "seconds_to_observed_merge": {
            n: t["merged_at"] - min(starts)
            if starts and t.get("merged_at") is not None
            else None
            for n, t in state["targets"].items()
        },
    }


def view(path: Path, *, store: Store | None = None) -> dict[str, Any]:
    state = read_progression_state(path)
    result = {
        "review_run_id": state["id"],
        "status": state["status"],
        "kind": state["request"].get("kind", "review_and_merge"),
        **(
            {"evidence": state["request"]["evidence"]}
            if state["request"].get("kind") == KNOWLEDGE_MERGE
            else {}
        ),
        "review": state["review"],
        "review_history": state.get("review_history", []),
        "prs": [
            {
                **{k: v for k, v in t.items() if k != "worker"},
                **(
                    {"repair_usage": repair_usage(t["attempts"])}
                    if t["attempts"]
                    else {}
                ),
            }
            for t in state["targets"].values()
        ],
        "events": [display_event(event) for event in state["events"]],
        "blocker_responses": blocker_resolution.table(state),
        "review_usage": review_usage(path, state),
        "decisions": state["decisions"],
    }
    if "rebindings" in state:
        result["rebindings"] = state["rebindings"]
    if store is not None:
        from lib.ops_review.progression_notify import notifications

        request = state["request"]
        key = f"{request['repo'].casefold()}#{request['parent_issue']}"
        with store.consistent_snapshot():
            row = store.parents.get(key, {})
        if hold := row.get("progression_holds", {}).get(state["id"]):
            result["hold"] = hold
        notices = notifications(store, key, row, state=state)
        if notices:
            result["progression_notifications"] = notices
    return result


def hold_progression(path: Path, store: Store, identity: str, reason: str) -> None:
    from lib.ops_review.review_locks import exclusive_lock
    from parent.github import GitHub

    initial = read_progression_state(path)
    request = initial["request"]
    repo, parent = request["repo"], request["parent_issue"]
    key = f"{repo.casefold()}#{parent}"
    with store.operation(key), ExitStack() as admitted, store.locked():
        session = ParentSession(GitHub(repo, store=store), store, parent, identity)
        row = session.owner()
        try:
            admitted.enter_context(controller_lock(path))
        except ControllerRunning:
            try:
                admitted.enter_context(
                    exclusive_lock(
                        path.with_suffix(".hold-support.lock"),
                        kind="hold-support",
                        read_only=True,
                    )
                )
            except BlockingIOError:
                # Only a running controller that checks the registry fence
                # can hold this capability lease.
                pass
            else:
                raise ValueError(
                    "automatic progression is running in a controller without merge-hold support; "
                    "retry after the controller stops"
                ) from None
        state = read_progression_state(path)
        if state["request"].get("kind") in {KNOWLEDGE_MERGE, "post_merge_confirmation"}:
            raise ValueError("merge-hold requires a formal review progression")
        if state["status"] in TERMINAL_STATUSES:
            raise ValueError("progression is already closed")
        row.setdefault("progression_holds", {})[state["id"]] = {
            "reason": nonempty(reason, "hold reason"),
            "generation": row["generation"],
        }
        store.save()


def abandon_progression(
    path: Path, store: Store, identity: str, pr: int, reason: str
) -> None:
    """Retire a closed, unmerged PR within its registered review run."""
    from lib.ops_review.progression_backend import LiveBackend
    from lib.ops_review.review_locks import pr_lease
    from parent.github import GitHub

    reason = nonempty(reason, "PR withdrawal reason")
    initial = read_progression_state(path)
    repo, parent = initial["request"]["repo"], initial["request"]["parent_issue"]
    key = f"{repo.casefold()}#{parent}"
    with (
        controller_lock(path),
        store.operation(key),
        pr_lease(store.directory, repo, pr),
    ):
        state = read_controller_state(path)
        if state["request"].get("kind", "review_and_merge") != "review_and_merge":
            raise ValueError("merge-abandon requires a formal review progression")
        target = state["targets"].get(str(pr))
        if target is None:
            raise ValueError(f"PR #{pr} is not in the registered review run")
        # Repair observation takes its own read snapshot while the caller's
        # write transaction is suspended and retains the parent operation lock.
        backend = LiveBackend(state, Store(store.directory))
        with store.locked():
            gh = GitHub(repo, store=store)
            session = ParentSession(gh, store, parent, identity)
            row = session.owner()
            if state["id"] not in progression_ids(row):
                raise ValueError("progression is no longer registered with this parent")
            session.public(reason)
            if target["stage"] == "withdrawn":
                if reason != target["withdrawal"]["reason"]:
                    raise ValueError(
                        f"PR #{pr} already has a recorded withdrawal reason"
                    )
                return
            if (
                state["status"] != "parent_wait"
                or target["stage"] in blocker_resolution.TERMINAL_STAGES
            ):
                raise ValueError(f"PR #{pr} must be unfinished in a paused review run")
            with gh.fresh_reads():
                observed = object_value(gh.get(f"repos/{repo}/pulls/{pr}"))
            if (
                observed.get("number") != pr
                or observed.get("state") != "closed"
                or observed.get("merged") is not False
            ):
                raise ValueError(
                    f"PR #{pr} must be closed without merging before merge-abandon"
                )
            head = blocker_resolution.head(observed["head"]["sha"])
            if target.get("resume_stage") == "repair_pending":
                with store.unlocked_read():
                    report = backend.recover_repair(
                        state, target, target["attempts"][-1]
                    )
                if (
                    report is None
                    or report["outcome"] == "running"
                    or (
                        report["outcome"] == "reserved"
                        and report.get("not_started") is not True
                    )
                ):
                    raise ValueError(
                        f"PR #{pr}: repair termination is unconfirmed. "
                        "Use worker-diagnostics and confirm termination before merge-abandon."
                    )
            Engine(path, backend, state=state).withdraw(
                target, reason, head, row["generation"]
            )


def start(path: Path) -> None:
    from lib.ops_review.controller_service import launch
    from lib.ops_review.progression_backend import LiveBackend

    path = path.resolve()
    state = read_controller_state(path)
    try:
        launch(path, Path(state["checkout"]))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        # Keep an unsuccessful launch visible to waiters. A concurrent
        # controller may already own the run or have advanced its state.
        try:
            with controller_lock(path):
                if read_progression_state(path) == state:
                    store = Store(path.parents[2])
                    Engine(path, LiveBackend(state, store), state=state).block_start(
                        None, "controller_start_failed"
                    )
        except ControllerRunning:
            pass
        except (OSError, ValueError, subprocess.SubprocessError) as failure:
            print(
                f"could not record controller start failure: {failure}", file=sys.stderr
            )
        raise ValueError(f"could not start merge controller: {exc}") from exc


def bind_owner(
    session: ParentSession, state: dict[str, Any], *, rebind: bool = False
) -> dict[str, Any]:
    current = authorization(session)
    saved = state["request"]["authorization"]
    if not rebind and current != {**saved, "generation": current["generation"]}:
        raise Refusal(
            "review_rebind_required",
            "progression execution authority changed; use merge-rebind",
            "現在の合意とPRを取得した雛形に、再結合する理由と必要な検証指示を記入する。",
            run_id=state["id"],
        )
    if (
        state["owner"] != session.session
        or state["generation"] != current["generation"]
    ):
        if current["generation"] <= state["generation"] or not any(
            event.get("event") == "handoff"
            and event.get("generation") == current["generation"]
            for event in session.history()
        ):
            raise ValueError("review progression requires a recorded owner handoff")
        state.setdefault("owner_history", []).append(
            {"owner": state["owner"], "generation": state["generation"]}
        )
        state.update(owner=session.session, generation=current["generation"])
    state["request"]["authorization"] = current
    return current


def continue_progression(
    path: Path,
    store: Store,
    identity: str,
    instruction: str,
    *,
    prs: list[int] | None = None,
    retry_review: int | None = None,
    blocker_decisions: dict[str, Any] | None = None,
) -> None:
    from lib.ops_review.knowledge_progression import refresh_evidence
    from lib.ops_review.parent_review_impl import reserve_retry
    from lib.ops_review.progression_backend import LiveBackend
    from lib.ops_review.progression_rebind import verify_continuation
    from lib.ops_review.progression_workers import refresh
    from lib.ops_review.review_locks import lease_targets
    from parent.review_handoff import require_followup_ended

    if retry_review is not None and (retry_review < 1 or prs is not None):
        raise ValueError("--retry-review requires a positive round and the full PR set")
    if blocker_decisions is not None and (retry_review is not None or prs is not None):
        raise ValueError(
            "--blocker-decisions selects its own PRs and does not retry review"
        )
    request = read_progression_state(path)["request"]
    repo, parent = request["repo"], request["parent_issue"]
    key = f"{repo.casefold()}#{parent}"
    with controller_lock(path), store.operation(key):
        state = read_controller_state(path)
        backend = LiveBackend(state, store)
        backend.allow_held_continuation = True
        with store.consistent_snapshot():
            session = ParentSession(backend.gh, store, backend.parent, identity)
            bind_owner(session, state)
            # A partial continuation still starts the controller for the
            # entire progression, whose leases cover every registered PR.
            for target in lease_targets(state):
                for child in target["issues"]:
                    require_followup_ended(session.row, child)
        backend.authorize()
        engine = Engine(path, backend, state=state)
        if engine.knowledge and retry_review is not None:
            raise ValueError("--retry-review requires a formal review run")
        if blocker_decisions is not None:
            prs = blocker_resolution.decide(
                state, blocker_decisions, lambda n: backend.pr(n)["head"]["sha"]
            )
            instruction = json.dumps(blocker_decisions, ensure_ascii=False)
        elif any(
            (prs is None or t["number"] in prs)
            and t["stage"] == "parent_wait"
            and t.get("resume_stage") == "blocker_wait"
            and any(
                row["status"] in blocker_resolution.PARENT_REQUIRED
                for row in t.get("blocker_resolution", {}).get("responses", {}).values()
            )
            for t in state["targets"].values()
        ):
            raise ValueError("unresolved objections require --blocker-decisions")

        def prepare(value: dict[str, Any]) -> None:
            verify_continuation(backend, value, prs)
            if engine.knowledge:
                refresh_evidence(backend, value, prs, instruction)
            else:
                if retry_review is not None:
                    reserve_retry(value, path.parent, backend.gh, retry_review)
                refresh(backend, value, prs)

        engine.continue_run(instruction, prs=prs, prepare=prepare)
        with store.locked():
            row = store.parents[key]
            if state["id"] in row.get("progression_holds", {}):
                del row["progression_holds"][state["id"]]
                store.save()
    start(path)


def wait(path: Path, *, after: int = 0, timeout: float | None = None) -> dict[str, Any]:
    if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("timeout must be positive")
    deadline = time.monotonic() + timeout if timeout is not None else None
    while True:
        state = read_progression_state(path)
        if (
            # Persisted by controllers that ran from the checkout before tl.
            state.get("checkout_interrupted")
            or any(e["id"] > after for e in state["events"])
            or state["status"] in TERMINAL_STATUSES
        ):
            return view(path)
        if deadline is not None and time.monotonic() >= deadline:
            return {**view(path), "wait_timed_out": True}
        time.sleep(0.25)


def completion(store: Store, repo: str, parent: int, pr: int) -> dict[str, Any]:
    row = store.read_record(f"{repo.casefold()}#{parent}") or {}
    identifiers = [
        r["request"]["review_run_id"]
        for r in row.get("reviews", [])
        if r["request"].get("schema_version") == 4
    ]
    identifiers.extend(row.get("post_merge_confirmations", []))
    identifiers.extend(row.get("knowledge_merges", []))
    for identifier in reversed(identifiers):
        state = read_progression_state(state_path(store, identifier))
        target = state["targets"].get(str(pr))
        if (
            target
            and target["stage"] == "completed"
            and (
                target.get("issues_confirmed")
                or (
                    state["request"].get("kind")
                    in {KNOWLEDGE_MERGE, "post_merge_confirmation"}
                    and target.get("implementation_pr")
                    and not target["issues"]
                )
            )
        ):
            return object_value(target)
    raise ValueError(f"PR #{pr}: automatic post-merge confirmation is missing")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--launch-id", help=argparse.SUPPRESS)
    args = parser.parse_args()
    from lib.ops_review.progression_backend import LiveBackend
    from lib.ops_review.review_locks import PRLeaseConflict, targets

    path = args.state.resolve()
    store = Store(path.parents[2])
    try:
        with running_controller(path), ExitStack() as leases:
            state = read_controller_state(path)
            if args.launch_id is not None:
                from lib.ops_review.controller_service import require_service

                require_service(args.launch_id, Path(state["checkout"]))
            engine = Engine(path, LiveBackend(state, store), state=state)
            if args.launch_id is not None:
                from parent.local_jobs import notify_ready

                notify_ready()
            try:
                leases.enter_context(targets(store.directory, state))
            except PRLeaseConflict as exc:
                engine.block_start(exc.number, str(exc))
                result = engine.state
            else:
                result = engine.run()
            print(json.dumps(view(path), ensure_ascii=False))
            return 0 if result["status"] == "completed" else 1
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
