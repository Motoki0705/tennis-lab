"""Resolve active parent assignments and deliver durable main CI notices."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from contextlib import closing
from datetime import UTC, datetime
from typing import Any

from board import notifiers, receivers
from board.access import ownership_fence
from board.errors import BoardError
from board.safety import public
from board.storage import directory
from herdr_labels.coordination import owner_token
from herdr_labels.service import registry
from parent.policy import digest
from parent.state import Store as ParentStore

from .watch_store import WatchStore


def _targets(
    env: Mapping[str, str],
    repo: str,
    candidates: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]], list[int]]:
    repo = repo.casefold()
    store = ParentStore(directory(env).parent / "parent-sessions")
    with store.snapshot():
        owners = {
            key: owner
            for key, owner in store.ownership_index().items()
            if key.startswith(f"{repo}#") and owner["status"] == "active"
        }
        tasks = dict(store.worker_tasks(owners)) if candidates and owners else {}
    matched: set[str] = set()
    unresolved: list[int] = []
    for candidate in candidates:
        issues = set(candidate["issues"])
        branch = candidate["branch"]
        matches = [
            key
            for key, children in tasks.items()
            if int(key.rpartition("#")[2]) in issues
            or any(
                int(child) in issues or (branch and task.get("branch") == branch)
                for child, task in children.items()
            )
        ]
        if len(matches) == 1:
            matched.add(matches[0])
        else:
            unresolved.append(candidate["number"])
    recipients = sorted(matched or owners.keys())
    return (
        "assigned" if matched else "all_active_parents",
        [
            {
                "parent": int(key.rpartition("#")[2]),
                "owner": owner_token(owners[key]["session"]),
                "generation": owners[key]["generation"],
                "engine": owners[key]["session"].partition(":")[0],
                "state": "pending",
                "retryable": True,
            }
            for key in recipients
        ],
        unresolved,
    )


def _summary(repo: str, incident: Mapping[str, Any]) -> str:
    first = incident["occurrences"][0]
    candidate_ids = (
        ", ".join(f"#{pr['number']}" for pr in incident["candidates"]) or "なし"
    )
    test = first["test_id"] or first["job"]
    recovered = "（回復記録あり）" if incident["recovery"] else ""
    return (
        f"[main-ci:{incident['id']}] {repo} main {first['workflow']} 失敗{recovered}\n"
        f"対象 {test}\nSHA {first['sha']}\n"
        f"run {first['run_id']} (attempt {first['attempt']})\n"
        f"候補PR {candidate_ids}\n"
        f"tl ci-watch main-status --incident {incident['id']}"
    )


def _deliver(
    env: Mapping[str, str],
    repo: str,
    incident: dict[str, Any],
    target: dict[str, Any],
) -> tuple[str, bool]:
    state = "route_unavailable"
    try:
        with ownership_fence(env):
            owners = registry(env)
            parent = target["parent"]
            owner = owners.get(f"{repo}#{parent}", {})
            identity = owner.get("session", "")
            if (
                owner.get("status") != "active"
                or owner_token(identity) != target["owner"]
                or owner.get("generation") != target["generation"]
                or identity.partition(":")[0] != target["engine"]
            ):
                return "owner_changed", False
            bell = _summary(repo, incident)
            try:
                public(bell, owners, env)
            except BoardError:
                return "notice_contains_private_text", False
            if target["engine"] == "agy":
                return "awaiting_hook", False
            send = {"claude": notifiers.claude, "codex": notifiers.codex}.get(
                target["engine"]
            )
            assignment = receivers.active_assignment(env, repo, parent)
            if assignment is None or send is None:
                return state, True
            state = "notification_uncertain"
            result = send(
                env,
                receivers.ReceiverBell(
                    repo=repo,
                    parent=parent,
                    assignment_id=assignment.id,
                    engine=target["engine"],
                    owner_session=identity,
                    owner_generation=target["generation"],
                    idempotency_key=digest(
                        ["main-ci", incident["id"], identity, target["generation"]]
                    ),
                    bell=bell,
                ),
            )
            if result.accepted:
                return "notified", False
            if result.reason in {"route_unavailable", "receiver_not_accepting"}:
                return result.reason, result.retryable
    except (BoardError, OSError, ValueError, KeyError, TypeError):
        # Never expose exception text from private routes.
        return state, state == "route_unavailable"
    return state, False


def notify(
    env: Mapping[str, str],
    store: WatchStore,
    repo: str,
    incident: dict[str, Any],
) -> None:
    repo = repo.casefold()
    resolved = incident.get("delivery", {})
    targets = resolved.get("targets")
    if not targets:
        try:
            mode, targets, unresolved = _targets(env, repo, incident["candidates"])
        except (OSError, ValueError, TypeError, KeyError):
            mode, targets, unresolved = "parent_registry_unavailable", [], []
        resolved = {
            "mode": mode,
            "unresolved_prs": unresolved,
            "targets": targets,
            "reason": None
            if targets
            else ("no_active_parents" if mode == "all_active_parents" else mode),
        }
        incident["delivery"] = resolved
        with store.db:
            store.put("incident", incident["id"], incident)
    for target in targets:
        if not target["retryable"]:
            continue
        # If the process stops in the send boundary it cannot prove non-delivery.
        target.update(
            state="notification_uncertain",
            retryable=False,
            attempted_at=datetime.now(UTC).isoformat(),
        )
        with store.db:
            store.put("incident", incident["id"], incident)
        state, retryable = _deliver(env, repo, incident, target)
        target.update(state=state, retryable=retryable)
        with store.db:
            store.put("incident", incident["id"], incident)


def agy_notice(env: Mapping[str, str], identity: str) -> str:
    """Present a pinned broadcast or assignment on the existing Agy hook."""
    state_dir = directory(env).with_name("ci-watch") / "main"
    if not (state_dir / "observations.sqlite3").is_file():
        return ""
    try:
        with closing(WatchStore(state_dir, readonly=True)) as store:
            store.db.execute("BEGIN")
            repo = store.config()["repository"].casefold()
            incidents = store.rows("incident").values()
    except (OSError, ValueError, sqlite3.Error):
        return "[main-ci] 監視状態を読み取れません。tl ci-watch main-status で確認。"
    owners = registry(env)
    notices = [
        incident
        for incident in incidents
        if incident["recovery"] is None
        and any(
            target["state"] == "awaiting_hook"
            and (row := owners.get(f"{repo}#{target['parent']}", {})).get("status")
            == "active"
            and row.get("session") == identity
            and owner_token(identity) == target["owner"]
            and row.get("generation") == target["generation"]
            for target in incident.get("delivery", {}).get("targets", [])
        )
    ]
    if not notices:
        return ""
    bell = _summary(repo, notices[-1])
    public(bell, owners, env)
    return f"main CI 未回復 {len(notices)}件\n{bell}"
