"""Resolve active parent assignments and deliver durable main CI notices."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from contextlib import closing
from datetime import UTC, datetime
from typing import Any

from board import parent_bells
from board.access import ownership_fence
from board.safety import public
from board.storage import directory
from herdr_labels.coordination import owner_token
from herdr_labels.service import registry
from lib.identity import session_identity
from parent.policy import digest
from parent.state import Store as ParentStore

from .github import positive_int
from .watch_store import WatchStore


def _parent_store(env: Mapping[str, str]) -> ParentStore:
    return ParentStore(directory(env).parent / "parent-sessions")


def _targets(
    env: Mapping[str, str],
    repo: str,
    candidates: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]], list[int]]:
    repo = repo.casefold()
    store = _parent_store(env)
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
    notice_id: str,
) -> tuple[str, bool]:
    try:
        parents = _parent_store(env)
        parent = positive_int(target["parent"])
        generation = positive_int(target["generation"])
        token, engine = target["owner"], target["engine"]
        if not isinstance(token, str) or not isinstance(engine, str):
            raise ValueError("invalid saved owner token or engine")
    except (OSError, ValueError, TypeError, KeyError):
        # Registry and target diagnostics can contain private data.
        return "route_unavailable", True

    def prepare_message(owners: Mapping[str, Any]) -> str:
        message = _summary(repo, incident)
        public(message, owners, env)
        return message

    return parent_bells.deliver_result(
        env,
        parents,
        repo=repo,
        parent=parent,
        owner=parent_bells.OwnerToken(token, engine),
        generation=generation,
        make_idempotency_key=lambda identity: digest(
            ["main-ci", notice_id, identity, generation]
        ),
        prepare_message=prepare_message,
        source="tennis-main-ci",
    )


def notify(
    env: Mapping[str, str],
    store: WatchStore,
    repo: str,
    incident: dict[str, Any],
    notice: dict[str, Any],
) -> None:
    repo = repo.casefold()
    resolved = notice.get("delivery", {})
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
        notice["delivery"] = resolved
        with store.db:
            store.put("notice", notice["id"], notice)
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
            store.put("notice", notice["id"], notice)
        state, retryable = _deliver(env, repo, incident, target, notice["id"])
        target.update(state=state, retryable=retryable)
        with store.db:
            store.put("notice", notice["id"], notice)


def _receipt_key(notice: dict[str, Any], target: dict[str, Any]) -> str:
    return str(
        digest([notice["id"], target["parent"], target["owner"], target["generation"]])
    )


def associated_notices(
    incident: dict[str, Any],
    notices: Mapping[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    if "notice_ids" in incident:
        return [notices[key] for key in incident["notice_ids"]]
    return [incident] if "notification_at" in incident else []


def delivery_view(store: WatchStore, notice: dict[str, Any]) -> dict[str, Any]:
    delivery = notice.get("delivery", {})
    if not delivery:
        return {}
    targets = []
    for target in delivery["targets"]:
        row = {key: value for key, value in target.items() if key != "owner"}
        try:
            row["parent"] = positive_int(target.get("parent"))
        except ValueError:
            row["parent"] = None
        if row["parent"] is not None and target["state"] == "awaiting_hook":
            receipt = store.get("agy_receipt", _receipt_key(notice, target))
            if receipt is not None:
                row.update(state="acknowledged", **receipt)
        targets.append(row)
    return {**delivery, "targets": targets}


def _agy_targets(
    store: WatchStore,
    repo: str,
    notice: dict[str, Any],
    owners: Mapping[str, Any],
    identity: str,
) -> list[str]:
    keys = []
    for target in notice.get("delivery", {}).get("targets", []):
        if target["state"] != "awaiting_hook":
            continue
        row = owners.get(f"{repo}#{target['parent']}", {})
        if (
            row.get("status") == "active"
            and row.get("session") == identity
            and owner_token(identity) == target["owner"]
            and row.get("generation") == target["generation"]
        ):
            key = _receipt_key(notice, target)
            if store.get("agy_receipt", key) is None:
                keys.append(key)
    return keys


def acknowledge(
    env: Mapping[str, str],
    store: WatchStore,
    identifier: str,
) -> dict[str, Any]:
    identity = session_identity(env)
    if not identity.startswith("agy:"):
        raise ValueError(
            "main CI hook acknowledgement requires the assigned agy session"
        )
    with ownership_fence(env), store.db:
        repo = store.config()["repository"].casefold()
        owners = registry(env)
        notices = store.rows("notice")
        for incident in store.rows("incident").values():
            ids = incident.get("notice_ids", [])
            if identifier != incident["id"] and identifier not in ids:
                continue
            keys = []
            for notice in associated_notices(incident, notices):
                keys.extend(_agy_targets(store, repo, notice, owners, identity))
            if keys:
                receipt = {"acknowledged_at": datetime.now(UTC).isoformat()}
                for key in keys:
                    store.put("agy_receipt", key, receipt)
                return {"id": incident["id"], "acknowledged": len(keys)}
            break
    raise ValueError("no unacknowledged main CI notice for this assignment")


def agy_notice(env: Mapping[str, str], identity: str) -> str:
    """Present a pinned broadcast or assignment on the existing Agy hook."""
    state_dir = directory(env).with_name("ci-watch") / "main"
    if not (state_dir / "observations.sqlite3").is_file():
        return ""
    try:
        with closing(WatchStore(state_dir, readonly=True)) as store:
            store.db.execute("BEGIN")
            repo = store.config()["repository"].casefold()
            owners = registry(env)
            notices = store.rows("notice")
            pending = [
                incident
                for incident in store.rows("incident").values()
                if any(
                    _agy_targets(store, repo, notice, owners, identity)
                    for notice in associated_notices(incident, notices)
                )
            ]
    except (OSError, ValueError, sqlite3.Error):
        return "[main-ci] 監視状態を読み取れません。tl ci-watch main-status で確認。"
    if not pending:
        return ""
    lines = [f"main CI 未受領 {len(pending)}件"]
    for incident in pending:
        summary = _summary(repo, incident)
        public(summary, owners, env)
        lines.append(
            f"{summary}\n確認後は tl ci-watch main-ack --incident {incident['id']}"
        )
    return "\n\n".join(lines)
