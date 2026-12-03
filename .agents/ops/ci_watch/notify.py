"""Resolve active parent assignments and deliver durable main CI notices."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from contextlib import closing
from datetime import UTC, datetime
from typing import Any

from board import parent_bells
from board.access import ownership_fence, registry, registry_store
from board.safety import public
from board.storage import directory
from herdr_labels.coordination import owner_token
from lib.identity import PARENT_ENGINES, session_identity
from parent import notification_owners
from parent.policy import digest
from parent.state import Store as ParentStore

from .github import positive_int
from .watch_store import WatchStore

SEND_KEY_VERSION = 2
RECEIPT_STATES = {
    "awaiting_hook",
    "notified",
    "notification_uncertain",
    "owner_changed",
    "pending",
    "receiver_not_accepting",
    "receiver_paused",
    "route_unavailable",
}


def _candidate_matches(
    candidates: list[dict[str, Any]],
    tasks: dict[str, dict[str, Any]],
) -> tuple[set[str], list[int], list[int]]:
    matched: set[str] = set()
    unresolved: list[int] = []
    ambiguous: list[int] = []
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
            if matches:
                ambiguous.append(candidate["number"])
    return matched, unresolved, ambiguous


def _target_state(owner: Mapping[str, Any]) -> str:
    status = owner.get("status")
    if status != "active":
        return {
            "handoff_pending": "target_handoff_pending",
            "released": "target_released",
        }.get(status, "target_unavailable")
    engine = owner["session"].partition(":")[0]
    if engine == "dispatcher-reservation":
        return "target_not_accepted"
    return "pending" if engine in PARENT_ENGINES else "target_unavailable"


def _target(parent: int, owner: Mapping[str, Any]) -> dict[str, Any]:
    state = _target_state(owner)
    target = {"parent": parent, "state": state, "retryable": True}
    if state == "pending":
        target.update(
            owner=owner_token(owner["session"]),
            generation=owner["generation"],
            engine=owner["session"].partition(":")[0],
        )
    else:
        target["awaiting_owner"] = True
    return target


def _awaiting_owner(target: Mapping[str, Any]) -> bool:
    return target.get("awaiting_owner") is True or (
        target.get("engine") == "dispatcher-reservation" and target["retryable"]
    )


def _resolve_delivery(
    env: Mapping[str, str],
    repo: str,
    candidates: list[dict[str, Any]],
    saved: dict[str, Any],
) -> dict[str, Any]:
    previous = saved.get("targets") or []
    ambiguous_prs = saved.get("ambiguous_prs", [])
    if previous and not (ambiguous_prs or any(map(_awaiting_owner, previous))):
        return saved
    # Once a candidate pointed to more than one parent, only a later unique
    # match for that candidate can add a delivery. A missing row cannot turn
    # a previously assigned or ambiguous notice into a broadcast.
    recheck_prs = set(ambiguous_prs)
    lookup = (
        [candidate for candidate in candidates if candidate["number"] in recheck_prs]
        if recheck_prs
        else []
        if previous
        else candidates
    )
    store = registry_store(env)
    with store.consistent_snapshot(hold_lock=True):
        owners = {
            key: owner
            for key, owner in store.ownership_index().items()
            if key.startswith(f"{repo}#")
        }
        tasks = dict(store.worker_tasks(owners)) if lookup and owners else {}
    matched, unresolved, ambiguous = _candidate_matches(lookup, tasks)
    if recheck_prs:
        ambiguous = unresolved + sorted(recheck_prs - {row["number"] for row in lookup})
        unresolved = sorted(
            (set(saved["unresolved_prs"]) - recheck_prs) | set(ambiguous)
        )
    elif previous:
        unresolved = saved["unresolved_prs"]
    mode = saved["mode"] if previous else "assigned"
    if not (previous or matched or ambiguous):
        mode = "all_active_parents"
        matched = {
            key for key, owner in owners.items() if _target_state(owner) == "pending"
        }
    targets = [
        _target(parent, owners.get(f"{repo}#{parent}", {}))
        if _awaiting_owner(target) and type(parent := target.get("parent")) is int
        else target
        for target in previous
    ]
    recorded = {
        target["parent"] for target in targets if type(target.get("parent")) is int
    }
    for key in sorted(matched):
        parent = int(key.rpartition("#")[2])
        if parent not in recorded:
            targets.append(_target(parent, owners[key]))
    held = {target["state"] for target in targets if _awaiting_owner(target)}
    reason = None
    if ambiguous:
        reason = "candidate_parent_ambiguous"
    elif held:
        reason = next(iter(held)) if len(held) == 1 else "target_ownership_pending"
    elif not targets:
        reason = "no_active_parents"
    return {
        "mode": mode,
        "unresolved_prs": unresolved,
        **({"ambiguous_prs": ambiguous} if ambiguous else {}),
        "targets": targets,
        "reason": reason,
    }


def _summary(repo: str, incident: Mapping[str, Any], marker: str, parent: int) -> str:
    first = incident["occurrences"][0]
    candidate_ids = (
        ", ".join(f"#{pr['number']}" for pr in incident["candidates"]) or "なし"
    )
    test = first["test_id"] or first["job"]
    recovered = "（回復記録あり）" if incident["recovery"] else ""
    return (
        f"{marker} {repo} main {first['workflow']} 失敗{recovered}（担当親 #{parent}）\n"
        f"対象 {test}\nSHA {first['sha']}\n"
        f"run {first['run_id']} (attempt {first['attempt']})\n"
        f"候補PR {candidate_ids}\n"
        f"tl ci-watch main-status --incident {incident['id']}\n"
        f"確認後は tl ci-watch main-ack --incident {incident['id']} --parent {parent}"
    )


def _deliver(
    env: Mapping[str, str],
    repo: str,
    incident: dict[str, Any],
    target: dict[str, Any],
    notice: dict[str, Any],
) -> tuple[str, bool]:
    try:
        parents = registry_store(env)
        parent = positive_int(target["parent"])
        generation = positive_int(target["generation"])
        token, engine = target["owner"], target["engine"]
        if not isinstance(token, str) or not isinstance(engine, str):
            raise ValueError("invalid saved owner token or engine")
    except (OSError, ValueError, TypeError, KeyError):
        # Registry and target diagnostics can contain private data.
        return "route_unavailable", True

    notice_id = notice["id"]
    version = notice.get("send_key_version", 1)
    if type(version) is not int or version not in (1, SEND_KEY_VERSION):
        return "unknown_send_key_version", False
    if version == SEND_KEY_VERSION:
        marker = f"[main-ci:{repo}#{parent}:{notice_id}]"
        key_fields = ["main-ci", repo, parent, notice_id]
    else:
        marker = f"[main-ci:{incident['id']}]"
        key_fields = ["main-ci", notice_id]

    def prepare_message(owners: Mapping[str, Any]) -> str:
        message = _summary(repo, incident, marker, parent)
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
            [*key_fields, identity, generation]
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
    saved = notice.get("delivery", {})
    try:
        resolved = _resolve_delivery(env, repo, incident["candidates"], saved)
    except (OSError, ValueError, TypeError, KeyError):
        resolved = saved or {
            "mode": "parent_registry_unavailable",
            "unresolved_prs": [],
            "targets": [],
            "reason": "parent_registry_unavailable",
        }
    if resolved != saved:
        notice["delivery"] = resolved
        with store.db:
            store.put("notice", notice["id"], notice)
    for target in resolved.get("targets") or []:
        if _awaiting_owner(target) or not target["retryable"]:
            continue
        receipt = _receipt_key(notice, target)
        if receipt is not None and store.get("agy_receipt", receipt) is not None:
            continue
        # If the process stops in the send boundary it cannot prove non-delivery.
        target.update(
            state="notification_uncertain",
            retryable=False,
            attempted_at=datetime.now(UTC).isoformat(),
        )
        with store.db:
            store.put("notice", notice["id"], notice)
        state, retryable = _deliver(env, repo, incident, target, notice)
        target.update(state=state, retryable=retryable)
        with store.db:
            store.put("notice", notice["id"], notice)


def _receipt_key(notice: dict[str, Any], target: dict[str, Any]) -> str | None:
    try:
        parent = positive_int(target.get("parent"))
        generation = positive_int(target.get("generation"))
    except ValueError:
        return None
    owner = target.get("owner")
    if not isinstance(owner, str):
        return None
    return digest([notice["id"], parent, owner, generation])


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
        if (
            target["state"] in RECEIPT_STATES
            and (key := _receipt_key(notice, target)) is not None
        ):
            receipt = store.get("agy_receipt", key)
            if receipt is not None:
                row.update(
                    state="acknowledged", acknowledged_at=receipt["acknowledged_at"]
                )
                if "generation" in receipt:
                    row["acknowledged_generation"] = receipt["generation"]
        targets.append(row)
    return {**delivery, "targets": targets}


def _pending_targets(
    store: WatchStore,
    parents: ParentStore,
    repo: str,
    notice: dict[str, Any],
    assignments: Mapping[str, Any],
    identity: str,
    parent: int | None,
    *,
    acknowledge: bool = False,
) -> list[tuple[int, int, str]]:
    keys = []
    for target in notice.get("delivery", {}).get("targets", []):
        receipt = _receipt_key(notice, target)
        if target["state"] not in RECEIPT_STATES or receipt is None:
            continue
        target_parent = positive_int(target["parent"])
        if parent is not None and target_parent != parent:
            continue
        key = f"{repo}#{target_parent}"
        row = assignments.get(key, {})
        if row.get("status") != "active" or row.get("session") != identity:
            continue
        generation = row["generation"]
        awaits_receipt = target["state"] == "awaiting_hook" or (
            acknowledge and target["state"] == "notified"
        )
        if target["generation"] == generation and not awaits_receipt:
            continue
        if not notification_owners.matches(
            notification_owners.sources(parents.parents[key]), target
        ):
            continue
        if store.get("agy_receipt", receipt) is None:
            keys.append((target_parent, generation, receipt))
    return keys


def acknowledge(
    env: Mapping[str, str],
    store: WatchStore,
    identifier: str,
    *,
    parent: int | None = None,
) -> dict[str, Any]:
    identity = session_identity(env)
    if parent is not None:
        parent = positive_int(parent)
    parents = registry_store(env)
    with ownership_fence(env), parents.snapshot(), store.db:
        store.db.execute("BEGIN IMMEDIATE")
        repo = store.config()["repository"].casefold()
        owners = parents.ownership_index()
        notices = store.rows("notice")
        for incident in store.rows("incident").values():
            ids = incident.get("notice_ids", [])
            if identifier != incident["id"] and identifier not in ids:
                continue
            targets = [
                target
                for notice in associated_notices(incident, notices)
                for target in _pending_targets(
                    store,
                    parents,
                    repo,
                    notice,
                    owners,
                    identity,
                    parent,
                    acknowledge=True,
                )
            ]
            if len({target_parent for target_parent, _, _ in targets}) > 1:
                raise ValueError(
                    "multiple parents have unacknowledged notices; specify --parent"
                )
            if targets:
                at = datetime.now(UTC).isoformat()
                # Preserve the original key for watchers pinned before handoff.
                for _, generation, key in targets:
                    store.put(
                        "agy_receipt",
                        key,
                        {"acknowledged_at": at, "generation": generation},
                    )
                return {"id": incident["id"], "acknowledged": len(targets)}
            break
    raise ValueError("no unacknowledged main CI notice for this assignment")


def _pending_incidents(
    env: Mapping[str, str],
    identity: str,
    *,
    repo: str | None = None,
    parent: int | None = None,
) -> list[tuple[dict[str, Any], str, int, int]]:
    state_dir = directory(env).with_name("ci-watch") / "main"
    if not (state_dir / "observations.sqlite3").is_file():
        return []
    parents = registry_store(env)
    with closing(WatchStore(state_dir, readonly=True)) as store, parents.snapshot():
        store.db.execute("BEGIN")
        repository = store.config()["repository"].casefold()
        if repo is not None and repo.casefold() != repository:
            return []
        owners = parents.ownership_index()
        notices = store.rows("notice")
        return [
            (incident, repository, number, generation)
            for incident in store.rows("incident").values()
            for number, generation in sorted(
                {
                    (target_parent, generation)
                    for notice in associated_notices(incident, notices)
                    for target_parent, generation, _ in _pending_targets(
                        store, parents, repository, notice, owners, identity, parent
                    )
                }
            )
        ]


def status(
    env: Mapping[str, str], identity: str, repo: str, parent: int
) -> dict[str, Any]:
    try:
        pending = [
            {"id": incident["id"], "parent": parent, "generation": generation}
            for incident, _, _, generation in _pending_incidents(
                env, identity, repo=repo, parent=parent
            )
        ]
        if pending:
            public(pending, registry(env), env)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
        return {"main_ci_error": "main_ci_state_unavailable"}
    return {"main_ci_pending": pending} if pending else {}


def hook_notice(env: Mapping[str, str], identity: str) -> str:
    """Present notices still awaiting this session's receipt."""
    try:
        pending = _pending_incidents(env, identity)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
        return "[main-ci] 監視状態を読み取れません。tl ci-watch main-status で確認。"
    if not pending:
        return ""
    lines = [f"main CI 未受領 {len(pending)}件"]
    owners = registry(env)
    for incident, repo, parent, _ in pending:
        summary = _summary(repo, incident, f"[main-ci:{incident['id']}]", parent)
        public(summary, owners, env)
        lines.append(summary)
    return "\n\n".join(lines)
