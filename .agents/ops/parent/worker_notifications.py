"""Durable results for the owner of a manual worker's automatic follow-up."""

from __future__ import annotations

import re
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from herdr_labels.coordination import owner_token
from lib.identity import PARENT_ENGINES

from . import worker_result
from .policy import digest
from .session_records import dispatcher_owned
from .state import Store

FIELD = "worker_result_notifications"
PUBLIC_FIELDS = ("id", "child", "worker", "result", "reason", "finished_at", "delivery")


def _identifier(followup: Mapping[str, Any]) -> str:
    return digest(
        [
            "worker-result",
            followup["id"],
            Path(followup["run_dir"]).name,
            owner_token(followup["owner"]),
            followup["generation"],
        ]
    )


def record(
    row: dict[str, Any], followup: dict[str, Any], child: int, worker: str
) -> dict[str, Any] | None:
    """The caller saves this receipt together with the terminal transition."""
    from board.parent_bells import delivery

    identifier = _identifier(followup)
    notices = row.setdefault(FIELD, {})
    if identifier in notices:
        return None
    now = time.time()
    engine = followup["owner"].partition(":")[0]
    notice = {
        "id": identifier,
        "child": child,
        "worker": worker,
        "delegation_id": followup["delegation_id"],
        "followup_id": followup["id"],
        "run_dir_id": Path(followup["run_dir"]).name,
        "result": followup["state"],
        "reason": worker_result.notice_reason(followup["reason"]),
        "finished_at": now,
        "owner": owner_token(followup["owner"]),
        "generation": followup["generation"],
        "acknowledged": False,
        # A crash around a send leaves a visible result without implying it
        # was accepted or permitting a second send with unknown side effects.
        "delivery": delivery(
            "notification_uncertain", engine if engine in PARENT_ENGINES else None, now
        ),
    }
    notices[identifier] = notice
    return notice


def publish(
    env: Mapping[str, str],
    store: Store,
    repo: str,
    parent: int,
    owner: str,
    notice: dict[str, Any] | None,
) -> None:
    if notice is None:
        return
    from board import parent_bells

    repo = repo.casefold()
    identifier, generation = notice["id"], notice["generation"]
    reason = f" ({notice['reason']})" if notice["reason"] else ""
    result = parent_bells.deliver(
        env,
        store,
        repo=repo,
        parent=parent,
        owner=owner,
        generation=generation,
        idempotency_key=identifier,
        source="tennis-worker-result",
        message=(
            f"[worker-result:{identifier}] parent #{parent} child #{notice['child']}"
            f" {notice['worker']} {notice['result']}{reason}。"
            f"tl parent --parent {parent} inspect-worker --child {notice['child']}"
            f" --worker {notice['worker']} --result-id {identifier}"
        ),
    )
    with store.locked():
        row = store.parents.get(f"{repo}#{parent}", {})
        saved = row.get(FIELD, {}).get(identifier)
        if saved is not None and saved["delivery"] == notice["delivery"]:
            saved["delivery"] = parent_bells.delivery(
                result, notice["delivery"]["engine"], time.time()
            )
            store.save()
    if result != "owner_changed":
        project_display(env, store, repo, parent, owner, generation)


def _owned(row: Mapping[str, Any], identity: str | None) -> bool:
    return (
        identity is not None
        and row.get("status") == "active"
        and row.get("session") == identity
        and not dispatcher_owned(row)
    )


def _matches(notice: Mapping[str, Any], owner: str, generation: int) -> bool:
    return bool(notice["owner"] == owner and notice["generation"] == generation)


def _owned_notice(
    row: Mapping[str, Any], identity: str | None, identifier: str
) -> dict[str, Any] | None:
    if identity is None or not _owned(row, identity):
        return None
    notice: dict[str, Any] | None = row.get(FIELD, {}).get(identifier)
    if notice is not None and _matches(
        notice, owner_token(identity), row["generation"]
    ):
        return notice
    return None


def for_run(
    row: Mapping[str, Any],
    identity: str | None,
    child: int,
    worker: str,
    followup: Mapping[str, Any] | None,
    directory: Path | None,
) -> str | None:
    """Find the notice for this exact series and terminal run, including read receipts."""
    if (
        identity is None
        or not row.get(FIELD)
        or followup is None
        or directory is None
        or followup["run_dir"] != str(directory)
    ):
        return None
    identifier = _identifier(followup)
    notice = _owned_notice(row, identity, identifier)
    if (
        notice is not None
        and notice["child"] == child
        and notice["worker"] == worker
        # Pre-existing receipts already bind the series and run in their ID.
        and notice.get("delegation_id", followup["delegation_id"])
        == followup["delegation_id"]
        and notice.get("followup_id", followup["id"]) == followup["id"]
        and notice.get("run_dir_id", directory.name) == directory.name
    ):
        return identifier
    return None


def mark_handled(
    row: Mapping[str, Any], identity: str | None, identifier: str | None
) -> bool:
    if identifier is None:
        return False
    notice = _owned_notice(row, identity, identifier)
    if notice is None or notice["acknowledged"]:
        return False
    notice["acknowledged"] = True
    return True


def pending(row: Mapping[str, Any], identity: str | None) -> list[dict[str, Any]]:
    if identity is None or not _owned(row, identity) or not row.get(FIELD):
        return []
    owner = owner_token(identity)
    notices = [
        {field: notice[field] for field in PUBLIC_FIELDS}
        for notice in row[FIELD].values()
        if _matches(notice, owner, row["generation"]) and not notice["acknowledged"]
    ]
    return sorted(notices, key=lambda notice: (notice["finished_at"], notice["id"]))


def session_pending(
    records: Mapping[str, dict[str, Any]], identity: str
) -> list[dict[str, Any]]:
    return sorted(
        (notice for row in records.values() for notice in pending(row, identity)),
        key=lambda notice: (notice["finished_at"], notice["id"]),
    )


def summary(notices: list[dict[str, Any]]) -> dict[str, Any]:
    now = time.time() if notices else 0
    return {
        "count": len(notices),
        "pending": [
            {**notice, "age_seconds": max(0, int(now - notice["finished_at"]))}
            for notice in notices
        ],
    }


def response_fields(
    row: Mapping[str, Any], identity: str | None, *, include_empty: bool = False
) -> dict[str, Any]:
    notices = pending(row, identity)
    if notices or (include_empty and _owned(row, identity)):
        return {"worker_results": summary(notices)}
    return {}


def cli_response(
    store: Store, key: str, identity: str, *, include_empty: bool = False
) -> dict[str, Any]:
    try:
        row = store.read_record(key, casefold=True) or {}
        return response_fields(row, identity, include_empty=include_empty)
    except (OSError, ValueError, KeyError, TypeError):
        return {"worker_results_error": "worker_result_state_unavailable"}


def label(notices: list[dict[str, Any]]) -> str:
    if not notices:
        return ""
    oldest = notices[0]
    age = max(0, int(time.time() - oldest["finished_at"]))
    elapsed = f"{age}秒" if age < 60 else f"{age // 60}分"
    return f"未対応:{len(notices)}件 #{oldest['child']} {elapsed}"


def acknowledge(
    store: Store, key: str, identity: str, identifier: str, *, if_current: bool = False
) -> dict[str, Any]:
    if not re.fullmatch(r"[0-9a-f]{64}", identifier):
        raise ValueError("invalid worker result ID")
    with store.operation(key), store.locked():
        row = store.parents.get(key, {})
        notice = _owned_notice(row, identity, identifier)
        if notice is None:
            if if_current:
                return {}
            raise ValueError("worker result does not belong to the current assignment")
        changed = mark_handled(row, identity, identifier)
        if changed:
            store.save()
        return {
            "id": identifier,
            "child": notice["child"],
            "worker": notice["worker"],
            "acknowledged": True,
            "generation": row["generation"],
            "changed": changed,
        }


def refresh_display(
    env: Mapping[str, str],
    store: Store,
    repo: str,
    parent: int,
    owner: str,
    generation: int,
) -> dict[str, Any]:
    from board import display, parent_bells
    from board.errors import BoardError

    try:
        if parent_bells.shared_registry(env, store):
            return display.sync_worker_results(
                env, store, f"{repo.casefold()}#{parent}", owner, generation
            )
    except (BoardError, OSError, ValueError, KeyError, TypeError):
        return {"status": "error", "reason": "route_unavailable"}
    return {"status": "not_configured"}


def project_display(
    env: Mapping[str, str],
    store: Store,
    repo: str,
    parent: int,
    owner: str,
    generation: int,
) -> None:
    display = refresh_display(env, store, repo, parent, owner, generation)
    if display.get("reason"):
        print(f"worker result display: {display['reason']}", file=sys.stderr)
