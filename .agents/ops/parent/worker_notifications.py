"""Durable terminal results for the owner of a manual worker."""

from __future__ import annotations

import re
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from herdr_labels.coordination import owner_token
from lib.identity import PARENT_ENGINES

from . import notification_owners, worker_result, worker_slots
from .policy import digest
from .session_records import dispatcher_owned
from .state import Store

FIELD = "worker_result_notifications"
PUBLIC_FIELDS = ("id", "child", "worker", "result", "reason", "finished_at", "delivery")
LEGACY_UNSENT = {
    "owner_changed",
    "receiver_not_accepting",
    "receiver_paused",
    "route_unavailable",
}


def retryable_delivery(delivery: Mapping[str, Any]) -> bool:
    if "retryable" in delivery:
        return delivery["retryable"] is True
    # The previous writer persisted these pre-transport verdicts as states.
    # Its initial notification_uncertain state carries no such evidence.
    return delivery.get("state") in LEGACY_UNSENT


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
        "delivery": {
            **delivery("pending", engine if engine in PARENT_ENGINES else None, None),
            "retryable": True,
        },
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
    if notice is not None:
        _send(env, store, repo, parent, owner, notice["generation"], notice["id"])


def _message(parent: int, notice: Mapping[str, Any]) -> str:
    identifier = notice["id"]
    reason = f" ({notice['reason']})" if notice["reason"] else ""
    return (
        f"[worker-result:{identifier}] parent #{parent} child #{notice['child']}"
        f" {notice['worker']} {notice['result']}{reason}。"
        f"tl parent --parent {parent} receive-worker --result-id {identifier}"
    )


def _save_delivery(
    store: Store,
    key: str,
    notice: dict[str, Any],
    delivery: dict[str, Any],
) -> None:
    with store.locked():
        row = store.parents.get(key, {})
        saved = row.get(FIELD, {}).get(notice["id"])
        if (
            saved is not None
            and saved["owner"] == notice["owner"]
            and saved["generation"] == notice["generation"]
            and saved["delivery"] == notice["delivery"]
            and saved.get("delivery_attempt") == notice.get("delivery_attempt")
        ):
            # An in-flight receipt can finish during handoff. Change only the
            # matched attempt's outcome, retaining the receipt ID and any ack.
            saved["delivery"] = delivery
            store.save()


def _send(
    env: Mapping[str, str],
    store: Store,
    repo: str,
    parent: int,
    owner: str,
    generation: int,
    identifier: str,
) -> None:
    from board import parent_bells

    repo = repo.casefold()
    key = f"{repo}#{parent}"
    engine = owner.partition(":")[0]
    with store.locked():
        row = store.parents.get(key, {})
        saved = _owned_notice(row, owner, identifier)
        if (
            row.get("generation") != generation
            or saved is None
            or saved["acknowledged"]
            or not current_turn(row, saved)
            or not retryable_delivery(saved["delivery"])
        ):
            return
        # As in main CI, a crash after this save can leave an accepted send.
        # Only a verified negative outcome can make this receipt retryable again.
        saved["delivery"] = {
            **parent_bells.delivery("notification_uncertain", engine, time.time()),
            "retryable": False,
        }
        saved["delivery_attempt"] = {
            "owner": owner_token(owner),
            "generation": generation,
        }
        notice = saved.copy()
        store.save()
    result, retryable = parent_bells.deliver_result(
        env,
        store,
        repo=repo,
        parent=parent,
        owner=owner,
        generation=generation,
        make_idempotency_key=lambda _: identifier,
        source="tennis-worker-result",
        prepare_message=lambda _: _message(parent, notice),
    )
    _save_delivery(
        store,
        key,
        notice,
        {
            **parent_bells.delivery(result, engine, time.time()),
            # This verdict is returned before entering the transport. A
            # successor can claim the receipt only after an accepted handoff.
            "retryable": retryable or result == "owner_changed",
        },
    )
    if result != "owner_changed":
        project_display(env, store, repo, parent, owner, generation)


def reconcile(
    env: Mapping[str, str],
    store: Store,
    repo: str,
    parent: int,
    owner: str,
    *,
    generation: int | None = None,
) -> None:
    """Reconcile the specified manual assignment on CLI or receiver activity."""
    from board import notifiers, parent_bells, receivers
    from board.errors import BoardError

    from .manual_workers import recover_followup

    key = f"{repo.casefold()}#{parent}"
    try:
        row = store.read_record(key, casefold=True) or {}
        if not _owned(row, owner) or (
            generation is not None and row["generation"] != generation
        ):
            return
        generation = row["generation"]
        for child, worker, _ in worker_slots.workers(row.get("tasks", {})):
            recover_followup(store, key, row, child, worker)
        row = store.read_record(key, casefold=True) or {}
        if not _owned(row, owner) or row["generation"] != generation:
            return
        owners = notification_owners.sources(row)
        for notice in row.get(FIELD, {}).values():
            if (
                notice["acknowledged"]
                or not notification_owners.matches(owners, notice)
                or not current_turn(row, notice)
            ):
                continue
            delivery = notice["delivery"]
            if retryable_delivery(delivery):
                if delivery["state"] == "pending" or (
                    parent_bells.shared_registry(env, store)
                    and receivers.has_bound_route(env, owner)
                ):
                    _send(env, store, repo, parent, owner, generation, notice["id"])
            elif (
                delivery["state"] == "notification_uncertain"
                and delivery["engine"] == "codex"
                and parent_bells.shared_registry(env, store)
                and notifiers.codex_receipt(
                    env,
                    notice["id"],
                    notice.get("delivery_attempt", notice)["owner"],
                    _message(parent, notice),
                )
            ):
                _save_delivery(
                    store,
                    key,
                    notice,
                    {
                        **parent_bells.delivery("notified", "codex", time.time()),
                        "retryable": False,
                    },
                )
    except (BoardError, OSError, ValueError, KeyError, TypeError):
        # This maintenance path cannot turn the caller's operation into a
        # failure. Pending results remain readable through the normal CLI.
        print(
            "worker result reconciliation: state or route unavailable", file=sys.stderr
        )


def _owned(row: Mapping[str, Any], identity: str | None) -> bool:
    return (
        identity is not None
        and row.get("status") == "active"
        and row.get("session") == identity
        and not dispatcher_owned(row)
    )


def _owned_notice(
    row: Mapping[str, Any], identity: str | None, identifier: str
) -> dict[str, Any] | None:
    if identity is None or not _owned(row, identity):
        return None
    notice: dict[str, Any] | None = row.get(FIELD, {}).get(identifier)
    if notice is not None and notification_owners.matches(
        notification_owners.sources(row), notice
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
    return available(row, identity)


def current_turn(row: Mapping[str, Any], notice: Mapping[str, Any]) -> bool:
    from .manual_workers import worker_runs

    task = worker_slots.record(row, notice["child"], notice["worker"])
    delegation = task.get("delegation_id")
    if delegation is not None and notice.get("delegation_id", delegation) != delegation:
        return False
    latest = next(
        (run for run in reversed(worker_runs(task)) if run["delegation_id"] == delegation),
        None,
    )
    followup = task.get("manual_followup")
    directory = followup.get("run_dir") if followup else None
    run_id = Path(latest["run_dir"]).name if latest else None
    if followup and directory and run_id in (None, Path(directory).name):
        return _identifier(followup) == notice["id"]
    if run_id is None:
        return not followup
    if "run_dir_id" in notice:
        return notice["run_dir_id"] == run_id
    # Older notices bind the directory through their ID. Registered runs can
    # have a recovered follow-up in history rather than the current series.
    return any(
        saved.get("run_dir")
        and Path(saved["run_dir"]).name == run_id
        and _identifier(saved) == notice["id"]
        for saved in task.get("manual_followup_history", {}).values()
    )


def decision_pending(row: Mapping[str, Any], identity: str | None) -> list[dict[str, Any]]:
    return available(row, identity, current_only=True)


def available(
    row: Mapping[str, Any],
    identity: str | None,
    *,
    include_handled: bool = False,
    current_only: bool = False,
    include_received_decisions: bool = False,
) -> list[dict[str, Any]]:
    if identity is None or not _owned(row, identity) or not row.get(FIELD):
        return []
    owners = notification_owners.sources(row)
    notices = [
        {field: notice[field] for field in PUBLIC_FIELDS}
        for notice in row[FIELD].values()
        if notification_owners.matches(owners, notice)
        and (not current_only or current_turn(row, notice))
        and (
            include_handled
            or not notice["acknowledged"]
            or (include_received_decisions and notice["result"] == "needs_parent")
        )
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
    store: Store,
    key: str,
    identity: str,
    identifier: str,
    *,
    expected_generation: int | None = None,
) -> dict[str, Any]:
    if not re.fullmatch(r"[0-9a-f]{64}", identifier):
        raise ValueError("invalid worker result ID")
    with store.operation(key), store.locked():
        row = store.parents.get(key, {})
        if (
            expected_generation is not None
            and row.get("generation") != expected_generation
        ):
            return {}
        notice = _owned_notice(row, identity, identifier)
        if notice is None:
            if expected_generation is not None:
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
