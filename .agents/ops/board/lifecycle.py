"""Parent restoration callbacks, always outside the registry writer lock."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from lib.identity import session_identity
from parent import worker_notifications
from parent.session_records import active_assignments_for

from .access import as_parent, registry_store
from .delivery import dispatch
from .display import snapshot, update
from .membership import reference
from .notifiers import configured
from .receivers import bind_receiver


def restored(env: Mapping[str, str]) -> dict[str, Any]:
    receiver = bind_receiver(env)
    with as_parent(env) as (_, caller, _):
        assignment_id = caller.id
    deliveries = deliver_held(env, assignment_id=assignment_id)
    displays = update(env, [assignment_id])
    failed = any(row["delivery_state"] == "delivery_failed" for row in deliveries)
    return {
        "status": "error"
        if failed or any(row["status"] == "error" for row in displays)
        else "ok",
        "receiver": receiver,
        "deliveries": deliveries,
        "inbox_display": displays,
        "inbox": snapshot(env),
    }


def deliver_held(
    env: Mapping[str, str], *, assignment_id: int | None = None
) -> list[dict[str, Any]]:
    identity = session_identity(env)
    with as_parent(env) as (_, caller, owners):
        if assignment_id is not None and assignment_id != caller.id:
            return []
        assignment_id = caller.id
        active = active_assignments_for(owners, identity)
    deliveries = dispatch(
        env, configured(env), assignment_id=assignment_id, held_only=True
    )
    store = registry_store(env)
    for key, owner in active.items():
        repo, parent = reference(key)
        worker_notifications.reconcile(
            env, store, repo, parent, identity, generation=owner["generation"]
        )
    return deliveries
