"""Lead restoration callbacks, always outside the registry writer lock."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .access import as_parent
from .delivery import dispatch
from .display import snapshot, update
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
    with as_parent(env) as (_, caller, owners):
        if assignment_id is not None and assignment_id != caller.id:
            return []
        assignment_id = caller.id
    deliveries = dispatch(
        env, configured(env), assignment_id=assignment_id, held_only=True
    )
    return deliveries
