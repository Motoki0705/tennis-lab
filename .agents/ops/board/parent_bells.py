"""Route private operational notices to an exact parent assignment."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from herdr_labels.service import registry
from parent.state import Store

from . import notifiers, receivers
from .access import ownership_fence
from .delivery import Notification, NotificationResult, notification_result
from .storage import directory


def delivery(state: str, engine: str | None, at: float) -> dict[str, Any]:
    return {
        "state": state,
        "reason": None if state == "notified" else state,
        "engine": engine,
        "at": at,
    }


def shared_registry(env: Mapping[str, str], store: Store) -> bool:
    board_directory: Path = directory(env)
    return store.directory.absolute() == board_directory.parent / "parent-sessions"


def send(
    env: Mapping[str, str], bell: Notification | receivers.ReceiverBell
) -> NotificationResult:
    """Send under the caller's ownership fence. The adapter checks the binding."""
    adapter = {"claude": notifiers.claude, "codex": notifiers.codex}.get(bell.engine)
    if adapter is None:
        return NotificationResult(False, "route_unavailable", True)
    return adapter(env, bell)


def deliver(
    env: Mapping[str, str],
    store: Store,
    *,
    repo: str,
    parent: int,
    owner: str,
    generation: int,
    idempotency_key: str,
    message: str,
    source: str,
) -> str:
    engine = owner.partition(":")[0]
    failure = "route_unavailable"
    try:
        # A separate registry cannot borrow a matching board receiver.
        if not shared_registry(env, store):
            return failure
        with ownership_fence(env):
            row = registry(env).get(f"{repo}#{parent}", {})
            if (
                row.get("status") != "active"
                or row.get("session") != owner
                or row.get("generation") != generation
            ):
                return "owner_changed"
            if engine == "agy":
                return "awaiting_hook"
            assignment = receivers.active_assignment(env, repo, parent)
            if assignment is None:
                return failure
            bell = receivers.ReceiverBell(
                repo=repo,
                parent=parent,
                assignment_id=assignment.id,
                engine=engine,
                owner_session=owner,
                owner_generation=generation,
                idempotency_key=idempotency_key,
                bell=message,
                source=source,
            )
            failure = "notification_uncertain"
            outcome = notification_result(send(env, bell))
            if outcome.accepted:
                return "notified"
            if outcome.reason in {"route_unavailable", "receiver_not_accepting"}:
                return outcome.reason
    except Exception:
        # Adapters can raise after sending. Their diagnostics can contain
        # private destinations, so persist only the evidence at this boundary.
        return failure
    return failure
