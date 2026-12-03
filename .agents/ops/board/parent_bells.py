"""Route private operational notices to an exact parent assignment."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from herdr_labels.coordination import owner_token
from parent.state import Store

from . import notifiers, receivers
from .access import ownership_fence, registry
from .delivery import Notification, NotificationResult, notification_result
from .errors import BoardError
from .storage import directory


@dataclass(frozen=True)
class OwnerToken:
    value: str
    engine: str


def delivery(state: str, engine: str | None, at: float | None) -> dict[str, Any]:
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
    state, _ = deliver_result(
        env,
        store,
        repo=repo,
        parent=parent,
        owner=owner,
        generation=generation,
        make_idempotency_key=lambda _: idempotency_key,
        prepare_message=lambda _: message,
        source=source,
    )
    return state


def deliver_result(
    env: Mapping[str, str],
    store: Store,
    *,
    repo: str,
    parent: int,
    owner: str | OwnerToken,
    generation: int,
    make_idempotency_key: Callable[[str], str],
    prepare_message: Callable[[Mapping[str, Any]], str],
    source: str,
) -> tuple[str, bool]:
    """Return the delivery state and whether a retry is safe.

    Prepare the message against the fenced registry snapshot. A BoardError
    from preparation rejects private text. The verified identity is available
    for generating keys used by earlier delivery attempts.
    """
    failure = ("route_unavailable", True)
    try:
        # A separate registry cannot borrow a matching board receiver.
        if not shared_registry(env, store):
            return failure
        with ownership_fence(env):
            owners = registry(env)
            row = owners.get(f"{repo}#{parent}", {})
            if row.get("status") != "active" or row.get("generation") != generation:
                return "owner_changed", False
            identity = row["session"]
            engine = identity.partition(":")[0]
            if isinstance(owner, OwnerToken):
                same_owner = (owner.value, owner.engine) == (
                    owner_token(identity),
                    engine,
                )
            else:
                same_owner = owner == identity
            if not same_owner:
                return "owner_changed", False
            try:
                message = prepare_message(owners)
            except BoardError:
                return "notice_contains_private_text", False
            if engine == "agy":
                return "awaiting_hook", False
            assignment = receivers.active_assignment(env, repo, parent)
            if assignment is None:
                return failure
            bell = receivers.ReceiverBell(
                repo=repo,
                parent=parent,
                assignment_id=assignment.id,
                engine=engine,
                owner_session=identity,
                owner_generation=generation,
                idempotency_key=make_idempotency_key(identity),
                bell=message,
                source=source,
            )
            failure = ("notification_uncertain", False)
            outcome = notification_result(send(env, bell))
            if outcome.accepted:
                return "notified", False
            if outcome.reason in {
                "route_unavailable",
                "receiver_not_accepting",
                "receiver_paused",
            }:
                return outcome.reason, outcome.retryable
    except Exception:
        # Adapters can raise after sending. Their diagnostics can contain
        # private destinations, so persist only the evidence at this boundary.
        return failure
    return failure
