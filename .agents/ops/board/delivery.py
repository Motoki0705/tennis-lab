"""Injectable, durable bell dispatch. No runtime transports are installed here."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from herdr_labels.coordination import locked
from lib.identity import SESSION_ENGINES, session_identity
from registry.session_records import assignments_for

from .access import ownership_fence, parent_registry, parent_state
from .errors import BoardError
from .membership import assignment_owners, session_name
from .names import by_id, resolve_name, timestamp
from .records import REASONS, post_row, recipient_views
from .safety import public
from .storage import Store, directory, session_schema


@dataclass(frozen=True)
class Notification:
    post_id: str
    assignment_id: int
    name: str
    repo: str | None
    parent: int | None
    engine: str
    idempotency_key: str
    sender_name: str
    sender_repo: str | None
    sender_parent: int | None
    kind: str
    owner_session: str
    owner_generation: int | None

    @property
    def bell(self) -> str:
        sender = (
            self.sender_name
            if self.sender_parent is None
            else f"{self.sender_name} ({self.sender_repo}#{self.sender_parent})"
        )
        return f"[board:{self.post_id}] {sender} {self.kind}: tl lead board read {self.post_id}"


@dataclass(frozen=True)
class NotificationResult:
    accepted: bool
    reason: str | None = None
    # True certifies that the route did not accept a bell. An ambiguous send
    # must never claim this, even when an exception looks transient.
    retryable: bool = False


Notifiers = Mapping[str, Callable[[Notification], NotificationResult]]


@dataclass
class FakeNotifier:
    """In-memory route acceptance, deduplication and known-unsent failures."""

    accepting: bool = True
    fail_once_for: set[int] = field(default_factory=set)
    calls: list[Notification] = field(default_factory=list)
    accepted: dict[str, Notification] = field(default_factory=dict)

    def __call__(self, notification: Notification) -> NotificationResult:
        self.calls.append(notification)
        if notification.idempotency_key in self.accepted:
            return NotificationResult(True)
        if not self.accepting:
            return NotificationResult(False, "receiver_not_accepting", True)
        if notification.assignment_id in self.fail_once_for:
            self.fail_once_for.remove(notification.assignment_id)
            return NotificationResult(False, "route_unavailable", True)
        self.accepted[notification.idempotency_key] = notification
        return NotificationResult(True)


def notification_result(value: Any) -> NotificationResult:
    if (
        isinstance(value, NotificationResult)
        and type(value.accepted) is bool
        and type(value.retryable) is bool
    ):
        if value.accepted and value.reason is None and not value.retryable:
            return value
        if not value.accepted and value.reason == "receiver_paused" and value.retryable:
            return value
        if (
            not value.accepted
            and value.reason in REASONS
            and value.reason
            not in {"recipient_unavailable", "recipient_retired", "awaiting_hook"}
            and not (value.reason == "notification_uncertain" and value.retryable)
        ):
            return value
    return NotificationResult(False, "notification_uncertain")


def held_for_name(env: Mapping[str, str], name: str) -> list[dict[str, Any]]:
    """Read held recipient rows without clearing them or attempting delivery."""
    store = Store(directory(env))
    with parent_state(env) as parents, store.read() as connection:
        assignment = resolve_name(connection, name)
        ids = connection.execute(
            "SELECT post_id FROM deliveries WHERE assignment_id=? AND state='held' ORDER BY post_id",
            (assignment.id,),
        ).fetchall()
        result = [
            dict(post_id=post_id, **row)
            for (post_id,) in ids
            for row in recipient_views(connection, post_id)
            if row["assignment_id"] == assignment.id
        ]
        public(result, parents, env)
        return result


def dispatch(
    env: Mapping[str, str],
    notifiers: Notifiers,
    *,
    post_id: str | None = None,
    assignment_id: int | None | Literal["all"] = "all",
    held_only: bool = False,
    retry_only: bool = False,
) -> list[dict[str, Any]]:
    """Trusted hook/API entry. Recheck the destination owner for every attempt.

    A durable uncertainty marker is committed BEFORE calling a route. A process
    crash, exception or malformed result therefore cannot cause automatic
    duplicate sends. Only a certified unsent failure may be retried. Never hold
    a SQLite transaction while calling a notifier. With retry_only, recheck the
    active sender under each short registry lock, leave held rows alone and report
    attempts/skips from inside the notification lock. Omitting assignment_id
    selects all recipients; explicit None selects only the reserved human.
    The common ownership fence spans each attempt, while registry/DB locks
    cover only preparation and result persistence, never notifier I/O.
    """
    if set(notifiers) - {"claude", "codex"}:
        raise BoardError("unknown board notification engine")
    store = Store(directory(env))
    filters: list[str] = []
    params: list[Any] = []
    if post_id is not None:
        filters.append("post_id=?")
        params.append(post_id)
    if assignment_id != "all":
        filters.append("assignment_id IS ?")
        params.append(assignment_id)
    if held_only:
        filters.append("(state='held' OR (state='pending' AND reason='awaiting_hook'))")
    where = " WHERE " + " AND ".join(filters) if filters else ""
    with locked(store.directory / "notifications.lock"):
        reports: dict[tuple[str, int | None], dict[str, Any]] = {}
        with store.read() as connection:
            items = connection.execute(
                "SELECT post_id, assignment_id FROM deliveries"
                + where
                + " ORDER BY post_id, assignment_id",
                params,
            ).fetchall()
        for target_post, target_id in items:
            report = {"attempted": False, "outcome": "skipped", "skip_reason": None}
            reports[target_post, target_id] = report
            if target_id is None:
                # The human receives posts through Web polling, without a bell.
                report["skip_reason"] = "human_recipient"
                continue
            with ownership_fence(env):
                with parent_state(env) as parents, store.transaction() as connection:
                    if retry_only:
                        # Initial CLI authorization predates notifications.lock.
                        # Fence the caller again before any delivery mutation;
                        # the ownership fence spans the notifier and its result.
                        try:
                            caller_identity = session_identity(env)
                        except ValueError:
                            raise BoardError(
                                "invalid notification retry identity"
                            ) from None
                        post = post_row(connection, target_post)
                        caller_assignments = assignments_for(parents, caller_identity)
                        sender_assignment = session_name(
                            connection, parents, caller_identity
                        )
                        if (
                            not any(
                                item["status"] == "active"
                                for item in caller_assignments.values()
                            )
                            or sender_assignment is None
                            or sender_assignment.id != post["sender_assignment_id"]
                        ):
                            raise BoardError(
                                "only the active post sender may retry its notifications"
                            )
                    row = connection.execute(
                        "SELECT state, retryable, idempotency_key, reason FROM deliveries WHERE post_id=? AND assignment_id=?",
                        (target_post, target_id),
                    ).fetchone()
                    if row[0] == "notified":
                        report["skip_reason"] = "already_notified"
                        continue
                    if row[0] == "delivery_failed" and not row[1]:
                        report["skip_reason"] = (
                            "notification_uncertain"
                            if row[3] == "notification_uncertain"
                            else "not_retryable"
                        )
                        continue
                    recipient = next(
                        r
                        for r in recipient_views(connection, target_post)
                        if r["assignment_id"] == target_id
                    )
                    if recipient["read_at"] is not None:
                        report["skip_reason"] = "already_read"
                        continue  # Explicit read/response already made the bell unnecessary.
                    if retry_only and row[0] == "held":
                        report["skip_reason"] = "held"
                        continue
                    report["outcome"] = "failed"
                    assignment = by_id(connection, target_id)
                    owners = assignment_owners(connection, parents, assignment)
                    if not owners:
                        report["skip_reason"] = "recipient_retired"
                        connection.execute(
                            "UPDATE deliveries SET state='delivery_failed', reason='recipient_retired', retryable=0 WHERE post_id=? AND assignment_id=?",
                            (target_post, target_id),
                        )
                        continue
                    active = [
                        owner
                        for owner in owners.values()
                        if owner["status"] == "active"
                    ]
                    if not active:
                        report["skip_reason"] = "recipient_unavailable"
                        connection.execute(
                            "UPDATE deliveries SET state='held', reason='recipient_unavailable', retryable=1 WHERE post_id=? AND assignment_id=?",
                            (target_post, target_id),
                        )
                        continue
                    identity = active[0]["session"]
                    engine = identity.partition(":")[0]
                    if engine not in SESSION_ENGINES:
                        raise BoardError("invalid recipient engine identity")
                    if engine == "agy":
                        connection.execute(
                            """UPDATE deliveries SET state='pending', reason='awaiting_hook',
                               retryable=0, engine=? WHERE post_id=? AND assignment_id=?""",
                            (engine, target_post, target_id),
                        )
                        report.update(outcome="skipped", skip_reason="awaiting_hook")
                        continue
                    notifier = notifiers.get(engine)
                    if notifier is None:
                        report["skip_reason"] = "notifier_unconfigured"
                        connection.execute(
                            "UPDATE deliveries SET state='delivery_failed', reason='notifier_unconfigured', retryable=1, engine=? WHERE post_id=? AND assignment_id=?",
                            (engine, target_post, target_id),
                        )
                        continue
                    post = post_row(connection, target_post)
                    sessions = session_schema(connection)
                    notification = Notification(
                        target_post,
                        target_id,
                        recipient["name"],
                        None if sessions else assignment.repo,
                        None if sessions else assignment.parent,
                        engine,
                        row[2],
                        post["sender_name"],
                        post["sender_repo"],
                        post["sender_parent"],
                        post["kind"],
                        identity,
                        None if sessions else active[0]["generation"],
                    )
                    public(
                        [notification.bell, notification.name, notification.repo],
                        parents,
                        env,
                    )
                    connection.execute(
                        """UPDATE deliveries SET state='delivery_failed', reason='notification_uncertain', retryable=0,
                           engine=?, attempts=attempts+1, attempted_at=? WHERE post_id=? AND assignment_id=?""",
                        (
                            engine,
                            timestamp(datetime.now(UTC)),
                            target_post,
                            target_id,
                        ),
                    )
                report["attempted"] = True
                try:
                    outcome = notification_result(notifier(notification))
                except Exception:
                    # Exception text may contain private runtime destinations.
                    outcome = NotificationResult(False, "notification_uncertain")
                reason: str | None
                held = outcome.reason == "receiver_paused"
                if held:
                    state, reason = "held", "recipient_unavailable"
                    report.update(outcome="skipped", skip_reason=reason)
                else:
                    state = "notified" if outcome.accepted else "delivery_failed"
                    reason = outcome.reason
                    report["outcome"] = "notified" if outcome.accepted else "failed"
                with parent_state(env), store.transaction() as connection:
                    connection.execute(
                        "UPDATE deliveries SET state=?, reason=?, retryable=?, notified_at=? WHERE post_id=? AND assignment_id=?",
                        (
                            state,
                            reason,
                            int(outcome.retryable),
                            timestamp(datetime.now(UTC)) if outcome.accepted else None,
                            target_post,
                            target_id,
                        ),
                    )
        with parent_registry(env) as registry, store.read() as connection:
            result = [
                dict(post_id=p, **row, **(reports[p, a] if retry_only else {}))
                for p, a in items
                for row in recipient_views(connection, p)
                if row["assignment_id"] == a
            ]
            public(result, registry.ownership_index(), env)
            return result


def dispatch_held(
    env: Mapping[str, str], name: str, notifiers: Notifiers
) -> list[dict[str, Any]]:
    with Store(directory(env)).read() as connection:
        assignment = resolve_name(connection, name)
    return dispatch(env, notifiers, assignment_id=assignment.id, held_only=True)
