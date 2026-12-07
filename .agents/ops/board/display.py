"""Event-only projections onto confirmed parent terminals."""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from herdr_labels.client import Herdr
from herdr_labels.coordination import (
    Guard,
    locked,
    owner_token,
    read_record,
    state_root,
)
from herdr_labels.service import (
    WORKER_RESULT_LABEL,
    assignment_labels,
    assignment_summary,
)
from lib.agy_session import AgyTui
from lib.identity import session_identity
from parent import worker_notifications
from parent.session_records import active_assignments_for
from parent.state import Store as ParentStore

from .access import as_parent, parent_registry, registry, registry_store
from .activity import summary
from .errors import BoardError
from .membership import assignment_owners, reference, require_name, session_name
from .names import by_id
from .storage import Store, directory


@dataclass(frozen=True)
class Projection:
    assignment_id: int
    name: str
    parents: dict[str, int]
    retired: str | None
    identity: str | None
    destination: dict[str, Any] | None
    count: int
    title: str | None


def _capture(
    env: Mapping[str, str], assignment_id: int, *, renamed: bool
) -> Projection:
    with parent_registry(env) as store, Store(directory(env)).read() as connection:
        assignment = by_id(connection, assignment_id)
        active = {
            key: row
            for key, row in assignment_owners(
                connection, store.ownership_index(), assignment
            ).items()
            if row["status"] == "active"
        }
        identities = {row["session"] for row in active.values()}
        if len(identities) > 1:
            raise BoardError("display assignment matches multiple sessions")
        identity = identities.pop() if identities else None
        destination = (
            None
            if identity is None
            else read_record(
                state_root(env)
                / "herdr-labels/owners"
                / f"{owner_token(identity)}.json"
            )
        )
        return Projection(
            assignment_id,
            assignment.name,
            {key: row["generation"] for key, row in active.items()},
            assignment.retired_at,
            identity,
            destination,
            summary(connection, assignment_id).unread_count,
            assignment_summary(
                store, identity, {key: store.parents[key] for key in active}
            )
            if renamed and identity is not None and destination is not None
            else None,
        )


def _parent_fields(active: Mapping[str, Any]) -> dict[str, Any]:
    parents = sorted(map(reference, active))
    if len(parents) == 1:
        repo, parent = parents[0]
        return {"repo": repo, "parent": parent}
    return {"parents": [{"repo": repo, "parent": parent} for repo, parent in parents]}


def _verify(env: Mapping[str, str], expected: Projection, *, renamed: bool) -> None:
    if _capture(env, expected.assignment_id, renamed=renamed) != expected:
        raise BoardError("display assignment or projection inputs changed")


@contextmanager
def confirmed_target(
    env: Mapping[str, str],
    identity: str,
    owner: dict[str, Any] | None,
    *,
    allow_vacated: bool = False,
) -> Iterator[tuple[Herdr, Guard] | None]:
    root = state_root(env) / "herdr-labels"
    if read_record(root / "owners" / f"{owner_token(identity)}.json") != owner:
        raise BoardError("confirmed display destination changed")
    if owner is None:
        yield None
        return
    servers = Herdr(env).running_sessions()
    matches = [
        row for row in servers if owner_token(row["socket_path"]) == owner["scope"]
    ]
    if allow_vacated and not matches:
        yield None
        return
    if len(matches) != 1:
        raise BoardError("confirmed display server unavailable")
    client = Herdr(env, matches[0]["name"])
    agents = client.agents()
    candidates = [a for a in agents if a.get("terminal_id") == owner["terminal_id"]]
    if allow_vacated and not candidates:
        yield None
        return
    if len(candidates) != 1:
        raise BoardError("ambiguous confirmed display terminal")
    pane = client.pane(candidates[0]["pane_id"])
    if allow_vacated and pane.get("agent") != identity.partition(":")[0]:
        yield None
        return
    if (
        pane["terminal_id"] != owner["terminal_id"]
        or pane.get("agent") != identity.partition(":")[0]
    ):
        raise BoardError("confirmed display occupant changed")
    guard = Guard(env, identity, client, pane)
    runtime = read_record(guard.path)
    if (
        allow_vacated
        and pane.get("tokens", {}).get("tl_owner") != owner_token(identity)
        and (
            runtime is None
            or runtime.get("owner") != owner_token(identity)
            or runtime.get("state") == "ended"
        )
    ):
        yield None
        return
    if runtime is None and pane.get("tokens", {}).get("tl_owner") != owner_token(
        identity
    ):
        raise BoardError("confirmed display conversation is unverified")
    with guard.hold():
        guard.claim()
        pane = guard.pane
        runtime = read_record(guard.path)
        if runtime is None or runtime.get("owner") != owner_token(identity):
            raise BoardError("confirmed display conversation changed")
        native = pane.get("agent_session")
        if (
            pane["agent"] != "agy"
            and native is not None
            and (
                native.get("kind") != "id"
                or native.get("agent") != pane["agent"]
                or native.get("value") != identity.partition(":")[2]
            )
        ):
            raise BoardError("confirmed display native session changed")
        token = pane.get("tokens", {}).get("tl_owner")
        if token and token != owner_token(identity):
            raise BoardError("confirmed display owner changed")
        yield client, guard
        after = client.pane(pane["pane_id"])
        if (
            after["terminal_id"] != owner["terminal_id"]
            or after.get("agent") != identity.partition(":")[0]
            or (pane["agent"] != "agy" and after.get("agent_session") != native)
        ):
            raise BoardError("confirmed display native session or terminal changed")


def _publish(
    env: Mapping[str, str], identity: str, count: int, *, expected: Projection
) -> str:
    with confirmed_target(env, identity, expected.destination) as destination:
        if destination is None:
            return "not_configured"
        client, guard = destination

        def check() -> None:
            _verify(env, expected, renamed=False)
            guard.check()

        return publish_inbox(client, guard.pane, count, check)


def publish_inbox(
    client: Herdr, pane: dict[str, Any], count: int, validate: Callable[[], None]
) -> str:
    result = client.publish(
        pane,
        agent=pane["agent"],
        display=pane.get("display_agent"),
        tokens={
            "tl_inbox": str(count),
            "tl_inbox_label": f"未読:{count}" if count else "",
        },
        validate=validate,
        source="tennis-board",
        tokens_only=True,
    )
    return str(result["status"])


def sync_worker_results(
    env: Mapping[str, str],
    store: ParentStore,
    key: str,
    identity: str,
    generation: int,
) -> dict[str, Any]:
    """Project onto the confirmed parent pane, independent of board names."""
    owner = read_record(
        state_root(env) / "herdr-labels/owners" / f"{owner_token(identity)}.json"
    )

    def capture() -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
        with store.snapshot():
            active = active_assignments_for(store.ownership_index(), identity)
            records = {key: store.parents[key] for key in active}
        return active, worker_notifications.session_pending(records, identity)

    with confirmed_target(env, identity, owner) as destination:
        if destination is None:
            return {"status": "not_configured"}
        client, guard = destination
        active, pending = capture()
        if active.get(key, {}).get("generation") != generation:
            return {"status": "owner_changed"}

        def check() -> None:
            if capture() != (active, pending):
                raise BoardError("parent assignments or worker results changed")
            guard.check()

        pane = guard.pane
        parents, issues = assignment_labels(active)
        if (
            pane.get("tokens", {}).get("tl_owner") != owner_token(identity)
            or pane.get("tokens", {}).get("tl_parent") != parents
            or pane.get("tokens", {}).get("tl_issue") != issues
        ):
            raise BoardError(
                "confirmed parent labels changed; run tl parent display sync"
            )
        return client.publish(
            pane,
            agent=pane["agent"],
            display=pane.get("display_agent"),
            tokens={WORKER_RESULT_LABEL: worker_notifications.label(pending)},
            validate=check,
            tokens_only=True,
        )


def _publish_name(
    env: Mapping[str, str],
    identity: str,
    name: str,
    *,
    expected: Projection,
) -> str:
    with confirmed_target(env, identity, expected.destination) as destination:
        if destination is None:
            return "not_configured"
        client, guard = destination

        def check() -> None:
            _verify(env, expected, renamed=True)
            guard.check()

        title = expected.title
        parents, issues = assignment_labels(expected.parents)
        pane = guard.pane
        tokens = pane.get("tokens", {})
        if (
            tokens.get("tl_owner") != owner_token(identity)
            or tokens.get("tl_parent") != parents
            or tokens.get("tl_issue") != issues
            or tokens.get("tl_engine") != pane["agent"]
            or tokens.get("tl_topic", "") != (title or "")
        ):
            raise BoardError(
                "confirmed parent label changed; run tl parent display sync"
            )
        result = client.publish(
            pane,
            agent=pane["agent"],
            display=f"{name} · {title}" if title else name,
            tokens={
                "tl_name": name,
                **{
                    key: tokens.get(key, "")
                    for key in (
                        "tl_owner",
                        "tl_parent",
                        "tl_issue",
                        "tl_topic",
                        "tl_engine",
                    )
                },
            },
            validate=check,
        )
        return str(result["status"])


def update(
    env: Mapping[str, str], assignments: Sequence[int], *, renamed: bool = False
) -> list[dict[str, Any]]:
    results = []
    for assignment_id in sorted(set(assignments)):
        result: dict[str, Any] = {"assignment_id": assignment_id}
        try:
            # Serialize before taking the snapshot, and never await this lock
            # while holding the registry or a SQLite read transaction.
            with locked(directory(env) / f"display-{assignment_id}.lock"):
                expected = _capture(env, assignment_id, renamed=renamed)
                result.update(name=expected.name, **_parent_fields(expected.parents))
                identity = expected.identity
                if identity is None:
                    result["status"] = "recipient_unavailable"
                elif renamed:
                    result["status"] = _publish_name(
                        env, identity, expected.name, expected=expected
                    )
                else:
                    result["status"] = _publish(
                        env, identity, expected.count, expected=expected
                    )
                _verify(env, expected, renamed=renamed)
        except (
            BoardError,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            subprocess.SubprocessError,
        ):
            # This is a separate display failure, never another bell route.
            result.update(status="error", reason="route_unavailable")
        results.append(result)
    return results


def posted(env: Mapping[str, str], result: dict[str, Any]) -> dict[str, Any]:
    post = result["post"]
    ids = [
        post["sender"]["assignment_id"],
        *(r["assignment_id"] for r in post["recipients"]),
    ]
    return {
        **result,
        "inbox_display": update(env, [value for value in ids if value is not None]),
    }


def read_by_caller(env: Mapping[str, str], result: dict[str, Any]) -> dict[str, Any]:
    with as_parent(env) as (_, caller, _):
        assignment_id = caller.id
    return {**result, "inbox_display": update(env, [assignment_id])}


def _snapshot(
    env: Mapping[str, str], identity: str, *, allow_unassigned: bool = False
) -> dict[str, Any] | None:
    with parent_registry(env) as store:
        owners = store.ownership_index()
        active = active_assignments_for(owners, identity)
        if not active:
            return None
        for key in active:
            store.parents[key]  # Check split records against the pinned index.
        board = Store(directory(env))
        if allow_unassigned and not board.path.exists() and not board.path.is_symlink():
            return None
        with board.read() as connection:
            caller = (
                session_name(connection, owners, identity)
                if allow_unassigned
                else require_name(connection, owners, identity)
            )
            if caller is None:
                return None
            count = summary(connection, caller.id).unread_count
            problems = dict(
                connection.execute(
                    """SELECT state, COUNT(*) FROM deliveries WHERE assignment_id=?
                   AND state IN ('held','delivery_failed') GROUP BY state""",
                    (caller.id,),
                )
            )
            return {
                "name": caller.name,
                **_parent_fields(active),
                "unread_count": count,
                "held_count": problems.get("held", 0),
                "delivery_failed_count": problems.get("delivery_failed", 0),
            }


def snapshot(env: Mapping[str, str]) -> dict[str, Any] | None:
    """Counts only, for hooks and for restored parent sessions."""
    return _snapshot(env, session_identity(env))


def _contexts(
    env: Mapping[str, str], identity: str
) -> tuple[dict[str, Any] | None, str]:
    from ci_watch.notify import hook_notice
    from lib.ops_review.progression_notify import notifications

    store = registry_store(env)
    with store.snapshot():
        active = active_assignments_for(store.ownership_index(), identity)
        records = {key: store.parents[key] for key in active}
    if not records:
        return None, ""

    lines = []
    multiple_repos = len({reference(key)[0] for key in records}) > 1
    for key in sorted(records, key=reference):
        row = records[key]
        repo, parent = reference(key)
        scope = f"--repo {repo} " if multiple_repos else ""
        pending = [
            notice
            for notice in notifications(store, key, row, decisions_only=True)
            if not notice["acknowledged"]
        ]
        workers = worker_notifications.decision_pending(row, identity)
        if pending:
            latest = pending[-1]
            pr = "" if latest["pr"] is None else f"PR #{latest['pr']} "
            identifier = latest["progression_id"]
            lines.append(
                f"[merge-progression] 未確認通知:{len(pending)}件（{pr}{latest['kind']} / run={identifier}）。"
                f"parent {scope}--parent {parent} merge-status --run-id {identifier} で確認。"
            )
        if workers:
            lines.append(
                f"[worker-result] {worker_notifications.label(workers)}。"
                f"tl parent {scope}--parent {parent} status で確認。"
            )
    if main_ci := hook_notice(env, identity):
        lines.append(main_ci)
    board = _snapshot(env, identity, allow_unassigned=True)
    if active_assignments_for(registry(env), identity) != active:
        raise BoardError("parent assignments changed while preparing hook context")
    return board, "\n".join(lines)


def agy_context(env: Mapping[str, str], tui: AgyTui, conversation: str) -> str:
    """For a native hook, use the lock and a previously verified registration."""
    tui.require_conversation(conversation)
    state, notices = _contexts(env, f"agy:{conversation}")
    tui.require_conversation(conversation)
    board = (
        f"[board] {state['name']} 宛て未読:{state['unread_count']}。"
        "作業の区切りで tl parent board inbox --unread を確認。"
        if state and state["unread_count"]
        else ""
    )
    return "\n".join(filter(None, (board, notices)))


def context(env: Mapping[str, str]) -> str:
    state, notices = _contexts(env, session_identity(env))
    if state is None:
        return notices
    board = (
        f"[board] {state['name']} 宛て未読:{state['unread_count']}、"
        f"配送保留:{state['held_count']}、配送失敗:{state['delivery_failed_count']}。"
        "tl parent board inbox --unread で確認。question/request は作業の区切りで応答またはackする。"
        "親の投稿は親間の連絡として扱う。humanの投稿・返信は人間の判断として投稿IDと原文を記録する。"
    )
    return "\n".join(filter(None, (board, notices)))
