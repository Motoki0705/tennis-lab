"""Event-only projections onto confirmed parent terminals."""

from __future__ import annotations

import copy
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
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
    issue_label,
    parent_summary,
)
from lib.agy_session import AgyTui
from lib.identity import session_identity
from parent import worker_notifications
from parent.session_records import assignments_for
from parent.state import Store as ParentStore

from . import receivers
from .access import _as_registered_parent, as_parent, parent_registry, registry
from .activity import summary
from .errors import BoardError
from .membership import assignment_owners, reference
from .names import by_id
from .storage import Store, directory, session_schema


@dataclass(frozen=True)
class Projection:
    assignment_id: int
    name: str
    repo: str
    parent: int
    retired: str | None
    owner: dict[str, Any] | None
    destination: dict[str, Any] | None
    count: int

    def inputs(self) -> tuple[Any, ...]:
        binding = (
            None
            if self.owner is None
            else tuple(
                self.owner.get(key)
                for key in ("session", "status", "generation", "display_summary")
            )
        )
        return (
            self.name,
            self.repo,
            self.parent,
            self.retired,
            binding,
            self.destination,
            self.count,
        )


def _capture(env: Mapping[str, str], assignment_id: int) -> Projection:
    with parent_registry(env) as registry, Store(directory(env)).read() as connection:
        assignment = by_id(connection, assignment_id)
        repo, parent = assignment.repo, assignment.parent
        key = f"{repo}#{parent}"
        if session_schema(connection):
            owners = assignment_owners(
                connection, registry.ownership_index(), assignment
            )
            # The display projection still expects a single issue label.
            key = next(iter(owners)) if len(owners) == 1 else ""
            if key:
                repo, parent = reference(key)
        owner = copy.deepcopy(registry.parents.get(key)) if key else None
        retired = assignment.retired_at
        destination = (
            None
            if retired or owner is None or owner["status"] != "active"
            else read_record(
                state_root(env)
                / "herdr-labels/owners"
                / f"{owner_token(owner['session'])}.json"
            )
        )
        return Projection(
            assignment_id,
            assignment.name,
            repo,
            parent,
            retired,
            owner,
            destination,
            summary(connection, assignment_id).unread_count,
        )


def _verify(env: Mapping[str, str], expected: Projection) -> None:
    if _capture(env, expected.assignment_id).inputs() != expected.inputs():
        raise BoardError("display assignment or projection inputs changed")


@contextmanager
def _confirmed_target(
    env: Mapping[str, str],
    identity: str,
    owner: dict[str, Any] | None,
) -> Iterator[tuple[Herdr, Guard] | None]:
    root = state_root(env) / "herdr-labels"
    if read_record(root / "owners" / f"{owner_token(identity)}.json") != owner:
        raise BoardError("confirmed display destination changed")
    if owner is None:
        yield None
        return
    servers = Herdr(env).call("session", "list", "--json")["sessions"]
    matches = [
        row
        for row in servers
        if row.get("running")
        and row.get("socket_path")
        and owner_token(str(Path(row["socket_path"]).resolve())) == owner["scope"]
    ]
    if len(matches) != 1:
        raise BoardError("confirmed display server unavailable")
    client = Herdr(env, matches[0]["name"])
    agents = client.call("agent", "list")["agents"]
    candidates = [a for a in agents if a.get("terminal_id") == owner["terminal_id"]]
    if len(candidates) != 1:
        raise BoardError("ambiguous confirmed display terminal")
    pane = client.pane(candidates[0]["pane_id"])
    if (
        pane["terminal_id"] != owner["terminal_id"]
        or pane.get("agent") != identity.partition(":")[0]
    ):
        raise BoardError("confirmed display occupant changed")
    guard = Guard(env, identity, client, pane)
    runtime = read_record(guard.path)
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
    with _confirmed_target(env, identity, expected.destination) as destination:
        if destination is None:
            return "not_configured"
        client, guard = destination

        def check() -> None:
            _verify(env, expected)
            guard.check()

        check()
        pane = guard.pane
        desired = {
            "tl_inbox": str(count),
            "tl_inbox_label": f"未読:{count}" if count else "",
        }
        if all(pane.get("tokens", {}).get(k, "") == v for k, v in desired.items()):
            return "unchanged"
        before = {k: v for k, v in pane.items() if k != "tokens"}
        other_tokens = {
            k: v for k, v in pane.get("tokens", {}).items() if k not in desired
        }
        check()
        args = ["pane", "report-metadata", pane["pane_id"], "--source", "tennis-board"]
        for key, value in desired.items():
            args.extend(
                ["--token", f"{key}={value}"] if value else ["--clear-token", key]
            )
        client.call(*args)
        after = client.pane(pane["pane_id"])
        check()
        if (
            any(
                after.get(k) != before.get(k)
                for k in ("terminal_id", "agent", "display_agent")
            )
            or any(
                after.get("tokens", {}).get(k, "") != value
                for k, value in desired.items()
            )
            or {k: v for k, v in after.get("tokens", {}).items() if k not in desired}
            != other_tokens
        ):
            raise BoardError("unread display readback mismatch")
    return "updated"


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
    expected = ("active", identity, generation)

    def current() -> tuple[tuple[Any, ...], dict[str, Any]]:
        row = store.read_record(key, casefold=True) or {}
        return (row.get("status"), row.get("session"), row.get("generation")), row

    with _confirmed_target(env, identity, owner) as destination:
        if destination is None:
            return {"status": "not_configured"}
        client, guard = destination
        binding, record = current()
        if binding != expected:
            return {"status": "owner_changed"}

        def check() -> None:
            binding, now = current()
            if binding != expected or now.get(worker_notifications.FIELD) != record.get(
                worker_notifications.FIELD
            ):
                raise BoardError("parent assignment or worker results changed")
            guard.check()

        row = guard.pane
        if (
            row.get("tokens", {}).get("tl_owner") != owner_token(identity)
            or row.get("tokens", {}).get("tl_parent") != key
        ):
            raise BoardError(
                "confirmed parent label changed; run tl parent display sync"
            )
        label = worker_notifications.label(
            worker_notifications.pending(record, identity)
        )
        return client.publish(
            row,
            agent=row["agent"],
            display=row.get("display_agent"),
            tokens={WORKER_RESULT_LABEL: label},
            validate=check,
            tokens_only=True,
        )


def _publish_name(
    env: Mapping[str, str],
    owner: Mapping[str, Any],
    repo: str,
    parent: int,
    name: str,
    *,
    expected: Projection,
) -> str:
    identity = owner["session"]
    with _confirmed_target(env, identity, expected.destination) as destination:
        if destination is None:
            return "not_configured"
        client, guard = destination

        def check() -> None:
            _verify(env, expected)
            guard.check()

        check()
        # The parent record is the only source of the summary. A token left by
        # an older title-based label, or a summary not yet synchronized, is an
        # error rather than text to carry over into the renamed label.
        summary = parent_summary(env, f"{repo}#{parent}", owner)
        pane = guard.pane
        tokens = pane.get("tokens", {})
        if (
            tokens.get("tl_owner") != owner_token(identity)
            or tokens.get("tl_parent") != f"{repo}#{parent}"
            or tokens.get("tl_issue") != issue_label(parent)
            or tokens.get("tl_engine") != pane["agent"]
            or tokens.get("tl_topic") != summary
        ):
            raise BoardError(
                "confirmed parent label changed; run tl parent display sync"
            )
        result = client.publish(
            pane,
            agent=pane["agent"],
            display=f"{name} · {summary}",
            tokens={
                "tl_name": name,
                **{
                    key: tokens[key]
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
                expected = _capture(env, assignment_id)
                name, repo, parent = expected.name, expected.repo, expected.parent
                result.update(name=name, repo=repo, parent=parent)
                owner = expected.owner
                if expected.retired or not owner or owner["status"] != "active":
                    result["status"] = "recipient_unavailable"
                elif renamed:
                    result["status"] = _publish_name(
                        env, owner, repo, parent, name, expected=expected
                    )
                else:
                    result["status"] = _publish(
                        env, owner["session"], expected.count, expected=expected
                    )
                _verify(env, expected)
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
    owned = [
        key
        for key, row in assignments_for(registry(env), identity).items()
        if row["status"] == "active"
    ]
    if not owned:
        return None
    if allow_unassigned:
        repo, parent = reference(owned[0])
        if receivers.active_assignment(env, repo, parent) is None:
            return None
    with _as_registered_parent(env, identity) as (connection, caller, owners):
        count = summary(connection, caller.id).unread_count
        rows = connection.execute(
            """SELECT state, COUNT(*) FROM deliveries WHERE assignment_id=?
               AND state IN ('held','delivery_failed') GROUP BY state""",
            (caller.id,),
        ).fetchall()
        problems = dict(rows)
        active = [
            key
            for key, row in assignments_for(owners, identity).items()
            if row["status"] == "active"
        ]
        repo, parent = (
            reference(active[0]) if len(active) == 1 else (caller.repo, caller.parent)
        )
        return {
            "name": caller.name,
            "repo": repo,
            "parent": parent,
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
    from lib.ops_review.progression_notify import notifications

    store = ParentStore(state_root(env) / "parent-sessions")
    with store.snapshot():
        owned = next(
            (
                (key, store.parents[key])
                for key, row in store.ownership_index().items()
                if row["session"] == identity and row["status"] == "active"
            ),
            None,
        )
    if owned is None:
        return None, ""
    key, row = owned
    notices = notifications(store, row)
    pending = [notice for notice in notices if not notice["acknowledged"]]
    workers = worker_notifications.pending(row, identity)
    snapshot = _snapshot(env, identity, allow_unassigned=bool(notices or workers))
    if not pending and not workers:
        return snapshot, ""
    current = registry(env).get(key, {})
    if any(
        current.get(field) != row[field]
        for field in ("session", "generation", "status")
    ):
        return snapshot, ""
    lines = []
    if pending:
        latest = max(
            pending, key=lambda notice: (notice["created_at"], notice["event_id"])
        )
        pr = "" if latest["pr"] is None else f"PR #{latest['pr']} "
        identifier = latest["progression_id"]
        lines.append(
            f"[merge-progression] 未確認通知:{len(pending)}件（{pr}{latest['kind']} / run={identifier}）。"
            f"parent --parent {latest['parent_issue']} merge-status --run-id {identifier} で確認。"
        )
    if workers:
        parent = key.rpartition("#")[2]
        lines.append(
            f"[worker-result] {worker_notifications.label(workers)}。"
            f"tl parent --parent {parent} status で確認。"
        )
    return snapshot, "\n".join(lines)


def agy_context(env: Mapping[str, str], tui: AgyTui, conversation: str) -> str:
    """For a native hook, use the lock and a previously verified registration."""
    from ci_watch.notify import agy_notice

    tui.require_conversation(conversation)
    state, progression = _contexts(env, f"agy:{conversation}")
    main_ci = agy_notice(env, f"agy:{conversation}")
    tui.require_conversation(conversation)
    count = state["unread_count"] if state else 0
    board = (
        f"[board] 未読:{count}。作業の区切りで tl parent board inbox --unread を確認。"
        if count
        else ""
    )
    return "\n".join(filter(None, (board, progression, main_ci)))


def context(env: Mapping[str, str]) -> str:
    state, progression = _contexts(env, session_identity(env))
    if state is None:
        return progression
    board = (
        f"[board] {state['name']}（#{state['parent']}）宛て未読:{state['unread_count']}、"
        f"配送保留:{state['held_count']}、配送失敗:{state['delivery_failed_count']}。"
        "tl parent board inbox --unread で確認。question/request は作業の区切りで応答またはackする。"
        "親の投稿は親間の連絡として扱う。humanの投稿・返信は人間の判断として投稿IDと原文を記録する。"
    )
    return "\n".join(filter(None, (board, progression)))
