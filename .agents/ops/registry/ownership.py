"""Serialize local assignment changes. External services run outside the lock."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal
from uuid import uuid4

from lib.identity import native_runtime, session_identity

from .session_records import (
    assignment_summary,
    legacy_automatic_owner,
    project_summary,
    read_session,
    require_finished_jobs,
    save_session,
    session_assignments,
)
from .state import (
    Store,
    assignment_timestamp,
    confirm_owner_mode,
    set_assignment_status,
    state_directory,
)

Action = Literal["start", "summary", "offer", "accept", "finish"]


@dataclass(frozen=True)
class Change:
    predecessor: str | None = None
    problem: str | None = None


def current() -> list[dict[str, Any]]:
    identity = session_identity(os.environ)
    store = Store(state_directory())
    with store.consistent_snapshot(hold_lock=True):
        result = []
        for key, row in sorted(session_assignments(store, identity).items()):
            repo, _, issue = key.rpartition("#")
            result.append(
                {
                    "repo": repo,
                    "issue": int(issue),
                    "status": row["status"],
                    "generation": row["generation"],
                }
            )
        return result


def _require_session_board(store: Store, key: str, identity: str) -> None:
    """A v7 board cannot represent multiple assignments for the same session."""
    if session_assignments(store, identity).keys() - {key}:
        from board.storage import Store as BoardStore
        from board.storage import directory, session_schema

        with BoardStore(directory(os.environ)).read() as connection:
            if not session_schema(connection):
                raise ValueError("multiple assignments require board schema 8")


def _can_change(
    row: dict[str, Any], identity: str, action: Action, recover: bool
) -> None:
    status = row.get("status")
    same = row.get("session") == identity
    require_finished_jobs(row)
    if same and legacy_automatic_owner(row):
        raise ValueError("自動実行の記録は別の対話セッションへ引き継いでください。")
    if action == "start":
        if row and (not same or status == "handoff_pending"):
            raise ValueError("既存の担当があります。引継ぎが必要です。")
    elif action == "accept":
        if status not in {"handoff_pending", "ended", "released"} and not (
            status == "active" and not same and recover
        ):
            raise ValueError(
                "引継ぎ待ちの担当がありません。中断した担当は停止を確認して --recover を指定してください。"
            )
    elif not same or status != "active":
        raise ValueError("このセッションは担当中ではありません。")


def change(
    repo: str,
    issue: int,
    action: Action,
    *,
    summary: str | None = None,
    note: str | None = None,
    recover: bool = False,
) -> Change:
    from board.safety import public

    identity = session_identity(os.environ)
    if "AGENT_RUNTIME_RUN_DIR" in os.environ or "AGENT_RUNTIME_TASK_ID" in os.environ:
        raise ValueError("担当操作は対話セッションから実行してください。")
    key = f"{repo.casefold()}#{issue}"
    store = Store(state_directory())
    token = uuid4().hex
    predecessor = None
    with store.operation(key), store.ownership(), store.locked():
        row = store.parents.get(key, {})
        saved = read_session(store, identity)
        if saved and saved.mode != "manual":
            raise ValueError("対話セッションの担当だけを変更できます。")
        if note:
            public(note, store.ownership_index(), os.environ)
            notes = row.get("lead_notes", [])
            if not isinstance(notes, list) or any(
                not isinstance(n, dict) for n in notes
            ):
                raise ValueError("担当メモを読み取れません。")
            last = notes[-1] if notes else {}
            if (
                row.get("session") == identity
                and last.get("action") == action
                and last.get("note") == note
                and last.get("generation") == row["generation"]
                and row["status"]
                == {
                    "offer": "handoff_pending",
                    "accept": "active",
                    "finish": "released",
                }[action]
            ):
                return Change(
                    row.get("lead_predecessor") if action == "accept" else None
                )
        _can_change(row, identity, action, recover)
        before = row.copy()
        if action in ("offer", "finish"):
            set_assignment_status(
                row, "released" if action == "finish" else "handoff_pending"
            )
            text = saved.display_summary if saved else None
        else:
            _require_session_board(store, key, identity)
            text = (
                summary
                if action == "summary"
                else assignment_summary(store, identity, row, summary)
            )
            if action == "accept" or row.get("status") != "active":
                if (
                    row
                    and row["session"] != identity
                    and not row["session"].startswith("dispatcher-reservation:")
                ):
                    predecessor = row["session"]
                if predecessor is not None:
                    row["lead_predecessor"] = predecessor
                else:
                    row.pop("lead_predecessor", None)
                if "dispatch" in row:
                    row["dispatch_history"] = [
                        *row.get("dispatch_history", []),
                        row.pop("dispatch"),
                    ]
                # Keep opaque historical fields, including task and review evidence.
                row.setdefault("tasks", {})
                row.setdefault("reviews", [])
                row.update(
                    session=identity,
                    generation=row.get("generation", 0) + 1,
                    assignment_origin="handoff" if action == "accept" else "register",
                )
                set_assignment_status(row, "active", mode="manual")
                store.parents[key] = row
            if action in ("start", "accept"):
                runtime = native_runtime()
                if runtime:
                    row["owner_runtime"] = {
                        **runtime,
                        "session": identity,
                        "generation": row["generation"],
                    }
                elif "owner_runtime" in row and (
                    not isinstance(row["owner_runtime"], dict)
                    or row["owner_runtime"].get("generation") != row["generation"]
                ):
                    row.pop("owner_runtime")
        if note:
            row.setdefault("lead_notes", []).append(
                {
                    "action": action,
                    "note": note,
                    "generation": row["generation"],
                    "at": assignment_timestamp(),
                    "recovery": recover,
                }
            )
        try:
            with save_session(store, identity, "manual", text) as record:
                changed = row != before
                if action not in ("finish", "offer"):
                    for other in session_assignments(store, identity):
                        peer = store.parents[other]
                        if legacy_automatic_owner(peer):
                            raise ValueError(
                                "自動実行と対話セッションの兼任はできません。"
                            )
                        changed |= confirm_owner_mode(peer, "manual")
                        changed |= project_summary(peer, record)
                if changed:
                    row["lead_change"] = token
                    store.save()
        except (OSError, ValueError) as exc:
            # A session-file rename can fail after the native ownership journal
            # committed. Check this exact write before reporting a refusal.
            if (store.read_record(key) or {}).get("lead_change") != token:
                raise
            return Change(predecessor, str(exc))
    return Change(predecessor)
