"""Ownership projection; the parent registry remains the only assignment authority."""

from __future__ import annotations

import json
import subprocess
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lib.agy_session import AGY_LAUNCH_ENV, AgyTui, caller_tui
from lib.identity import session_identity
from parent import worker_notifications
from parent.session_records import (
    MISSING_LEGACY,
    active_assignments_for,
    display_summary_for_session,
)
from parent.state import RegistryStateError, Store
from runtime.context import RuntimeContextError

from .client import Herdr, HerdrError
from .coordination import Guard, owner_token, process_stamp, read_record, state_root

WORKER_RESULT_LABEL = "tl_worker_result_label"
TOKEN_KEYS = (
    "tl_name",
    "tl_parent",
    "tl_issue",
    "tl_topic",
    "tl_engine",
    "tl_owner",
    WORKER_RESULT_LABEL,
)
INBOX_KEYS = ("tl_inbox", "tl_inbox_label")


def assignment_labels(keys: Iterable[str]) -> tuple[str, str]:
    from board.membership import reference

    ordered = sorted(map(reference, keys))
    return (
        " ".join(f"{repo}#{parent}" for repo, parent in ordered),
        " ".join(f"#{parent}" for _, parent in ordered),
    )


class VerifiedSessionStartError(ValueError):
    """Claude display sync failed after native caller verification succeeded."""


def _board_display(
    env: Mapping[str, str],
    owners: Mapping[str, Any],
    identity: str,
    *,
    refresh_inbox: bool,
) -> tuple[str | None, int | None]:
    from board.activity import summary
    from board.membership import session_name
    from board.storage import Store as BoardStore
    from board.storage import directory

    store = BoardStore(directory(env))
    if not store.path.exists() and not store.path.is_symlink():
        return None, None
    with store.read() as connection:
        assignment = session_name(connection, owners, identity)
        if assignment is None:
            return None, None
        count = (
            summary(connection, assignment.id).unread_count if refresh_inbox else None
        )
        return assignment.name, count


def clear_inbox(
    client: Herdr, pane: dict[str, Any], validate: Callable[[], None]
) -> dict[str, Any]:
    """Lifecycle cleanup uses the board source while holding the pane guard."""
    if any(key in pane.get("tokens", {}) for key in INBOX_KEYS):
        client.publish(
            pane,
            agent=pane.get("agent"),
            display=pane.get("display_agent"),
            tokens={key: "" for key in INBOX_KEYS},
            validate=validate,
            source="tennis-board",
            tokens_only=True,
        )
        return client.pane(pane["pane_id"])
    return pane


SUMMARY_COLUMNS = 24


def display_columns(text: str) -> int:
    return sum(
        0
        if unicodedata.combining(char)
        else (2 if unicodedata.east_asian_width(char) in "WF" else 1)
        for char in text
    )


def validate_summary(text: str) -> str:
    """The parent writes the sidebar summary; never truncate or rewrite it."""
    if (
        not isinstance(text, str)
        or not text
        or text != text.strip()
        or any(unicodedata.category(c).startswith("C") for c in text)
    ):
        raise ValueError("summary must be nonempty text without control characters")
    columns = display_columns(text)
    if columns > SUMMARY_COLUMNS:
        raise ValueError(
            f"summary is {columns} display columns; shorten it to {SUMMARY_COLUMNS} "
            "or fewer (full-width characters count as 2)"
        )
    return text


@dataclass(frozen=True)
class DisplayState:
    assignments: dict[str, dict[str, Any]]
    summary: str | None = None
    name: str | None = None
    unread: int | None = None
    workers: tuple[dict[str, Any], ...] = ()


def assignment_summary(
    store: Store, identity: str, records: dict[str, dict[str, Any]]
) -> str | None:
    summary = display_summary_for_session(store, identity, records)
    if summary.reason == MISSING_LEGACY:
        return None
    if summary.reason is not None:
        raise ValueError(f"session display summary is unverified ({summary.reason})")
    if summary.text is None:
        raise ValueError(
            "session has no sidebar summary; save one with "
            "`tl parent summary --text <summary>`"
        )
    return validate_summary(summary.text)


def _display_state(
    env: Mapping[str, str], identity: str, *, clear: bool, refresh_inbox: bool
) -> DisplayState:
    from board.access import registry_store
    from board.safety import public

    store = registry_store(env)
    with store.snapshot():
        owners = store.ownership_index()
        active = active_assignments_for(owners, identity)
        if clear or not active:
            return DisplayState(active)
        records = {key: store.parents[key] for key in active}
        title = assignment_summary(store, identity, records)
        workers = worker_notifications.session_pending(records, identity)
        name, unread = _board_display(
            env, owners, identity, refresh_inbox=refresh_inbox or title is None
        )
        public([title, name, workers], owners, env)
    return DisplayState(active, title, name, unread, tuple(workers))


def binding_path(env: Mapping[str, str], identity: str) -> Path:
    return state_root(env) / "herdr-labels/bindings" / f"{owner_token(identity)}.json"


def bind(
    env: Mapping[str, str], session: str, pane_id: str, terminal_id: str
) -> dict[str, Any]:
    """Explicit setup for a tool runner that does not inherit Herdr pane variables."""
    identity = session_identity(dict(env))
    if identity.startswith("agy:"):
        raise ValueError("agy display requires its inherited Herdr TUI context")
    client = Herdr(env, session)
    pane = client.pane(pane_id)
    if (
        pane["terminal_id"] != terminal_id
        or pane.get("agent") != identity.split(":", 1)[0]
    ):
        raise ValueError("binding target identity does not match")
    path = binding_path(env, identity)
    previous = json.loads(path.read_text()) if path.exists() else None
    record = {
        "version": 1,
        "herdr_session": session,
        "pane_id": pane_id,
        "terminal_id": terminal_id,
        "processes": process_stamp(client, pane),
    }
    if previous and previous != record:
        raise ValueError(
            "a different binding already exists; inspect and explicitly remove it"
        )
    with Guard(env, identity, client, pane).hold(start=True, confirmed=True):
        Store.write_json(path, record)
    return {"status": "bound", "pane": pane_id}


def target(
    env: Mapping[str, str], identity: str
) -> tuple[Herdr, dict[str, Any]] | None:
    if env.get("HERDR_ENV") == "1":
        if not env.get("HERDR_PANE_ID"):
            raise HerdrError("HERDR_PANE_ID is missing in a Herdr environment")
        client = Herdr(env)
        # --current resolves the caller's pane even after it has moved workspaces.
        pane = client.pane()
    else:
        path = binding_path(env, identity)
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        if data.get("version") != 1:
            raise ValueError("invalid Herdr binding version")
        client = Herdr(env, data["herdr_session"])
        pane = client.pane(data["pane_id"])
        if (
            pane["terminal_id"] != data["terminal_id"]
            or process_stamp(client, pane) != data["processes"]
        ):
            raise ValueError(
                "bound Herdr agent has exited or been replaced; rebind explicitly"
            )
    if pane.get("agent") != identity.split(":", 1)[0]:
        raise ValueError("the target pane does not contain the caller's agent kind")
    return client, pane


def sync(
    env: Mapping[str, str],
    *,
    expected_parent: int | None = None,
    clear: bool = False,
    session_start: bool = False,
    session_end: bool = False,
    confirm_parent: bool = False,
    bind_native: bool = False,
    refresh_inbox: bool = False,
    previous_codex_thread: str | None = None,
) -> dict[str, Any]:
    if bind_native and (not session_start or session_end):
        raise ValueError("native binding requires a SessionStart event")
    identity = session_identity(dict(env))
    if identity.startswith("agy:") and env.get(AGY_LAUNCH_ENV) != "1":
        return {
            "status": "not_configured",
            "reason": "start agy with .agents/ops/herdr_labels/agy-parent.sh",
        }
    destination = target(env, identity)
    if destination is None:
        return {
            "status": "not_configured",
            "reason": "no Herdr caller context or explicit binding",
        }
    client, pane = destination
    if (session_start or session_end) and env.get("HERDR_ENV") != "1":
        raise ValueError("lifecycle events require the inherited Herdr caller context")
    guard = Guard(env, identity, client, pane)
    if identity.startswith("agy:"):
        guard.require_agy_tui(caller_tui())
    if session_start or session_end:
        guard.require_native_ancestor()
    before_switch: Callable[[str | None], None] | None = None
    receiver_hold: str | None = None
    if bind_native and identity.startswith("codex:"):
        from board.receivers import pause_codex

        def pause_previous_receiver(owner: str | None) -> None:
            nonlocal receiver_hold
            if previous_codex_thread is not None:
                owner = owner_token(f"codex:{previous_codex_thread}")
            if owner is not None:
                if pause_codex(env, owner):
                    receiver_hold = "receiver_paused"
            elif clear:
                # An older TUI supplies only the new ID. Fence routes whose
                # current pane cannot be proved until they are registered again.
                confirmed = guard.other_live_owners() | {guard.owner}
                if pause_codex(env, None, confirmed=confirmed):
                    receiver_hold = "previous_thread_unverified"

        before_switch = pause_previous_receiver
    try:
        with guard.hold(
            start=session_start, end=session_end, before_switch=before_switch
        ):
            result = _sync(
                env,
                identity,
                client,
                guard.pane,
                guard,
                expected_parent=expected_parent,
                clear=clear,
                session_start=session_start,
                confirm_parent=confirm_parent or bind_native,
                refresh_inbox=refresh_inbox or session_start,
            )
            if receiver_hold is not None:
                result["receiver"] = {"status": "held", "reason": receiver_hold}
            if bind_native:
                _bind_native(env, identity, client, guard, resume=not clear)
                if not clear and identity.startswith("codex:"):
                    from board.receivers import bind_receiver

                    result["receiver"] = bind_receiver(env, resume_codex=True)
            return result
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        if session_start and identity.startswith("claude:") and guard.native_verified:
            raise VerifiedSessionStartError(display_error(exc)) from exc
        raise


def display_error(exc: Exception) -> str:
    if isinstance(exc, RegistryStateError):
        return f"parent registry state unavailable ({exc.reason})"
    if isinstance(exc, RuntimeContextError):
        return f"parent runtime unavailable ({exc.code})"
    if isinstance(exc, (OSError, KeyError, TypeError, subprocess.SubprocessError)):
        return "local state or Herdr request failed"
    return str(exc)


def agy_session_changed(env: Mapping[str, str], tui: AgyTui, conversation: str) -> None:
    """Sync a status-line event backed by the pane's live conversation lock."""
    tui.require_conversation(conversation)
    identity = f"agy:{conversation}"
    destination = target(env, identity)
    if destination is None:
        return
    client, pane = destination
    guard = Guard(env, identity, client, pane)
    guard.require_agy_tui(tui)
    guard.require_native_ancestor()
    with guard.hold(start=True):
        _sync(
            env,
            identity,
            client,
            guard.pane,
            guard,
            expected_parent=None,
            clear=False,
            session_start=True,
            confirm_parent=False,
            refresh_inbox=True,
        )


def _bind_native(
    env: Mapping[str, str], identity: str, client: Herdr, guard: Guard, *, resume: bool
) -> None:
    """Let daemon-hosted tools reuse the destination verified by their own TUI."""
    socket = client.socket_path()
    matches = [row for row in client.running_sessions() if row["socket_path"] == socket]
    if len(matches) != 1:
        raise ValueError("cannot identify the inherited Herdr server for binding")
    record = {
        "version": 1,
        "herdr_session": matches[0]["name"],
        "pane_id": guard.pane["pane_id"],
        "terminal_id": guard.pane["terminal_id"],
        "processes": guard.stamp,
    }
    path = binding_path(env, identity)
    previous = json.loads(path.read_text()) if path.exists() else None
    if previous is not None and previous != record and not resume:
        raise ValueError("native session is already bound to another destination")
    guard.check()
    guard.claim(allow_create=True, allow_move=resume)
    Store.write_json(path, record)


def _sync(
    env: Mapping[str, str],
    identity: str,
    client: Herdr,
    pane: dict[str, Any],
    guard: Guard,
    *,
    expected_parent: int | None,
    clear: bool,
    session_start: bool,
    confirm_parent: bool,
    refresh_inbox: bool,
) -> dict[str, Any]:
    token = owner_token(identity)

    def capture() -> DisplayState:
        return _display_state(env, identity, clear=clear, refresh_inbox=refresh_inbox)

    snapshot = capture()
    active = snapshot.assignments

    def check() -> None:
        guard.check()
        if capture() != snapshot:
            raise ValueError(
                "parent registry or display state changed during label preparation; retry sync"
            )

    existing = pane.get("tokens", {})
    previous_owner = existing.get("tl_owner")
    # Only a runtime SessionStart event can discard the predecessor's label
    # in its own inherited pane. Ordinary sync/clear must fail closed.
    if (
        previous_owner
        and previous_owner != token
        and (not session_start or env.get("HERDR_ENV") != "1")
    ):
        raise ValueError("label belongs to another session; refusing to replace it")
    if clear or not active:
        if expected_parent is not None and not clear:
            raise ValueError("the caller does not own the requested active parent")
        # Initial related/unassigned labels have our tokens but no parent owner.
        # Clearing them must not claim the parent or remove unrelated metadata.
        has_label = any(existing.get(key) for key in TOKEN_KEYS)
        if not has_label and not any(key in existing for key in INBOX_KEYS):
            return {"status": "unassigned", "pane": pane["pane_id"]}
        pane = clear_inbox(client, pane, check)
        if not has_label:
            return {"status": "updated", "pane": pane["pane_id"]}
        return client.publish(
            pane,
            agent=identity.split(":", 1)[0],
            display=None,
            tokens={key: "" for key in TOKEN_KEYS},
            validate=check,
        )
    from board.membership import reference

    references = sorted(map(reference, active))
    if expected_parent is not None and not any(
        parent == expected_parent for _, parent in references
    ):
        raise ValueError("requested parent differs from the caller's registered parent")
    if any(
        p.get("terminal_id") != pane["terminal_id"]
        and p.get("agent") == identity.split(":", 1)[0]
        and p.get("tokens", {}).get("tl_owner") == token
        for p in client.agents()
    ):
        raise ValueError(
            "the same session already labels another live pane; "
            "inspect duplicated sessions before synchronizing"
        )
    guard.claim(
        allow_create=confirm_parent,
        allow_move=session_start,
    )
    summary, name = snapshot.summary, snapshot.name
    pending = list(snapshot.workers)
    parents, issues = assignment_labels(active)
    if session_start and previous_owner != token:
        pane = clear_inbox(client, pane, check)
    result = client.publish(
        pane,
        agent=identity.split(":", 1)[0],
        display=f"{name} · {summary}" if name and summary else name or summary,
        tokens={
            "tl_name": name or "",
            "tl_parent": parents,
            "tl_issue": issues,
            "tl_topic": summary or "",
            "tl_engine": identity.split(":", 1)[0],
            "tl_owner": token,
            WORKER_RESULT_LABEL: worker_notifications.label(pending),
        },
        validate=check,
    )
    if (refresh_inbox or summary is None) and (
        snapshot.unread is not None or "tl_inbox" in existing
    ):
        from board.display import publish_inbox

        unread = snapshot.unread
        if unread is None:
            clear_inbox(client, client.pane(pane["pane_id"]), check)
        else:
            publish_inbox(client, client.pane(pane["pane_id"]), unread, check)
    return {
        **result,
        **(
            {"parent": references[0][1]}
            if len(references) == 1
            else {
                "parents": [
                    {"repo": repo, "parent": parent} for repo, parent in references
                ]
            }
        ),
        "summary": summary,
        **({"summary_reason": MISSING_LEGACY} if summary is None else {}),
        "name": name,
        "name_status": "assigned" if name else "unassigned",
        **(
            {"worker_results": worker_notifications.summary(pending)} if pending else {}
        ),
    }


def sync_confirmed(env: Mapping[str, str], identity: str) -> dict[str, Any]:
    """Refresh a previous owner through its registered, still-live pane only."""
    from board.display import confirmed_target

    if not isinstance(identity, str) or not identity:
        raise ValueError("previous display owner is invalid")
    owner = read_record(
        state_root(env) / "herdr-labels/owners" / f"{owner_token(identity)}.json"
    )
    with confirmed_target(env, identity, owner, allow_vacated=True) as destination:
        if destination is None:
            return {"status": "not_configured"}
        client, guard = destination
        result = _sync(
            env,
            identity,
            client,
            guard.pane,
            guard,
            expected_parent=None,
            clear=False,
            session_start=False,
            confirm_parent=False,
            refresh_inbox=True,
        )
        result.pop("pane", None)
        return result
