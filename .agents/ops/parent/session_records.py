"""Private session role and display summary stored alongside the parent registry."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from lib.state_files import open_state_directory, prepare_state_write, read_state_text

from .policy import ACTIVE, digest, object_value
from .state import (
    OWNERSHIP_FIELDS,
    OwnerMode,
    Store,
    assignment_timestamp,
    confirmed_owner_mode,
    unique_object,
)

MISSING_LEGACY = "missing_legacy"


class LegacySessionError(ValueError):
    """A migration mismatch that contains no registry data."""


@dataclass(frozen=True)
class SessionRecord:
    mode: OwnerMode
    display_summary: str | None
    updated_at: str


@dataclass(frozen=True)
class Summary:
    text: str | None
    reason: str | None = None


def utc_timestamp(value: object) -> str | None:
    if not isinstance(value, str) or "T" not in value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return (
        value
        if parsed.tzinfo is not None and parsed.utcoffset() == UTC.utcoffset(None)
        else None
    )


def _path(store: Store, identity: str) -> Path:
    return store.directory / "sessions" / (digest(identity) + ".json")


def _require_public_summary(store: Store, text: str) -> None:
    from board.safety import public

    public(text, store.ownership_index(), os.environ)


def _public_summary(store: Store, summary: Summary) -> Summary:
    from board.errors import BoardError

    if summary.text is not None:
        try:
            _require_public_summary(store, summary.text)
        except BoardError:
            return Summary(None, "summary_contains_private_text")
    return summary


def read_session(store: Store, identity: str) -> SessionRecord | None:
    from herdr_labels.service import validate_summary

    path = _path(store, identity)
    try:
        with (
            store._files() as files,
            open_state_directory(
                path.parent, target=path, anchor=files.root
            ) as directory,
        ):
            row = object_value(
                json.loads(
                    read_state_text(path, directory=directory),
                    object_pairs_hook=unique_object,
                )
            )
        mode = row["mode"]
        updated_at = utc_timestamp(row["updated_at"])
        if (
            set(row) != {"version", "mode", "display_summary", "updated_at"}
            or type(row["version"]) is not int
            or row["version"] != 1
            or mode not in ("manual", "autonomous")
            or updated_at is None
        ):
            raise ValueError("invalid session record schema")
        summary = row["display_summary"]
        return SessionRecord(
            mode, None if summary is None else validate_summary(summary), updated_at
        )
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as exc:
        raise ValueError("invalid or unreadable session record") from exc


@contextmanager
def save_session(
    store: Store, identity: str, mode: OwnerMode, display_summary: str | None
) -> Iterator[SessionRecord]:
    """Prepare session state before publishing the compatible parent records."""
    from herdr_labels.service import validate_summary

    store.require_transaction()
    if display_summary is not None:
        display_summary = validate_summary(display_summary)
        _require_public_summary(store, display_summary)
    current = read_session(store, identity)
    if current is not None and current.mode != mode:
        raise ValueError("session role disagrees with the saved session record")
    if current is not None and current.display_summary == display_summary:
        yield current
        return
    path = _path(store, identity)
    record = SessionRecord(mode, display_summary, assignment_timestamp())

    def write(stream: TextIO) -> None:
        json.dump(
            {
                "version": 1,
                "mode": mode,
                "display_summary": display_summary,
                "updated_at": record.updated_at,
            },
            stream,
            ensure_ascii=False,
        )
        stream.write("\n")

    with ExitStack() as stack:
        try:
            files = stack.enter_context(store._files())
            directory = stack.enter_context(
                open_state_directory(
                    path.parent, target=path, anchor=files.root, create=True
                )
            )
            pending = stack.enter_context(
                prepare_state_write(path, write, directory=directory)
            )
        except OSError as exc:
            raise ValueError("session record could not be prepared") from exc
        yield record
        store.require_transaction()
        try:
            files.root.verify(store.path)
            directory.verify(path, anchor=files.root)
            pending.publish()
        except OSError as exc:
            raise ValueError(
                "session record could not be saved; retry the operation"
            ) from exc


def session_assignments(store: Store, identity: str) -> dict[str, dict[str, Any]]:
    return assignments_for(store.ownership_index(), identity)


def assignments_for(
    owners: Mapping[str, Any], identity: str
) -> dict[str, dict[str, Any]]:
    return {
        key: owner
        for key, owner in owners.items()
        if owner["session"] == identity and owner["status"] in ACTIVE
    }


def active_assignments_for(
    owners: Mapping[str, Any], identity: str
) -> dict[str, dict[str, Any]]:
    return {
        key: owner
        for key, owner in assignments_for(owners, identity).items()
        if owner["status"] == "active"
    }


def dispatcher_owned(row: Mapping[str, Any]) -> bool:
    if (
        confirmed_owner_mode(row) == "autonomous"
        or row.get("assignment_origin") == "dispatcher"
    ):
        return True
    dispatch = row.get("dispatch")
    return dispatch is not None and (
        not isinstance(dispatch, dict) or dispatch.get("controller_mode") != "handoff"
    )


def owner_mode(
    store: Store,
    identity: str,
    dispatcher_directory: Path | None,
    *,
    target: str | None = None,
    env: Mapping[str, str] | None = None,
) -> OwnerMode:
    env = os.environ if env is None else env
    saved = read_session(store, identity)
    mode: OwnerMode
    if "AGENT_RUNTIME_RUN_DIR" in env or "AGENT_RUNTIME_TASK_ID" in env:
        from dispatcher.supervisor import resolve_parent_runtime

        owner = resolve_parent_runtime(store, identity, env, dispatcher_directory)
        if target is not None and target != owner:
            raise ValueError(
                "autonomous parent runtime is reserved for a different parent"
            )
        mode = "autonomous"
    else:
        from dispatcher.supervisor import reject_dispatcher_root_without_environment

        if (saved and saved.mode == "autonomous") or any(
            dispatcher_owned(store.parents[key])
            for key, indexed in store.ownership_index().items()
            if indexed["session"] == identity
        ):
            raise ValueError(
                "dispatcher parent runtime is missing runner environment references"
            )
        reject_dispatcher_root_without_environment(store, identity)
        mode = "manual"
    if saved is not None and saved.mode != mode:
        raise ValueError("session role disagrees with the saved session record")
    return mode


def _resolve_summary(row: dict[str, Any], saved: SessionRecord | None) -> Summary:
    text = saved.display_summary if saved is not None else None
    parent_text = row.get("display_summary")
    if parent_text is None or parent_text == text:
        if saved is not None and text is None and row["status"] in ACTIVE:
            return Summary(None, MISSING_LEGACY)
        return Summary(text)

    projection = row.get("display_summary_projection")
    if projection is None and text is None:
        return Summary(parent_text)
    if not isinstance(projection, dict):
        return Summary(None, "summary_update_order_unknown")

    baseline = projection.get("display_summary")
    same_owner = (
        projection.get("session") == row["session"]
        and type(projection.get("generation")) is int
        and projection["generation"] == row["generation"]
    )
    if not same_owner:
        if parent_text == baseline and text is not None:
            return Summary(text)
        return Summary(None, "parent_summary_owner_unknown")
    if parent_text == baseline:
        return Summary(text if saved is not None else parent_text)
    if saved is None or (
        baseline == text and projection.get("session_updated_at") == saved.updated_at
    ):
        # A legacy writer changed only the bound parent value since the projection.
        return Summary(parent_text)
    return Summary(None, "summary_update_order_unknown")


def prepare_legacy_sessions(store: Store) -> tuple[dict[str, int], Callable[[], None]]:
    """Materialize each verified summary, retaining old parent projections."""
    from herdr_labels.service import validate_summary

    store.require_transaction()
    owners = store.ownership_index()
    rows = dict(store.parents)
    if {
        key: {field: row[field] for field in OWNERSHIP_FIELDS}
        for key, row in rows.items()
    } != owners:
        raise LegacySessionError("parent records disagree with the ownership index")
    saved = {
        identity: read_session(store, identity)
        for identity in {row["session"] for row in rows.values()}
        if not identity.startswith("dispatcher-reservation:")
    }
    assigned = {
        key: row
        for key, row in rows.items()
        if row["status"] in ACTIVE and row["session"] in saved
    }
    if len({row["session"] for row in assigned.values()}) != len(assigned):
        raise LegacySessionError(
            "legacy state contains multiple assignments for a session"
        )

    plans: dict[str, tuple[str, OwnerMode, Summary]] = {}
    writes: dict[str, str | None] = {}
    missing = 0
    for key, row in assigned.items():
        identity = row["session"]
        mode: OwnerMode = confirmed_owner_mode(row) or (
            "autonomous" if dispatcher_owned(row) else "manual"
        )
        current = saved[identity]
        if current is not None and current.mode != mode:
            raise LegacySessionError(
                "legacy assignment and saved session role disagree"
            )
        summary = _public_summary(store, _resolve_summary(row, current))
        if summary.reason not in (
            None,
            MISSING_LEGACY,
            "summary_contains_private_text",
        ):
            raise LegacySessionError(
                "legacy summary ownership or update order is unverified"
            )
        if current is None or (
            summary.text is not None and current.display_summary != summary.text
        ):
            try:
                writes[identity] = (
                    None if summary.text is None else validate_summary(summary.text)
                )
            except ValueError:
                raise LegacySessionError(
                    "legacy summary does not meet the display contract"
                ) from None
        missing += summary.text is None and summary.reason in (None, MISSING_LEGACY)
        plans[identity] = key, mode, summary

    def finalize() -> None:
        if store.read_data()["parents"] != rows:
            raise LegacySessionError("parent registry changed during session migration")
        if any(
            read_session(store, identity) != record
            for identity, record in saved.items()
        ):
            raise LegacySessionError("saved session records changed during migration")
        expected = saved.copy()
        for identity, text in writes.items():
            _, mode, _ = plans[identity]
            with save_session(store, identity, mode, text) as record:
                expected[identity] = record
        for identity, persisted in expected.items():
            observed = read_session(store, identity)
            if observed != persisted:
                raise LegacySessionError(
                    "saved session records disagree after migration"
                )
            if identity in plans:
                key, _, before = plans[identity]
                after = _public_summary(store, _resolve_summary(rows[key], observed))
                reason = before.reason
                if before.text is None and reason is None:
                    reason = MISSING_LEGACY
                if after != Summary(before.text, reason):
                    raise LegacySessionError(
                        "legacy and migrated session summaries disagree"
                    )
        # Persist the replayable files before the corresponding SQLite commit.
        if plans:
            with store._files() as files:
                with open_state_directory(
                    store.directory / "sessions", target=store.path, anchor=files.root
                ) as directory:
                    os.fsync(directory.fd)
                os.fsync(files.root.fd)
        if store.read_data()["parents"] != rows:
            raise LegacySessionError(
                "parent registry changed before committing session migration"
            )

    sessions_created = sum(saved[identity] is None for identity in writes)
    return {
        "parents": len(rows),
        "assigned_sessions": len(assigned),
        "pending_acceptance": sum(row["status"] in ACTIVE for row in rows.values())
        - len(assigned),
        "saved_session_records": sum(record is not None for record in saved.values()),
        "session_records_created": sessions_created,
        "session_records_updated": len(writes) - sessions_created,
        "missing_legacy": missing,
        "summaries": sum(summary.text is not None for _, _, summary in plans.values()),
        "private_summaries": sum(
            summary.reason == "summary_contains_private_text"
            for _, _, summary in plans.values()
        ),
    }, finalize


def summary_for(store: Store, row: dict[str, Any]) -> Summary:
    return (
        _public_summary(
            store, _resolve_summary(row, read_session(store, row["session"]))
        )
        if row
        else Summary(None)
    )


def display_summary_for_session(
    store: Store, identity: str, records: Mapping[str, dict[str, Any]]
) -> Summary:
    saved = read_session(store, identity)
    if len(records) > 1 and (saved is None or saved.display_summary is None):
        return Summary(None, "session_summary_missing")
    summaries = [_resolve_summary(row, saved) for row in records.values()]
    for summary in summaries:
        if summary.reason is not None:
            return summary
    texts = {summary.text for summary in summaries}
    if len(texts) != 1 or (
        len(records) > 1 and saved is not None and texts != {saved.display_summary}
    ):
        return Summary(None, "session_summaries_disagree")
    return Summary(texts.pop())


def summary_fields(store: Store, row: dict[str, Any]) -> dict[str, str | None]:
    result = summary_for(store, row)
    fields = {"display_summary": result.text}
    if result.reason is not None:
        fields["display_summary_reason"] = result.reason
    return fields


def project_summary(row: dict[str, Any], record: SessionRecord) -> bool:
    """Keep the old display field and the value that this session last published."""
    projection = {
        "session": row["session"],
        "generation": row["generation"],
        "display_summary": record.display_summary,
        "session_updated_at": record.updated_at,
    }
    if (
        row.get("display_summary") == record.display_summary
        and row.get("display_summary_projection") == projection
    ):
        return False
    row.update(
        display_summary=record.display_summary, display_summary_projection=projection
    )
    return True


def assignment_summary(
    store: Store, identity: str, row: dict[str, Any], provided: str | None
) -> str:
    from herdr_labels.service import validate_summary

    requested = validate_summary(provided) if provided is not None else None
    if requested is not None:
        _require_public_summary(store, requested)
    saved = read_session(store, identity)
    if row.get("session") == identity:
        current = _resolve_summary(row, saved)
    else:
        current = Summary(saved.display_summary if saved is not None else None)
    current = _public_summary(store, current)
    if requested is not None and (
        saved is None or saved.display_summary is None or current.reason is not None
    ):
        return requested
    summary = current.text or requested
    if summary is None:
        reason = f" ({current.reason})" if current.reason is not None else ""
        raise ValueError(
            f"no sidebar summary{reason}; specify --summary when registering or accepting a handoff"
        )
    return validate_summary(summary)


def update_summary(
    store: Store, identity: str, text: str, dispatcher_directory: Path | None
) -> str:
    from herdr_labels.service import validate_summary

    text = validate_summary(text)
    assignments = session_assignments(store, identity)
    if not assignments:
        raise ValueError("session has no active or pending parent assignment")
    mode = owner_mode(store, identity, dispatcher_directory)
    with save_session(store, identity, mode, text) as record:
        # Older Herdr readers still read the parent field during this rollout.
        changed = False
        for key in assignments:
            row = store.parents[key]
            changed |= project_summary(row, record)
        if changed:
            store.save()
    return text
