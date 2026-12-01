"""Private session role and display summary stored alongside the parent registry."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from lib.state_files import open_state_directory, prepare_state_write, read_state_text

from .policy import ACTIVE, digest, object_value
from .state import OwnerMode, Store, assignment_timestamp, unique_object


@dataclass(frozen=True)
class SessionRecord:
    mode: OwnerMode
    display_summary: str | None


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
        if (
            set(row) != {"version", "mode", "display_summary", "updated_at"}
            or type(row["version"]) is not int
            or row["version"] != 1
            or mode not in ("manual", "autonomous")
            or utc_timestamp(row["updated_at"]) is None
        ):
            raise ValueError("invalid session record schema")
        summary = row["display_summary"]
        return SessionRecord(
            mode, None if summary is None else validate_summary(summary)
        )
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as exc:
        raise ValueError("invalid or unreadable session record") from exc


@contextmanager
def save_session(
    store: Store, identity: str, mode: OwnerMode, display_summary: str | None
) -> Iterator[None]:
    """Prepare session state before publishing the compatible parent records."""
    from herdr_labels.service import validate_summary

    store.require_transaction()
    if display_summary is not None:
        display_summary = validate_summary(display_summary)
    current = read_session(store, identity)
    if current is not None and current.mode != mode:
        raise ValueError("session role disagrees with the saved session record")
    if current == SessionRecord(mode, display_summary):
        yield
        return
    path = _path(store, identity)

    def write(stream: TextIO) -> None:
        json.dump(
            {
                "version": 1,
                "mode": mode,
                "display_summary": display_summary,
                "updated_at": assignment_timestamp(),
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
        yield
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
    return {
        key: owner
        for key, owner in store.ownership_index().items()
        if owner["session"] == identity and owner["status"] in ACTIVE
    }


def dispatcher_owned(row: dict[str, Any]) -> bool:
    if (
        row.get("owner_mode") == "autonomous"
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
        if (saved and saved.mode == "autonomous") or any(
            dispatcher_owned(store.parents[key])
            for key, indexed in store.ownership_index().items()
            if indexed["session"] == identity
        ):
            raise ValueError(
                "dispatcher parent runtime is missing runner environment references"
            )
        mode = "manual"
    if saved is not None and saved.mode != mode:
        raise ValueError("session role disagrees with the saved session record")
    return mode


def summary_for(store: Store, row: dict[str, Any]) -> str | None:
    if not row:
        return None
    saved = read_session(store, row["session"])
    return saved.display_summary if saved is not None else row.get("display_summary")


def assignment_summary(
    store: Store, identity: str, row: dict[str, Any], provided: str | None
) -> str:
    from herdr_labels.service import validate_summary

    requested = validate_summary(provided) if provided is not None else None
    saved = read_session(store, identity)
    if saved is not None and saved.display_summary is not None:
        return saved.display_summary
    summary = requested or row.get("display_summary")
    if summary is None:
        raise ValueError(
            "no sidebar summary; specify --summary when registering or accepting a handoff"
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
    with save_session(store, identity, mode, text):
        # Older Herdr readers still read the parent field during this rollout.
        changed = False
        for key in assignments:
            row = store.parents[key]
            if row.get("display_summary") != text:
                row["display_summary"] = text
                changed = True
        if changed:
            store.save()
    return text
