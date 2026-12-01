"""Parent lifecycle integration and read-only public identity/roster views."""

from __future__ import annotations

import sqlite3
import subprocess
import unicodedata
from collections.abc import Mapping
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from herdr_labels.client import Herdr
from herdr_labels.coordination import (
    ForegroundAgentUnavailable,
    owner_token,
    pane_record,
    process_stamp,
    read_record,
    state_root,
)
from issues import CHILD_LABEL, PARENT_LABEL, parse_title
from lib.agy_session import AgyTui
from lib.identity import PARENT_ENGINES, session_identity
from parent.github import GitHub
from parent.policy import ACTIVE
from parent.session_records import assignments_for

from . import activity
from .access import as_parent, parent_state, registry
from .errors import BoardError
from .membership import (
    check_legacy_capacity,
    identifier_for,
    reference,
    session_name,
)
from .names import ensure_name, for_parent, for_session, retire_name, timestamp
from .safety import public
from .session_key import session_key
from .storage import Store, directory, session_schema

STATES = {"idle", "working", "blocked", "done"}


def _retire_departed(
    connection: sqlite3.Connection, owners: Mapping[str, Any], clock: datetime
) -> set[str]:
    live_keys = {
        session_key(row["session"])
        for row in owners.values()
        if row["status"] in ACTIVE
    }
    departed = {
        key
        for (key,) in connection.execute(
            "SELECT session_key FROM name_assignments WHERE retired_at IS NULL"
        )
        if key not in live_keys
    }
    stamp = timestamp(clock)
    connection.executemany(
        "UPDATE name_assignments SET retired_at=max(assigned_at, ?) "
        "WHERE session_key=? AND retired_at IS NULL",
        ((stamp, key) for key in departed),
    )
    return departed


def _identifier(value: str, parents: Mapping[str, Any], env: Mapping[str, str]) -> str:
    if not value or any(unicodedata.category(c).startswith("C") for c in value):
        raise BoardError(
            "parent identifier must be nonempty text without control characters"
        )
    public(value, parents, env)
    return value


def _sync_assignment(
    env: Mapping[str, str],
    repo: str,
    parent: int,
    parents: Mapping[str, Any],
    *,
    now: datetime | None,
) -> dict[str, Any]:
    key = f"{repo.casefold()}#{parent}"
    expected = parents[key]
    store = Store(directory(env))
    fetch_metadata = expected["status"] == "active"
    if expected["status"] == "handoff_pending" and store.path.exists():
        with store.read() as connection:
            fetch_metadata = session_schema(connection)
    identifier = None
    if fetch_metadata:
        try:
            issue = GitHub(repo).issue(parent)
            labels = {label["name"] for label in issue["labels"]}
        except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError):
            raise BoardError(
                f"parent {key}: GitHub title/label lookup failed"
            ) from None
        if labels & {PARENT_LABEL, CHILD_LABEL}:
            try:
                parsed = parse_title(issue["title"])
            except (ValueError, KeyError, TypeError):
                raise BoardError(
                    f"parent {key}: invalid parent/child issue title"
                ) from None
            identifier = _identifier(parsed.identifier or "", parents, env)
        # Standalone issues have no own identifier, even if their arbitrary
        # title happens to look like the parent/child naming convention.
    with parent_state(env) as parents, store.transaction() as connection:
        row = parents.get(key)
        if row is None or row != expected:
            raise BoardError(
                f"parent {key}: assignment changed before board synchronization"
            )
        clock = now if now is not None else datetime.now(UTC)
        identity = row["session"]
        if identifier is not None:
            _identifier(identifier, parents, env)
        if session_schema(connection):
            previous = for_session(connection, identity)
            departed = _retire_departed(connection, parents, clock)
            assignment = previous
            if row["status"] in ACTIVE:
                if fetch_metadata:
                    connection.execute(
                        """INSERT INTO parent_identifiers VALUES(?,?,?)
                           ON CONFLICT(repo,parent) DO UPDATE SET identifier=excluded.identifier""",
                        (repo.casefold(), parent, identifier),
                    )
                else:
                    identifier = identifier_for(
                        connection, repo.casefold(), parent, previous
                    )
                assignment = ensure_name(
                    connection, repo, parent, identifier, now=clock, identity=identity
                )
                status = "retained" if previous else "assigned"
            elif session_key(identity) in departed:
                status = "retired"
            else:
                status = "retained" if assignment else "unassigned"
        else:
            check_legacy_capacity(parents, identity)
            previous = for_parent(connection, repo, parent)
            assignment = previous
            if row["status"] == "active":
                assignment = ensure_name(
                    connection, repo, parent, identifier, now=clock
                )
                status = (
                    "retained"
                    if previous and previous.id == assignment.id
                    else "assigned"
                )
            elif row["status"] == "ended":
                assignment = retire_name(connection, repo, parent, now=clock)
                status = "retired" if assignment else "unassigned"
            else:
                status = "retained" if assignment else "unassigned"
        result = {
            "status": status,
            "name": assignment.name if assignment else None,
            "repo": repo.casefold(),
            "parent": parent,
        }
        public(result, parents, env)
        return result


def sync_parent(
    env: Mapping[str, str], repo: str, parent: int, *, now: datetime | None = None
) -> dict[str, Any]:
    """Sync the caller's lifecycle and every unnamed active parent, without ownership writes.

    Each assignment fetches GitHub metadata before its board write transaction
    and rechecks owner, status and generation inside it. Peer failures are
    explicit partial failures; they do not undo the caller's lifecycle or stop
    synchronization of the remaining peers.
    """
    identity = session_identity(env)
    key = f"{repo.casefold()}#{parent}"
    parents = registry(env)
    expected = parents.get(key)
    if expected is None or expected["session"] != identity:
        raise BoardError("parent assignment changed before board synchronization")
    result = _sync_assignment(env, repo, parent, parents, now=now)
    targets = []
    additional = []
    # The caller's synchronization has initialized/migrated the store. Reading
    # peers here avoids fetching metadata for parents that already have names.
    with Store(directory(env)).read() as connection:
        sessions = session_schema(connection)
        for other_key, row in sorted(parents.items()):
            if other_key == key or row["status"] not in (
                ACTIVE if sessions else {"active"}
            ):
                continue
            other_repo, other_parent = reference(other_key)
            try:
                assignment = session_name(connection, parents, row["session"])
                if assignment is not None and (
                    not sessions
                    or connection.execute(
                        "SELECT 1 FROM parent_identifiers WHERE repo=? AND parent=?",
                        (other_repo, other_parent),
                    ).fetchone()
                    is not None
                ):
                    continue
            except BoardError as exc:
                additional.append(
                    {
                        "status": "error",
                        "repo": other_repo,
                        "parent": other_parent,
                        "error": str(exc),
                    }
                )
                continue
            targets.append((other_repo, other_parent))
    for other_repo, other_parent in targets:
        try:
            additional.append(
                _sync_assignment(env, other_repo, other_parent, parents, now=now)
            )
        except BoardError as exc:
            additional.append(
                {
                    "status": "error",
                    "repo": other_repo,
                    "parent": other_parent,
                    "error": str(exc),
                }
            )
    if additional:
        result["additional_parents"] = sorted(
            additional, key=lambda entry: (entry["repo"], entry["parent"])
        )
        if any(entry["status"] == "error" for entry in additional):
            result.update(
                status="error",
                error="active parent name synchronization failed; inspect additional_parents and retry the parent action",
            )
    public(result, registry(env), env)
    return result


def whoami(env: Mapping[str, str]) -> dict[str, Any]:
    identity = session_identity(env)
    with as_parent(env) as (connection, _, parents):
        entry = roster_entry(connection, parents, identity, env)
        return {
            key: entry[key]
            for key in ("name", "parents", "repo", "parent")
            if key in entry
        }


def _runtime_state(
    root: Path,
    scope: str,
    identity: str,
    owner: dict[str, Any],
    agents: list[Any],
    client: Herdr,
) -> str:
    candidates = [
        agent
        for agent in agents
        if isinstance(agent, dict)
        and agent.get("terminal_id") == owner["terminal_id"]
        and agent.get("agent") == identity.partition(":")[0]
    ]
    if len(candidates) != 1:
        return "unknown"
    agent = candidates[0]
    token = agent.get("tokens", {}).get("tl_owner")
    expected = owner_token(identity)
    runtime = read_record(pane_record(root, scope, owner["terminal_id"]))
    if runtime is not None and (
        runtime.get("owner") != expected or runtime.get("state") != "active"
    ):
        return "unknown"
    if token != expected and (token or runtime is None):
        return "unknown"

    engine, _, conversation = identity.partition(":")
    if runtime is not None and "processes" in runtime:
        try:
            stamps = process_stamp(client, agent)
        except (ForegroundAgentUnavailable, FileNotFoundError, ProcessLookupError):
            return "unknown"
        if stamps != runtime["processes"]:
            return "unknown"
        if engine == "agy":
            try:
                if (
                    AgyTui(stamps[0]["pid"], stamps[0]["start"]).conversation()
                    != conversation
                ):
                    return "unknown"
            except (ValueError, FileNotFoundError, ProcessLookupError):
                return "unknown"
    elif engine == "agy" or token != expected:
        return "unknown"
    # Native references, when available, fence a replaced conversation even if
    # its terminal still has old display metadata. Never expose the reference.
    native = agent.get("agent_session")
    if (
        engine != "agy"
        and native is not None
        and (
            not isinstance(native, dict)
            or native.get("kind") != "id"
            or native.get("agent") != engine
            or native.get("value") != conversation
        )
    ):
        return "unknown"
    # Current Herdr emits agent_status; older installations emitted state.
    state = agent.get("agent_status", agent.get("state"))
    return state if isinstance(state, str) and state in STATES else "unknown"


def _runtime_states(env: Mapping[str, str], identities: list[str]) -> dict[str, str]:
    """Join confirmed owners to server scope and terminal, never pane focus/title.

    Unknown ownership excludes a session. Source failures are explicit: they
    must not look like an empty live roster or a successfully resolved @all.
    """
    result = dict.fromkeys(identities, "unknown")
    records: dict[str, dict[str, Any]] = {}
    root = state_root(env) / "herdr-labels"
    for identity in identities:
        try:
            record = read_record(root / "owners" / f"{owner_token(identity)}.json")
            if (
                record
                and isinstance(record.get("scope"), str)
                and isinstance(record.get("terminal_id"), str)
            ):
                records[identity] = record
        except (OSError, ValueError, TypeError):
            raise BoardError("Herdr owner records are unavailable or invalid") from None
    if not records:
        return result
    try:
        sessions = Herdr(env).call("session", "list", "--json").get("sessions")
        if not isinstance(sessions, list):
            raise BoardError("Herdr server list is invalid")
        for server in sessions:
            if not isinstance(server, dict) or not isinstance(
                server.get("running"), bool
            ):
                raise BoardError("Herdr server entry is invalid")
            if not server["running"]:
                continue
            if not isinstance(server.get("socket_path"), str) or not isinstance(
                server.get("name"), str
            ):
                raise BoardError("Herdr server identity is invalid")
            scope = owner_token(str(Path(server["socket_path"]).resolve()))
            matching = {
                identity: row
                for identity, row in records.items()
                if row["scope"] == scope
            }
            if not matching:
                continue
            try:
                client = Herdr(env, server["name"])
                agents = client.call("agent", "list").get("agents")
                if not isinstance(agents, list):
                    raise BoardError("Herdr agent list is invalid")
                for identity, owner in matching.items():
                    try:
                        result[identity] = _runtime_state(
                            root, scope, identity, owner, agents, client
                        )
                    except (OSError, ValueError, KeyError, TypeError, AttributeError):
                        raise BoardError("Herdr session verification failed") from None
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                subprocess.SubprocessError,
            ):
                raise BoardError("Herdr runtime is unavailable") from None
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        raise BoardError("Herdr runtime is unavailable") from None
    return result


def roster_entry(
    connection: sqlite3.Connection | None,
    owners: Mapping[str, Any],
    identity: str,
    env: Mapping[str, str],
    runtime_state: str | None = None,
) -> dict[str, Any]:
    engine, separator, session = identity.partition(":")
    if engine not in PARENT_ENGINES or not separator or not session:
        raise BoardError("invalid parent engine identity")
    sessions = connection is not None and session_schema(connection)
    if not sessions:
        check_legacy_capacity(owners, identity)
    assignment = (
        session_name(connection, owners, identity) if connection is not None else None
    )
    parents = []
    for key, row in sorted(assignments_for(owners, identity).items()):
        repo, parent = reference(key)
        identifier = (
            identifier_for(connection, repo, parent, assignment)
            if connection is not None
            else None
        )
        parents.append(
            {
                "repo": repo,
                "parent": parent,
                "identifier": _identifier(identifier, owners, env)
                if identifier is not None
                else None,
                "status": row["status"],
            }
        )
    state = (
        activity.summary(connection, assignment.id)
        if connection is not None and assignment is not None
        else activity.Activity()
    )
    result = {
        "name": assignment.name if assignment else None,
        "parents": parents,
        "name_status": "assigned" if assignment else "unassigned",
        "engine": engine,
        "state": runtime_state,
        "unread_count": state.unread_count,
        "last_activity": state.last_post_at,
    }
    if not sessions and parents:
        result.update(
            {key: parents[0][key] for key in ("repo", "parent", "identifier")}
        )
    public(result, owners, env)
    return result


def agents(env: Mapping[str, str]) -> dict[str, list[dict[str, Any]]]:
    parents = registry(env)
    active = list(
        dict.fromkeys(
            row["session"]
            for _, row in sorted(parents.items())
            if row["status"] == "active"
        )
    )
    states = _runtime_states(env, active)
    store = Store(directory(env))
    snapshot = (
        store.read()
        if store.path.exists() or store.path.is_symlink()
        else nullcontext(None)
    )
    with snapshot as connection:
        if connection is None or not session_schema(connection):
            for identity in active:
                check_legacy_capacity(parents, identity)
        entries = [
            roster_entry(connection, parents, identity, env, states[identity])
            for identity in active
            if states[identity] != "unknown"
        ]
    if registry(env) != parents:
        raise BoardError("parent registry changed during roster lookup; retry")
    result = {"agents": entries}
    public(result, parents, env)
    return result
