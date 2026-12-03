"""Private receiver discovery, conversation fencing and assignment binding."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import uuid
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from herdr_labels.coordination import Guard, locked, owner_token
from herdr_labels.service import target
from lib import codex_queue
from lib.identity import session_identity
from parent.session_records import active_assignments_for
from parent.state import Store as ParentStore

from .access import ownership_fence, parent_registry, registry
from .errors import BoardError, ReceiverPaused
from .membership import reference, session_name
from .names import Assignment
from .storage import Store, directory, session_schema

if TYPE_CHECKING:
    from .delivery import Notification

LEGACY_BINDING_FIELDS = {"repo", "parent", "assignment_id", "generation"}


@dataclass(frozen=True)
class ReceiverBell:
    """A bell for a bound receiver without a board post."""

    repo: str
    parent: int
    assignment_id: int
    engine: str
    owner_session: str
    owner_generation: int
    idempotency_key: str
    bell: str
    source: str = "tennis-merge-progression"


def root(env: Mapping[str, str]) -> Path:
    path: Path = directory(env) / "receivers"
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    directory(env).chmod(0o700)
    path.chmod(0o700)
    return path


def write(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.parent.chmod(0o700)
    ParentStore.write_json(path, record)


def read(path: Path) -> dict[str, Any] | None:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return None
    with os.fdopen(fd) as stream:
        info = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or stat.S_IMODE(info.st_mode) != 0o600
            or info.st_uid != os.getuid()
        ):
            raise BoardError("invalid private receiver state permissions")
        record = json.load(stream)
    if not isinstance(record, dict) or record.get("version") != 1:
        raise BoardError("invalid private receiver state")
    return record


def has_bound_route(env: Mapping[str, str], identity: str) -> bool:
    """Check for retry opportunities. The send adapter still validates the route."""
    record = read(directory(env) / "receivers" / f"{owner_token(identity)}.json")
    return bool(
        record
        and record.get("identity") == identity
        and record.get("binding")
        and not record.get("paused")
    )


def process(pid: int) -> dict[str, Any]:
    fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    return {
        "pid": pid,
        "start": fields[19],
        "boot": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
    }


def hook_process(env: Mapping[str, str]) -> dict[str, Any]:
    """Use the foreground ancestor guard shared with herdr_labels.

    Outside Herdr, exactly one native Claude ancestor is required. Environment
    markers alone cannot distinguish an unmarked headless nested Claude.
    """
    identity = session_identity(env)
    if not identity.startswith("claude:"):
        raise BoardError("only a root Claude process may run this hook")
    if env.get("HERDR_ENV") == "1":
        destination = target(env, identity)
        if destination is None:
            raise BoardError("Claude hook has no confirmed foreground agent")
        client, pane = destination
        guard = Guard(env, identity, client, pane)
        guard.require_native_ancestor()
        return process(guard.stamp[0]["pid"])
    ancestors = []
    pid = os.getppid()
    while pid > 1:
        record = (Path("/proc") / str(pid) / "stat").read_text()
        if record.split("(", 1)[1].rsplit(")", 1)[0] == "claude":
            ancestors.append(pid)
        pid = int(record.rsplit(")", 1)[1].split()[1])
    if len(ancestors) != 1:
        raise BoardError("Claude hook requires one root native agent ancestor")
    return process(ancestors[0])


def active_assignment(
    env: Mapping[str, str], repo: str, parent: int
) -> Assignment | None:
    owners = registry(env)
    owner = owners.get(f"{repo.casefold()}#{parent}")
    if owner is None or owner["status"] != "active":
        return None
    store = Store(directory(env))
    if not store.path.exists() and not store.path.is_symlink():
        return None
    with store.read() as connection:
        return session_name(connection, owners, owner["session"])


def _legacy_binding(
    key: str, row: Mapping[str, Any], assignment_id: int
) -> dict[str, Any]:
    repo, parent = reference(key)
    return {
        "repo": repo,
        "parent": parent,
        "assignment_id": assignment_id,
        "generation": row["generation"],
    }


def _session_binding(assignment: Assignment, epoch: str) -> dict[str, Any]:
    return {
        "session_key": assignment.session_key,
        "assignment_id": assignment.id,
        "epoch": epoch,
    }


def _matches_legacy_binding(
    binding: Mapping[str, Any], active: Mapping[str, Any], assignment_id: int
) -> bool:
    if (
        type(binding.get("parent")) is not int
        or type(binding.get("generation")) is not int
        or type(binding.get("assignment_id")) is not int
    ):
        return False
    key = f"{binding.get('repo')}#{binding['parent']}"
    row = active.get(key)
    return row is not None and binding == _legacy_binding(key, row, assignment_id)


def _binding(
    env: Mapping[str, str], identity: str, registry: ParentStore, epoch: str
) -> dict[str, Any] | None:
    owners = registry.ownership_index()
    owned = active_assignments_for(owners, identity)
    if not owned:
        return None
    for key in owned:
        registry.parents[key]  # Verify the split record against the index.
    store = Store(directory(env))
    if not store.path.exists() and not store.path.is_symlink():
        return None
    with store.read() as connection:
        assignment = session_name(connection, owners, identity)
        if assignment is None:
            return None
        if session_schema(connection):
            return _session_binding(assignment, epoch)
    (key,) = owned  # session_name checked the v7 limit.
    return _legacy_binding(key, owners[key], assignment.id)


def _claude_accepting(env: Mapping[str, str]) -> bool:
    # Only the user's settings are evidence of the agreed prerequisite. Project
    # accept does not enable this route; never modify settings from this code.
    config_dir = (
        Path(env["CLAUDE_CONFIG_DIR"])
        if env.get("CLAUDE_CONFIG_DIR")
        else Path(env.get("HOME", str(Path.home()))) / ".claude"
    )
    settings = config_dir / "settings.json"
    try:
        config = json.loads(settings.read_text())
        return (
            isinstance(config, dict) and config.get("crossSessionInbound") == "accept"
        )
    except (OSError, ValueError):
        return False


def _publish_claude(env: Mapping[str, str], record: dict[str, Any]) -> None:
    receiver_root = root(env)
    slot = owner_token(json.dumps(record["process"], sort_keys=True))
    record["slot"] = slot
    current = {key: record[key] for key in ("version", "identity", "epoch")}
    write(receiver_root / "processes" / f"{slot}.json", current)
    if socket_path := record["socket"]:
        write(receiver_root / "sockets" / f"{owner_token(socket_path)}.json", current)
    write(receiver_root / f"{owner_token(record['identity'])}.json", record)


def claude_contact(record: dict[str, Any]) -> tuple[Path, str, tuple[int, int]]:
    path = Path(record["socket"])
    if not path.is_absolute():
        raise BoardError("Claude socket unavailable")
    info = path.stat()
    if not stat.S_ISSOCK(info.st_mode):
        raise BoardError("Claude socket unavailable")
    token = record["token"]
    if not isinstance(token, str) or not token:
        raise BoardError("Claude credential unavailable")
    return path, token, (info.st_dev, info.st_ino)


def capture_claude(env: Mapping[str, str], source: str, native: dict[str, Any]) -> bool:
    identity = session_identity(env)
    epoch = uuid.uuid4().hex
    record = {
        "version": 1,
        "identity": identity,
        "epoch": epoch,
        "process": native,
        "socket": env.get("CLAUDE_CODE_MESSAGING_SOCKET", ""),
        "token": env.get("CLAUDE_CODE_MESSAGING_TOKEN", ""),
        "accepting": _claude_accepting(env),
        "source": source,
    }
    with (
        ownership_fence(env),
        parent_registry(env) as registry,
        locked(root(env) / "routes.lock"),
    ):
        if process(native["pid"]) != native:
            raise BoardError("Claude receiver process changed")
        # Even /clear with an unchanged session ID/socket must require a fresh
        # explicit parent registration, like the display lifecycle contract.
        record["binding"] = (
            None if source == "clear" else _binding(env, identity, registry, epoch)
        )
        _publish_claude(env, record)
        return record["binding"] is not None


def end_claude(env: Mapping[str, str]) -> None:
    identity = session_identity(env)
    path = root(env) / f"{owner_token(identity)}.json"
    previous = read(path)
    if previous is None or previous.get("ended") is True:
        return
    native = hook_process(env)
    with ownership_fence(env), locked(root(env) / "routes.lock"):
        record = read(path)
        if (
            record is not None
            and record.get("identity") == identity
            and record.get("process") == native
            and record["epoch"] == previous["epoch"]
        ):
            # A new SessionStart can replace the route while ancestry is checked.
            write(path, {**record, "binding": None, "ended": True})


def pause_codex(
    env: Mapping[str, str],
    owner: str | None,
    *,
    confirmed: Collection[str] = (),
) -> int:
    """Fence the prior thread, or the unverified routes after a legacy clear."""
    if owner is not None and re.fullmatch(r"[0-9a-f]{64}", owner) is None:
        raise BoardError("invalid previous terminal owner")
    receiver_root = root(env)
    changed = 0
    with ownership_fence(env), locked(receiver_root / "routes.lock"):
        candidates = (
            {owner}
            if owner is not None
            else {
                owner_token(row["session"])
                for row in registry(env).values()
                if row["status"] == "active" and row["session"].startswith("codex:")
            }
        )
        for token in sorted(candidates.difference(confirmed)):
            path = receiver_root / f"{token}.json"
            record = read(path)
            if record is None:
                continue
            identity = record.get("identity")
            if not isinstance(identity, str) or not identity.startswith("codex:"):
                if owner is not None:
                    raise BoardError("previous terminal receiver cannot be verified")
                continue
            if owner_token(identity) != token:
                raise BoardError("previous terminal receiver cannot be verified")
            if owner is None and record.get("paused") is True:
                continue
            write(
                path,
                {
                    **record,
                    "binding": None,
                    "paused": True,
                    "rebind_required": owner is None,
                },
            )
            changed += 1
    return changed


def _rebind_claude(
    env: Mapping[str, str],
    path: Path,
    previous: dict[str, Any],
    binding: dict[str, Any],
) -> dict[str, str]:
    # Verify the caller independently of the old ownership binding. Foreground
    # discovery can call Herdr, so do it outside the ownership and route locks.
    try:
        native = hook_process(env)
        if native != previous["process"]:
            raise BoardError("Claude receiver contact changed")
        _, _, socket_stamp = claude_contact(previous)
    except (OSError, ValueError, KeyError, TypeError):
        raise BoardError(
            "Claude receiver connection could not be revalidated"
        ) from None
    accepting = _claude_accepting(env)
    with (
        ownership_fence(env),
        parent_registry(env) as registry,
        locked(root(env) / "routes.lock"),
    ):
        identity, epoch = previous["identity"], binding["epoch"]
        if (
            read(path) != previous
            or _binding(env, identity, registry, epoch) != binding
        ):
            raise BoardError("Claude receiver assignment or connection changed")
        _check_claude(env, previous)
        try:
            _, _, current_socket = claude_contact(previous)
        except (OSError, ValueError, KeyError, TypeError):
            raise BoardError("Claude receiver connection changed") from None
        if current_socket != socket_stamp:
            raise BoardError("Claude receiver connection changed")
        _publish_claude(
            env,
            {
                **previous,
                "epoch": epoch,
                "binding": binding,
                "accepting": accepting,
                "source": "register",
            },
        )
    return {"status": "bound"}


def _codex(env: Mapping[str, str], identity: str) -> dict[str, Any] | None:
    if not all(env.get(key) for key in codex_queue.ENV_KEYS):
        return None
    thread = identity.partition(":")[2]
    if str(uuid.UUID(thread)) != thread:
        raise BoardError("Codex root identity is not a canonical thread ID")
    home = Path(env["CODEX_HOME"])
    if not home.is_absolute() or not Path(env["CODEX_SQLITE_HOME"]).is_absolute():
        raise BoardError("Codex receiver environment must use absolute locations")
    # Exact root-thread lookup, never latest-file selection. Multiple rollout
    # generations require explicit inspection, not guessing by mtime.
    paths = list((home / "sessions").rglob(f"*{thread}.jsonl"))
    if len(paths) != 1:
        raise BoardError("Codex receiver rollout is missing or ambiguous")
    with paths[0].open("rb") as stream:
        metadata = json.loads(stream.readline())["payload"]
    task = {
        "thread_id": thread,
        "cwd": metadata["cwd"],
        "rollout": str(paths[0].resolve()),
        "environment": {key: env[key] for key in codex_queue.ENV_KEYS},
        "codex": shutil.which("codex", path=env["PATH"]),
    }
    if not task["codex"] or not Path(task["cwd"]).is_absolute():
        raise BoardError("Codex receiver runtime is unavailable")
    _, boundary = codex_queue.history(task, None)
    if not boundary["line_complete"]:
        raise BoardError("Codex receiver rollout is incomplete")
    return {"version": 1, "identity": identity, **task}


def bind_receiver(
    env: Mapping[str, str], *, resume_codex: bool = False
) -> dict[str, str]:
    """Run after parent register/accept, with its registry writer lock released."""
    env = dict(env)
    identity = session_identity(env)
    engine = identity.partition(":")[0]
    epoch = uuid.uuid4().hex
    with (
        ownership_fence(env),
        parent_registry(env) as registry,
        locked(root(env) / "routes.lock"),
    ):
        binding = _binding(env, identity, registry, epoch)
        if binding is None:
            if resume_codex:
                return {
                    "status": "not_configured",
                    "reason": "no_active_board_assignment",
                }
            raise BoardError("receiver has no active board assignment")
        if engine == "agy":
            return {"status": "awaiting_hook"}
        path = root(env) / f"{owner_token(identity)}.json"
        if engine == "codex":
            previous = read(path)
            # Registration that discovers a broken/ambiguous runtime must not
            # leave an older same-generation route usable by later posts.
            pending = {
                "version": 1,
                "identity": identity,
                "binding": None,
                "epoch": epoch,
            }
            if previous is not None and (
                resume_codex or previous.get("paused") is True
            ):
                if previous.get("identity") != identity:
                    raise BoardError(
                        "previous Codex receiver does not match the resumed thread"
                    )
                if not resume_codex and not previous.get("rebind_required"):
                    return {"status": "held", "reason": "receiver_paused"}
                pending = {**previous, **pending}
                if resume_codex:
                    saved_env = previous.get("environment", {})
                    if not isinstance(saved_env, dict) or any(
                        not isinstance(value, str) for value in saved_env.values()
                    ):
                        raise BoardError("invalid saved Codex receiver environment")
                    for key in codex_queue.ENV_KEYS:
                        if key in saved_env:
                            env.setdefault(key, saved_env[key])
            write(path, pending)
        else:
            record = read(path)
            if record is None:
                return {"status": "not_configured", "reason": "route_unavailable"}
            if record.get("identity") != identity:
                raise BoardError("Claude receiver conversation was replaced")
            if record.get("ended"):
                return {"status": "not_configured", "reason": "route_unavailable"}
            _check_claude(env, record)
            previous = record.get("binding")
            fresh_contact = False
            if "session_key" in binding and previous is not None:
                if not isinstance(previous, dict):
                    raise BoardError("invalid Claude receiver binding")
                if set(previous) == LEGACY_BINDING_FIELDS:
                    fresh_contact = not _matches_legacy_binding(
                        previous,
                        active_assignments_for(registry.ownership_index(), identity),
                        binding["assignment_id"],
                    )
                elif previous.get("session_key") != binding["session_key"]:
                    raise BoardError("Claude receiver session binding changed")
            if not fresh_contact:
                if "session_key" in binding:
                    binding["epoch"] = record["epoch"]
                record["binding"] = binding
                write(path, record)
                return {"status": "bound"}
    if engine == "claude":
        assert record is not None
        return _rebind_claude(env, path, record, binding)
    # Directory discovery and rollout validation can be arbitrarily expensive.
    # Keep both registry and routes locks free, then reject superseded results.
    record = _codex(env, identity)
    with (
        ownership_fence(env),
        parent_registry(env) as registry,
        locked(root(env) / "routes.lock"),
    ):
        if _binding(env, identity, registry, epoch) != binding or read(path) != pending:
            raise BoardError("receiver assignment or discovery epoch changed")
        if record is None:
            return {"status": "not_configured", "reason": "route_unavailable"}
        record.update(binding=binding, epoch=pending["epoch"])
        write(path, record)
    return {"status": "bound"}


def _check_claude(env: Mapping[str, str], record: dict[str, Any]) -> None:
    expected = {"version": 1, "identity": record["identity"], "epoch": record["epoch"]}
    if (
        process(record["process"]["pid"]) != record["process"]
        or read(root(env) / "processes" / f"{record['slot']}.json") != expected
        or (
            record["socket"]
            and read(root(env) / "sockets" / f"{owner_token(record['socket'])}.json")
            != expected
        )
    ):
        raise BoardError("Claude receiver conversation was replaced")


def resolve(
    env: Mapping[str, str], notification: Notification | ReceiverBell
) -> dict[str, Any]:
    """Caller holds routes.lock; dispatch holds the common ownership fence.

    Read the atomic ownership index without acquiring registry.lock under
    routes.lock. The fence keeps it stable; normal task updates may proceed.
    Never substitute a different live owner for the pinned notification.
    """
    identity = notification.owner_session
    if identity.partition(":")[0] != notification.engine:
        raise BoardError("receiver engine changed")
    owners = registry(env)
    active = active_assignments_for(owners, identity)
    if not active:
        raise BoardError("receiver assignment is unavailable")
    if notification.parent is not None:
        key = f"{notification.repo}#{notification.parent}"
        owner = active.get(key)
        if owner is None or owner["generation"] != notification.owner_generation:
            raise BoardError("notification owner changed")
    elif notification.repo is not None or notification.owner_generation is not None:
        raise BoardError("inconsistent notification target")
    record = read(root(env) / f"{owner_token(identity)}.json")
    if (
        not record
        or record.get("identity") != identity
        or not isinstance(record.get("epoch"), str)
        or re.fullmatch(r"[0-9a-f]{32}", record["epoch"]) is None
    ):
        raise BoardError("receiver route is unbound or stale")
    if notification.engine == "codex" and record.get("paused") is True:
        raise ReceiverPaused("terminal receiver is paused")
    binding = record.get("binding")
    if not isinstance(binding, dict) or type(binding.get("assignment_id")) is not int:
        raise BoardError("receiver route is unbound or stale")
    with Store(directory(env)).read() as connection:
        assignment = session_name(connection, owners, identity)
        if assignment is None or assignment.id != notification.assignment_id:
            raise BoardError("notification assignment changed")
        sessions = session_schema(connection)
    if not sessions or binding != _session_binding(assignment, record["epoch"]):
        # A v7 route is reusable only while its original parent and generation
        # still belong to this exact session and name assignment.
        if (
            not sessions and notification.parent is None
        ) or not _matches_legacy_binding(binding, active, assignment.id):
            raise BoardError("receiver route is unbound or stale")
        if sessions:
            record = {
                **record,
                "binding": _session_binding(assignment, record["epoch"]),
            }
    if notification.engine == "claude":
        _check_claude(env, record)
    return record
