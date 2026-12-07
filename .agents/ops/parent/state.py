"""Machine-local ownership with the generation's native registry."""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Iterable, Iterator, Mapping, MutableMapping
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any, Literal, NoReturn, TextIO, cast

from lib.identity import session_identity as session_identity
from lib.state_files import (
    StateDirectory,
    atomic_state_writer,
    open_state_directory,
    open_state_lock,
)

from . import command_attempt, metrics
from .execution import validate_authorization
from .policy import digest, object_value
from .registry_native import (
    NativeRegistry,
)
from .registry_native import (
    RegistryConflict as RegistryConflict,
)
from .registry_native import (
    RegistryStateError as RegistryStateError,
)


@dataclass
class _RegistryFiles:
    root: StateDirectory
    lock: TextIO | None = None


OwnerMode = Literal["manual", "autonomous"]
OWNERSHIP_FIELDS = ("session", "status", "generation")


def assignment_timestamp() -> str:
    return datetime.now(UTC).isoformat()


def assignment_matches(row: Mapping[str, Any]) -> bool:
    binding = row.get("assignment_binding")
    return (
        isinstance(binding, dict)
        and type(binding.get("generation")) is int
        and binding == {field: row.get(field) for field in OWNERSHIP_FIELDS}
    )


def confirmed_owner_mode(row: Mapping[str, Any]) -> OwnerMode | None:
    mode = row.get("owner_mode")
    return (
        cast(OwnerMode, mode)
        if mode in ("manual", "autonomous") and assignment_matches(row)
        else None
    )


def confirm_owner_mode(row: dict[str, Any], mode: OwnerMode) -> bool:
    """Record a checked role without inventing a time for legacy ownership."""
    if confirmed_owner_mode(row) == mode:
        return False
    if not assignment_matches(row):
        row.pop("assignment_updated_at", None)
    row["owner_mode"] = mode
    row["assignment_binding"] = {field: row[field] for field in OWNERSHIP_FIELDS}
    return True


def set_assignment_status(
    row: dict[str, Any], status: str, *, mode: OwnerMode | None = None
) -> None:
    mode = mode or confirmed_owner_mode(row)
    row.update(status=status, assignment_updated_at=assignment_timestamp())
    row["assignment_binding"] = {field: row[field] for field in OWNERSHIP_FIELDS}
    if mode is None:
        row.pop("owner_mode", None)
    else:
        row["owner_mode"] = mode


def start_fresh_assignment(
    previous: dict[str, Any],
    session: str,
    generation: int,
    *,
    origin: Literal["register", "dispatcher"],
    owner_mode: OwnerMode,
) -> dict[str, Any]:
    """Start a new owner generation while retaining prior work and ended jobs."""
    from .notification_owners import FIELD

    row = {
        **previous,
        "session": session,
        "generation": generation,
        "assignment_origin": origin,
        "tasks": previous.get("tasks", {}),
        "reviews": previous.get("reviews", []),
    }
    set_assignment_status(row, "active", mode=owner_mode)
    for field in (
        "owner_runtime",
        "display_summary",
        "display_summary_projection",
        "handoff_generation",
        "handoff_note_sha256",
        "handoff_recovery",
        "handoff_display_predecessor",
        FIELD,
    ):
        row.pop(field, None)
    dispatch = row.pop("dispatch", None)
    if dispatch is not None:
        # The supervisor can only reconcile jobs and exit publications while
        # their dispatcher assignment is current.
        if row.get("publication_exit_pending") or any(
            job["phase"] != "ended" for job in dispatch["jobs"].values()
        ):
            raise ValueError(
                "reconcile the previous dispatcher runtimes and exit publication before starting a new assignment"
            )
        row["dispatch_history"] = [*previous.get("dispatch_history", []), dispatch]
    return row


@dataclass(frozen=True)
class Checkpoint:
    key: str | None
    encoded: str


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    if len(pairs) != len({key for key, _ in pairs}):
        raise ValueError("duplicate keys in parent-session state")
    return dict(pairs)


def state_directory() -> Path:
    base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    if not base.is_absolute():
        raise ValueError("XDG_STATE_HOME must be absolute")
    return base / "tennis-lab-agents/parent-sessions"


def _validate_evidence(row: dict[str, Any], path: Path) -> None:
    try:
        for task in row["tasks"].values():
            if "authorization" in task:
                validate_authorization(task["authorization"])
        for review in row["reviews"]:
            request = review["request"]
            version = request.get("schema_version")
            if type(version) is not int or version not in {1, 2, 3, 4}:
                raise ValueError("unknown or malformed saved review request")
            if version >= 2:
                validate_authorization(request.get("authorization"))
            if version >= 3:
                from lib.review_settings import validate_selection

                validate_selection(request.get("review_selection"))
            if version == 4:
                from lib.review_settings import run_id

                run_id(request.get("review_run_id"))
    except (
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        OverflowError,
        RecursionError,
    ) as exc:
        raise RegistryStateError("registry_format", path, str(exc)) from exc


class _Rows(MutableMapping[str, dict[str, Any]]):
    """Load values on demand, retaining live Python references for callers."""

    def __init__(self, native: NativeRegistry, metadata: dict[str, Any]) -> None:
        self.native = native
        self.metadata = metadata
        self.local: dict[str, dict[str, Any] | None] = {}
        self.projections: dict[str, dict[str, dict[str, Any]]] = {}

    @property
    def owners(self) -> dict[str, dict[str, Any]]:
        owners: dict[str, dict[str, Any]] = self.metadata["owners"]
        return owners

    def __getitem__(self, key: str) -> dict[str, Any]:
        if key not in self.local and key in self.owners:
            self.local[key] = self.saved(key)
        result = self.local.get(key)
        if result is None:
            raise KeyError(key)
        return result

    def saved(self, key: str) -> dict[str, Any] | None:
        row: dict[str, Any] | None = self.native.request("get", key=key)
        if row is not None:
            _validate_evidence(row, self.native.path)
        return row

    def __setitem__(self, key: str, row: dict[str, Any]) -> None:
        self.local[key.casefold()] = row

    def __delitem__(self, key: str) -> None:
        if key not in self:
            raise KeyError(key)
        self.local[key] = None

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        if key in self.local:
            return self.local[key] is not None
        return key in self.owners

    def __iter__(self) -> Iterator[str]:
        yield from (key for key in self.owners if key in self)
        yield from (key for key in self.local if key not in self.owners and key in self)

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def local_owners(
        self, *, include_mode: bool = False
    ) -> dict[str, dict[str, Any] | None]:
        metadata = ("owner_mode", "assignment_binding") if include_mode else ()
        return {
            key: None
            if row is None
            else {
                **{field: row[field] for field in OWNERSHIP_FIELDS},
                **{field: row[field] for field in metadata if field in row},
            }
            for key, row in self.local.items()
        }

    def refresh(self, focus: str | None) -> None:
        changed = self.native.request("refresh", focus=focus)
        if changed:
            self.metadata = self.native.request(
                "accept",
                local={key: self.local[key] for key in changed if key in self.local},
                owners=self.local_owners(include_mode=True),
            )
            self._discard(changed)

    def observe(self) -> list[str]:
        response = self.native.request("observe")
        self.metadata = response["view"]
        changed: list[str] = response["changed"]
        self._discard(changed)
        return changed

    def _discard(self, keys: Iterable[str]) -> None:
        for key in keys:
            self.local.pop(key, None)
            for projection in self.projections.values():
                projection.pop(key, None)

    def project(
        self, op: str, keys: Iterable[str]
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        selected = list(keys)
        cached = self.projections.setdefault(op, {})
        missing = [
            key for key in selected if key not in self.local and key not in cached
        ]
        if missing:
            projected = self.native.request(op, keys=missing)
            for row in projected.values():
                _validate_evidence(row, self.native.path)
            cached.update(projected)
        for key in selected:
            yield key, self[key] if key in self.local else cached[key]


class Store:
    _expiry_journal = False

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.path = directory / "registry.json"
        self._rows: _Rows | None = None
        self._lock: TextIO | None = None
        self._focus: str | None = None
        self._write_invalid = False
        self._suspended = False
        self._transaction_guard = RLock()
        self._bound_files: ContextVar[_RegistryFiles | None] = ContextVar(
            "parent registry files", default=None
        )
        self.transaction_epoch = 0

    @property
    def parents(self) -> _Rows:
        if self._rows is None:
            raise ValueError("parent records require an active registry view")
        return self._rows

    @property
    def version(self) -> int:
        return int(self.parents.metadata["version"])

    def loaded_records(self) -> Iterator[tuple[str, dict[str, Any]]]:
        return (
            (key, row) for key, row in self.parents.local.items() if row is not None
        )

    def saved_record(self, key: str) -> dict[str, Any] | None:
        return self.parents.saved(key)

    def ownership_index(self) -> dict[str, dict[str, Any]]:
        rows = self.parents
        current = rows.owners.copy()
        for key, owner in rows.local_owners().items():
            if owner is None:
                current.pop(key, None)
            else:
                current[key] = owner
        return current

    def worker_tasks(
        self, keys: Iterable[str] | None = None
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        rows = self.parents
        return (
            (key, row["tasks"])
            for key, row in rows.project("worker_tasks", rows if keys is None else keys)
        )

    def review_refs(self, repo: str) -> Iterator[tuple[str, dict[str, Any]]]:
        rows = self.parents
        keys = (key for key in rows if key.rpartition("#")[0] == repo.casefold())
        return rows.project("review_refs", keys)

    def _require_current(self) -> None:
        if self._write_invalid:
            raise RegistryConflict(
                "parent registry changed or could not be revalidated; retry the command in a new transaction"
            )

    def require_transaction(self) -> None:
        if self._lock is None or self._suspended:
            raise ValueError("I/O requires an active registry transaction")
        self._require_current()

    def require_unlocked(self) -> None:
        if self._lock is not None and not self._suspended:
            raise ValueError(
                "detached client requires the registry lock to be released"
            )

    def conflict(self, message: str) -> NoReturn:
        self._write_invalid = True
        metrics.count("conflicts")
        raise RegistryConflict(message)

    def _checkpoint_values(self, key: str | None) -> list[Any]:
        return [
            self.version,
            dict(self.parents) if key is None else self.parents.get(key),
        ]

    def checkpoint(self) -> Checkpoint:
        self.require_transaction()
        key = self._focus
        return Checkpoint(
            key, json.dumps(self._checkpoint_values(key), ensure_ascii=False)
        )

    def revalidate(self, checkpoint: Checkpoint) -> None:
        self.require_transaction()
        with metrics.timed("registry.compare"):
            equal = self.parents.native.request(
                "compare",
                expected_json=checkpoint.encoded,
                live=self._checkpoint_values(checkpoint.key),
            )
        if not equal:
            self.conflict(
                "parent registry changed between transactions; retry the command"
            )

    def focus(self, key: str) -> None:
        self._focus = key.casefold()
        if self._rows is not None:
            # Validate the selected record before the first GitHub lookup.
            self._rows.get(self._focus)

    @contextmanager
    def _files(self, *, create: bool = False) -> Iterator[_RegistryFiles]:
        bound = self._bound_files.get()
        if bound is not None:
            yield bound
            return
        with open_state_directory(
            self.directory, target=self.path, create=create
        ) as root:
            files = _RegistryFiles(root)
            token = self._bound_files.set(files)
            try:
                yield files
            finally:
                self._bound_files.reset(token)

    def _verify_files(self, files: _RegistryFiles) -> None:
        files.root.verify(self.path)
        if files.lock is not None:
            files.root.verify_lock(self.directory / "registry.lock", files.lock)

    @contextmanager
    def _hold_lock(self, name: str, mode: int) -> Iterator[TextIO]:
        path = self.directory / name
        with (
            self._files(create=True) as files,
            open_state_lock(path, directory=files.root) as lock,
        ):
            if name == "registry.lock" and files.lock is not None:
                raise ValueError("registry lock is already held by this Store")
            try:
                metrics.flock(
                    lock, mode, kind=name.partition("-")[0].removesuffix(".lock")
                )
                files.root.verify(self.path)
                files.root.verify_lock(path, lock)
                if name == "registry.lock":
                    files.lock = lock
                try:
                    yield lock
                finally:
                    if files.lock is lock:
                        files.lock = None
            finally:
                metrics.closed(lock)

    @contextmanager
    def operation(self, key: str) -> Iterator[None]:
        """Serialize a parent's mutations while its registry lock is released."""
        with self._hold_lock(f"operation-{digest(key)}.lock", fcntl.LOCK_EX):
            yield

    @contextmanager
    def ownership(self) -> Iterator[None]:
        """Fence owner changes and one board send, outside any transaction.

        All worktrees use this one host-state lock. Ordinary registry updates
        do not participate. Never wait for it while holding registry.lock.
        """
        with self._ownership():
            yield

    @contextmanager
    def _ownership(self) -> Iterator[None]:
        # Wait for another thread's live transaction before checking for nesting.
        with self._transaction_guard:
            bound = self._bound_files.get()
            if self._lock is not None or (bound is not None and bound.lock is not None):
                raise ValueError(
                    "ownership fence must precede the registry transaction"
                )
        with self._hold_lock("ownership.lock", fcntl.LOCK_EX):
            yield

    def _open_native(
        self, stack: ExitStack, *, writable: bool = False
    ) -> NativeRegistry:
        try:
            files = stack.enter_context(self._files())
        except FileNotFoundError:
            if writable:
                raise
            root_fd = lock_fd = None
        else:
            self._verify_files(files)
            root_fd = files.root.fd
            lock_fd = files.lock.fileno() if writable and files.lock else None
        return stack.enter_context(NativeRegistry.open(self.path, root_fd, lock_fd))

    def _open_rows(self, stack: ExitStack, *, writable: bool = False) -> _Rows:
        with metrics.timed("registry.read"):
            native = self._open_native(stack, writable=writable)
            if writable and self._expiry_journal:
                native.request("recover_expiry")
            rows = _Rows(native, native.request("load"))
            if rows.metadata["version"] == 1:
                # The monolithic v1 reader validated all saved evidence before
                # allowing a command to contact GitHub or change ownership.
                for key in rows:
                    rows[key]
            return rows

    @contextmanager
    def _using(self, rows: _Rows) -> Iterator[Store]:
        previous, self._rows = self._rows, rows
        try:
            yield self
        finally:
            self._rows = previous

    @contextmanager
    def snapshot(self) -> Iterator[Store]:
        """Pin a read-only view without creating a lock or directory."""
        with (
            self._transaction_guard,
            ExitStack() as stack,
            self._using(self._open_rows(stack)),
        ):
            yield self

    def observe_changes(self) -> list[str]:
        """Advance a read-only snapshot and return the keys of changed records."""
        return self.parents.observe()

    @contextmanager
    def consistent_snapshot(self, *, hold_lock: bool = False) -> Iterator[Store]:
        """Pin a read-only view, optionally keeping writers out through its use."""
        with self._transaction_guard, ExitStack() as stack, ExitStack() as locks:
            lock = locks.enter_context(self._hold_lock("registry.lock", fcntl.LOCK_SH))
            locks.callback(metrics.flock, lock, fcntl.LOCK_UN)
            rows = self._open_rows(stack)
            if not hold_lock:
                locks.close()
            with self._using(rows):
                yield self

    @contextmanager
    def locked(self) -> Iterator[Store]:
        # Keep other threads out of this Store while its flock is released for I/O.
        with self._transaction_guard:
            if self._lock is not None:
                raise ValueError("registry transaction is already active")
            with (
                self._hold_lock("registry.lock", fcntl.LOCK_EX) as lock,
                ExitStack() as stack,
            ):
                self.transaction_epoch += 1
                self._write_invalid = False
                self._lock = lock
                try:
                    with self._using(self._open_rows(stack, writable=True)):
                        yield self
                finally:
                    self._lock = None
                    self._suspended = False

    @contextmanager
    def unlocked_read(self) -> Iterator[None]:
        """Release registry.lock for GitHub and reconcile changed durable rows."""
        self.require_transaction()
        lock = self._lock
        files = self._bound_files.get()
        assert lock is not None and files is not None
        rows = self.parents
        self._write_invalid = True
        self._verify_files(files)
        rows.native.request("suspend")
        self._write_invalid = False
        metrics.flock(lock, fcntl.LOCK_UN)
        self._suspended = True
        input_conflict = False
        try:
            yield
        except RegistryConflict:
            input_conflict = True
            raise
        finally:
            metrics.flock(lock, fcntl.LOCK_EX)
            self._suspended = False
            self._write_invalid = True
            try:
                with metrics.timed("registry.compare"):
                    self._verify_files(files)
                    rows.refresh(self._focus)
            except RegistryConflict as exc:
                self.conflict(str(exc))
            except (ValueError, OSError, KeyError, TypeError) as exc:
                if isinstance(exc, RegistryStateError) and exc.reason in {
                    "registry_expiry_journal",
                    "registry_ownership_journal",
                }:
                    raise
                raise RegistryConflict(
                    "parent registry could not be revalidated"
                ) from exc
            self._write_invalid = input_conflict

    def registry_exists(self) -> bool:
        if self._rows is not None:
            return bool(self.parents.metadata["exists"])
        with ExitStack() as stack:
            return bool(self._open_rows(stack).metadata["exists"])

    def read_record(self, key: str, *, casefold: bool = False) -> dict[str, Any] | None:
        """Read the named durable record without changing the active view."""
        with metrics.timed("registry.read"), ExitStack() as stack:
            native = self._open_native(stack)
            native.request("load", validate=False)
            row = native.request("get", key=key, casefold=casefold)
            return None if row is None else object_value(row)

    def read_data(self) -> dict[str, Any]:
        """Materialize all records for callers that scan the entire registry."""
        with metrics.timed("registry.read"), ExitStack() as stack:
            native = self._open_native(stack)
            metadata = native.request("load", validate=False)
            return {
                "version": metadata["version"],
                "parents": {
                    key: native.request("get", key=key) for key in metadata["keys"]
                },
            }

    def migrate(self) -> None:
        self.require_transaction()
        if self.version == 1:
            self._save(migrate=True)

    def save(self) -> None:
        self._save(migrate=False)

    def _save(self, *, migrate: bool) -> None:
        self.require_transaction()
        rows = self.parents
        files = self._bound_files.get()
        assert files is not None
        self._write_invalid = True
        with metrics.timed("registry.save"):
            self._verify_files(files)
            rows.native.request(
                "prepare",
                updates=rows.local,
                migrate=migrate,
                expiry=self._expiry_journal,
            )
            self._verify_files(files)
            rows.metadata = rows.native.request("publish")
            command_attempt.effect("registry")
            attempt = command_attempt.ACTIVE.get()
            if attempt is not None:
                for key, row in rows.local.items():
                    attempt.saved(self.directory, key, row or {})
        self._write_invalid = False

    @staticmethod
    def write_json(path: Path, value: Any) -> None:
        """Write other ops artifacts that share the state file primitives."""
        with atomic_state_writer(path) as stream, metrics.timed("state.serialize"):
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
        command_attempt.effect("local_state", file=path.name)
