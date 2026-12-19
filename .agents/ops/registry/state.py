"""Machine-local ownership with the generation's native registry."""

from __future__ import annotations

import fcntl
from collections.abc import Iterator, Mapping, MutableMapping
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any, Literal, TextIO, cast

from lib.json_values import digest
from lib.state_files import (
    StateDirectory,
    open_state_directory,
    open_state_lock,
    state_root,
)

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


def state_directory() -> Path:
    return state_root() / "parent-sessions"


class _Rows(MutableMapping[str, dict[str, Any]]):
    """Load values on demand, retaining live Python references for callers."""

    def __init__(self, native: NativeRegistry, metadata: dict[str, Any]) -> None:
        self.native = native
        self.metadata = metadata
        self.local: dict[str, dict[str, Any] | None] = {}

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

    def local_owners(self) -> dict[str, dict[str, Any] | None]:
        return {
            key: None
            if row is None
            else {
                **{field: row[field] for field in OWNERSHIP_FIELDS},
            }
            for key, row in self.local.items()
        }


class Store:
    _expiry_journal = False

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.path = directory / "registry.json"
        self._rows: _Rows | None = None
        self._lock: TextIO | None = None
        self._write_invalid = False
        self._transaction_guard = RLock()
        self._bound_files: ContextVar[_RegistryFiles | None] = ContextVar(
            "assignment registry files", default=None
        )

    @property
    def parents(self) -> _Rows:
        if self._rows is None:
            raise ValueError("assignment records require an active registry view")
        return self._rows

    @property
    def version(self) -> int:
        return int(self.parents.metadata["version"])

    def ownership_index(self) -> dict[str, dict[str, Any]]:
        rows = self.parents
        current = rows.owners.copy()
        for key, owner in rows.local_owners().items():
            if owner is None:
                current.pop(key, None)
            else:
                current[key] = owner
        return current

    def _require_current(self) -> None:
        if self._write_invalid:
            raise RegistryConflict(
                "assignment registry changed or could not be revalidated; retry the command in a new transaction"
            )

    def require_transaction(self) -> None:
        if self._lock is None:
            raise ValueError("I/O requires an active registry transaction")
        self._require_current()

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
                fcntl.flock(lock, mode)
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
                fcntl.flock(lock, fcntl.LOCK_UN)

    @contextmanager
    def operation(self, key: str) -> Iterator[None]:
        """Serialize issue mutations while its registry lock is released."""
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
        native = self._open_native(stack, writable=writable)
        if writable and self._expiry_journal:
            native.request("recover_expiry")
        rows = _Rows(native, native.request("load"))
        if rows.metadata["version"] == 1:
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

    @contextmanager
    def consistent_snapshot(self, *, hold_lock: bool = False) -> Iterator[Store]:
        """Pin a read-only view, optionally keeping writers out through its use."""
        with self._transaction_guard, ExitStack() as stack, ExitStack() as locks:
            lock = locks.enter_context(self._hold_lock("registry.lock", fcntl.LOCK_SH))
            locks.callback(fcntl.flock, lock, fcntl.LOCK_UN)
            rows = self._open_rows(stack)
            if not hold_lock:
                locks.close()
            with self._using(rows):
                yield self

    @contextmanager
    def locked(self) -> Iterator[Store]:
        # Keep a single transaction per Store.
        with self._transaction_guard:
            if self._lock is not None:
                raise ValueError("registry transaction is already active")
            with (
                self._hold_lock("registry.lock", fcntl.LOCK_EX) as lock,
                ExitStack() as stack,
            ):
                self._write_invalid = False
                self._lock = lock
                try:
                    with self._using(self._open_rows(stack, writable=True)):
                        yield self
                finally:
                    self._lock = None

    def read_record(self, key: str) -> dict[str, Any] | None:
        with self.snapshot():
            return self.parents.get(key)

    def read_data(self) -> dict[str, Any]:
        """Materialize all records for callers that scan the entire registry."""
        with ExitStack() as stack:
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
        self._verify_files(files)
        rows.native.request(
            "prepare",
            updates=rows.local,
            migrate=migrate,
            expiry=self._expiry_journal,
        )
        self._verify_files(files)
        rows.metadata = rows.native.request("publish")
        self._write_invalid = False
