"""Keep a lost ownership registry from becoming a new dispatcher installation."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lib.state_files import open_state_directory
from parent.github import GitHub
from parent.state import Store

from .diagnostics import README, DispatcherError

if TYPE_CHECKING:
    from .schedule import Schedule


def require_client(gh: GitHub, store: Store) -> None:
    if gh._store is not store:
        raise ValueError("GitHub client must use the transaction's Store instance")


def progression_reads(row: dict[str, Any]) -> bool:
    """Keep bounded reads after a progression hands work back to supervision."""
    return any(
        "id" in event for event in row.get("progression_notifications", {}).values()
    ) or any(
        "repair" in job or job.get("targeted_history", False)
        for job in row.get("dispatch", {}).get("jobs", {}).values()
    )


def client_for(gh: GitHub, store: Store, *, targeted_history: bool = False) -> GitHub:
    """An independent parent/query scope, bound to the same transaction."""
    import copy

    require_client(gh, store)
    client = copy.copy(gh)
    client.parent = None
    client._cache = {}
    client._history_rows = None
    client._history_scope = False
    client.targeted_history = gh.targeted_history or targeted_history
    return client


@contextmanager
def repository_scope(store: Store) -> Iterator[None]:
    """Collections inspect multiple owners; never merge against one parent."""
    previous, store._focus = store._focus, None
    try:
        yield
    finally:
        store._focus = previous


class RepositoryStore(Store):
    """Operations whose admission depends on more than one parent."""

    def focus(self, key: str) -> None:
        self._focus = None


def _has_records(path: Path) -> bool:
    try:
        with open_state_directory(path) as directory:
            return bool(os.listdir(directory.fd))
    except FileNotFoundError:
        return False


class DispatchStore(RepositoryStore):
    def __init__(self, directory: Path, schedule: Schedule) -> None:
        super().__init__(directory)
        self.schedule = schedule
        self._job_observations: list[dict[str, Any]] = []

    @contextmanager
    def unlocked_read(self) -> Iterator[None]:
        self.require_transaction()
        before = self.schedule.read_optional()
        try:
            with super().unlocked_read():
                yield
        finally:
            self.require_transaction()
            try:
                after = self.schedule.read_optional()
            except (ValueError, OSError, KeyError, TypeError):
                self.conflict("dispatcher schedule could not be revalidated")
            if before != after:
                self.conflict(
                    "dispatcher schedule changed during I/O; retry the command"
                )

    def _require_registry(self) -> None:
        schedule = self.schedule.read_optional()
        worker_records = _has_records(self.schedule.directory / "workers")
        judgement_records = _has_records(self.schedule.directory / "judgements")
        missing = not self.registry_exists()
        assigned = schedule is not None and any(
            candidate.get("state") == "assigned"
            for run in schedule["runs"]
            for candidate in run["candidates"].values()
        )
        if (
            missing and (schedule is not None or worker_records or judgement_records)
        ) or (not self.parents and (worker_records or assigned)):
            raise DispatcherError(
                "registry_missing",
                "The parent registry is missing or empty despite dispatcher history.",
                f"Follow the registry recovery procedure in {README} to stop the dispatcher and restore a verified backup.",
                state_path="parent-sessions/registry.json",
            )

    @contextmanager
    def snapshot(self) -> Iterator[Store]:
        with super().snapshot():
            self._require_registry()
            yield self

    @contextmanager
    def locked(self) -> Iterator[Store]:
        observations: list[dict[str, Any]] = []
        try:
            with super().locked():
                try:
                    self._focus = None
                    self._require_registry()
                    yield self
                finally:
                    observations, self._job_observations = self._job_observations, []
        finally:
            if observations:
                from decision_logs.observations import saved_jobs

                saved_jobs(observations)

    def save(self) -> None:
        self._require_registry()
        changed = []
        for key, row in self.loaded_records():
            jobs = (row.get("dispatch") or {}).get("jobs", {})
            if not jobs:
                continue
            previous = ((self.saved_record(key) or {}).get("dispatch") or {}).get("jobs", {})
            for identifier, job in jobs.items():
                if job != previous.get(identifier):
                    changed.append(deepcopy(job))
        super().save()
        self._job_observations.extend(changed)
