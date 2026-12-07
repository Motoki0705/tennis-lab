"""Compose live Herdr and runner observations with explicit GitHub reads."""

from __future__ import annotations

from copy import deepcopy
from threading import Lock
from typing import Any

from worker_status.collector import collect_status
from worker_status.task_view import prefer_local_title

from . import runtime
from .errors import BoardError
from .web_data import BoardReader


class ExecutionReader:
    """Serialize local observation and retain the last successful GitHub read."""

    def __init__(self, board: BoardReader) -> None:
        self.board = board
        self.remote: dict[str, Any] | None = None
        self.refreshing = False
        self.refresh_revision = 0
        self.refresh_result: str | None = None
        self.lock = Lock()
        self.local_lock = Lock()

    def _cached_github(
        self, observation: dict[str, Any], remote: dict[str, Any] | None
    ) -> None:
        if remote is None:
            return
        observation["github"] = deepcopy(remote["github"])
        previous = {
            (row["repo"], row["parent"], row["generation"]): row
            for row in remote["parents"]
        }
        for parent in observation["parents"]:
            cached = previous.get(
                (parent["repo"], parent["parent"], parent["generation"])
            )
            if cached is None:
                continue
            children = {row["child"]: row for row in cached["children"]}
            for child in parent["children"]:
                old = children.pop(child["child"], None)
                # Do not attach an old stop/launch observation to a redelegation.
                if old is not None and old["delegation"] == child["delegation"]:
                    child["github"] = deepcopy(old["github"])
                    prefer_local_title(child)
            # Formal GitHub children may have no local task yet. Preserve their
            # last explicit observation, including its original local timestamp.
            for old in children.values():
                if old["run"] is not None or old["delegation"] is not None:
                    continue
                child = deepcopy(old)
                child["cached_local_observation"] = True
                parent["children"].append(child)
            parent["children"].sort(key=lambda row: row["child"])

    @staticmethod
    def _attach_herdr(observation: dict[str, Any], herdr: dict[str, Any]) -> None:
        observation["herdr"] = {
            "status": "observed",
            "observed_at": herdr["observed_at"],
        }
        used: set[int] = set()
        for parent in observation["parents"]:
            match = herdr["parents"][f"{parent['repo']}#{parent['parent']}"]
            used.add(match["index"])
            parent["herdr"] = {
                "status": "matched",
                "method": match["method"],
                "session": deepcopy(herdr["sessions"][match["index"]]),
            }
        observation["sessions"] = [
            row for index, row in enumerate(herdr["sessions"]) if index not in used
        ]

    def _refresh_state(self) -> dict[str, Any]:
        """Caller holds the cache lock; never perform source reads here."""
        return {
            "epoch": self.board.epoch,
            "status": "running" if self.refreshing else "idle",
            "revision": self.refresh_revision,
            "result": self.refresh_result,
        }

    def _collect(self, herdr: dict[str, Any], *, github: bool) -> dict[str, Any]:
        return collect_status(
            state_dir=self.board.store.directory.parent / "parent-sessions",
            github=github,
            secrets=herdr["private"],
            assignments={key: match["owner"] for key, match in herdr["parents"].items()},
            projection_lock=self.local_lock if github else None,
        )

    def _local(self, *, duplicate_refresh: bool) -> tuple[int, dict[str, Any]]:
        if not self.local_lock.acquire(blocking=False):
            with self.lock:
                return 202, {"github_refresh": self._refresh_state()}
        try:
            with self.lock:
                remote, state = self.remote, self._refresh_state()
            herdr = runtime.sessions(self.board.env)
            observation = self._collect(herdr, github=False)
            self._cached_github(observation, remote)
            self._attach_herdr(observation, herdr)
            observation["github_refresh"] = state
            data = self.board.execution_names(observation, herdr)
            return (202 if duplicate_refresh else 200), data
        finally:
            self.local_lock.release()

    def _claim_refresh(self) -> bool:
        with self.lock:
            if self.refreshing:
                return False
            if not self.local_lock.acquire(blocking=False):
                raise BoardError("execution observation in progress")
            self.refreshing = True
            self.refresh_revision += 1
            return True

    def _refresh(self) -> dict[str, Any]:
        try:
            try:
                herdr = runtime.sessions(self.board.env)
            finally:
                self.local_lock.release()
            observation = self._collect(herdr, github=True)
            with self.local_lock:
                for parent in observation["parents"]:
                    for child in parent["children"]:
                        child["github"]["fetched_at"] = observation["github"]["fetched_at"]
                self._attach_herdr(observation, herdr)
                observation = self.board.execution_names(observation, herdr)
                published = deepcopy(observation)
        except Exception:
            with self.lock:
                self.refreshing = False
                self.refresh_result = "failed"
                self.refresh_revision += 1
            raise
        with self.lock:
            self.remote = published
            self.refreshing = False
            self.refresh_result = "succeeded"
            self.refresh_revision += 1
            observation["github_refresh"] = self._refresh_state()
        return observation

    def read(self, *, refresh: bool = False) -> tuple[int, dict[str, Any]]:
        if refresh and self._claim_refresh():
            return 200, self._refresh()
        return self._local(duplicate_refresh=refresh)
