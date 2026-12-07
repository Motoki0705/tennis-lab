"""Fence retries of optimistic observations at the public command boundary."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .guidance import Refusal

ATTEMPTS = 3
# These operations reconcile their writes on re-entry. Child creation and
# Project creation pin the IDs returned by GitHub before re-observing state.
RECONCILED_COMMANDS = {
    "agree",
    "checking",
    "configure-delegation",
    "create-child",
    "handoff",
    "note",
    "notify",
    "project-setup",
    "project-sync",
    "reconcile",
    "record-worker-ended",
    "register",
    "release",
}
REVIEW_PREPARATION = {"review-request", "merge-continue", "merge-rebind"}


@dataclass
class Attempt:
    command: str
    index: int = 1
    effects: list[dict[str, Any]] = field(default_factory=list)
    fences: dict[tuple[Path, str], tuple[Any, ...]] = field(default_factory=dict)
    inputs: dict[str, str] = field(default_factory=dict)
    project_creations: dict[str, set[str]] = field(default_factory=dict)
    review_run: str | None = None
    audit_started: bool = False
    audit: Any = None

    def observe(self, directory: Path, key: str, row: dict[str, Any]) -> None:
        current = self._ownership(row)
        original = self.fences.setdefault((directory, key), current)
        if original != current:
            raise Refusal(
                "assignment_changed",
                "parent assignment changed during the operation",
                "現在の担当と世代を照合し、その担当で続行できる操作を選ぶ。",
            )

    @staticmethod
    def _ownership(row: dict[str, Any]) -> tuple[Any, ...]:
        return tuple(row.get(field) for field in ("session", "generation", "status"))

    def saved(self, directory: Path, key: str, row: dict[str, Any]) -> None:
        if (directory, key) in self.fences:
            self.fences[directory, key] = self._ownership(row)

    @property
    def retryable(self) -> bool:
        if self.index >= ATTEMPTS:
            return False
        if self.command in REVIEW_PREPARATION:
            # These commands can record runner end evidence before publishing
            # the progression. A progression file or write fences replay.
            return all(effect["kind"] == "registry" for effect in self.effects)
        return not self.effects or (
            self.command in RECONCILED_COMMANDS
            and all(
                item["state"] == "confirmed" and item["kind"] != "response"
                for item in self.effects
            )
        )


ACTIVE: ContextVar[Attempt | None] = ContextVar("parent_cli_attempt", default=None)


def read_input(path: str) -> str:
    attempt = ACTIVE.get()
    if attempt is None:
        return Path(path).read_text(encoding="utf-8")
    if path not in attempt.inputs:
        attempt.inputs[path] = Path(path).read_text(encoding="utf-8")
    return attempt.inputs[path]


def effect(kind: str, state: str = "confirmed", **facts: Any) -> dict[str, Any]:
    record = {"kind": kind, "state": state, **facts}
    attempt = ACTIVE.get()
    if attempt is not None:
        attempt.effects.append(record)
    return record


def project_created(connection: str, identifier: str) -> None:
    if attempt := ACTIVE.get():
        attempt.project_creations.setdefault(connection, set()).add(identifier)


def verify_project_creations(connection: str, observed_ids: set[str]) -> None:
    """Fence recreation if GitHub has confirmed a node but omits it on read."""
    attempt = ACTIVE.get()
    if (
        attempt is not None
        and attempt.project_creations.get(connection, set()) - observed_ids
    ):
        raise ValueError(
            f"confirmed Project {connection} creation is not visible in the current snapshot"
        )


def created_issue(endpoint: str, marker: str) -> int | None:
    """Find the confirmed issue even before GitHub's listing includes it."""
    attempt = ACTIVE.get()
    if attempt is None:
        return None
    for item in reversed(attempt.effects):
        if item.get("endpoint") == endpoint and item.get("task_marker") == marker:
            number = item.get("issue")
            return number if type(number) is int else None
    return None
