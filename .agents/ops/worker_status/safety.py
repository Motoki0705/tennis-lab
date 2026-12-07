"""Apply the board public contract before publishing any free-form runner text."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from board.errors import BoardError
from board.literal_matcher import LiteralMatcher
from board.safety import PublicGuard, truncate
from parent.worker_slots import workers

PRIVATE_ENV_KEYS = (
    "CLAUDE_CODE_SESSION_ID",
    "CLAUDE_CODE_PARENT_SESSION_ID",
    "CLAUDE_CODE_AGENT_ID",
    "CODEX_SESSION_ID",
    "CODEX_THREAD_ID",
    "AGENT_RUNTIME_RUN_DIR",
    "AGENT_RUNTIME_TASK_ID",
)
_CREDENTIAL = re.compile(
    r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]+|sk-[A-Za-z0-9_-]{20,})\b"
    r"|\b(?:token|password|secret|api[_-]?key)\s*[:=]",
    re.IGNORECASE,
)


class StatusError(ValueError):
    """A public error code, without private paths, log excerpts or identities."""


class Guard:
    def __init__(
        self, parents: Mapping[str, Any], env: Mapping[str, str] | None = None
    ) -> None:
        env = os.environ if env is None else env
        self._public = PublicGuard(parents, env)
        self._private = LiteralMatcher()
        # Logs can quote arbitrary environment values. Do not expose them just
        # because their variable name is not one of the board's identity keys.
        self._text_environment = LiteralMatcher(v for v in env.values() if len(v) >= 8)
        self.remember(*(env.get(key) for key in PRIVATE_ENV_KEYS))
        for row in parents.values():
            self.observe_parent(row)

    def observe_parent(self, row: Mapping[str, Any]) -> None:
        """Keep all observed owners/run references private across a handoff retry."""
        self.remember(row["session"].partition(":")[2])
        for _, _, task in workers(row.get("tasks", {})):
            self.remember(task.get("delegation_id"))
            self.remember_path(task.get("worktree"))
            runs = task.get("worker_runs", [])
            for run in runs if isinstance(runs, list) else []:
                if isinstance(run, dict):
                    self.remember_path(run.get("run_dir"))
                    self.remember(run.get("delegation_id"))

    def remember(self, *values: Any) -> None:
        self._private.add(*(v for v in values if isinstance(v, str)))

    def remember_path(self, value: Any) -> None:
        if not isinstance(value, str) or not value:
            return
        name = Path(value).name
        if "/" in value or "\\" in value:
            self._private.add(value)
        if len(name) >= 8 and name != "registered":
            self._private.add(name)

    def check(self, value: Any) -> None:
        try:
            self._public.check(value)
        except BoardError as exc:
            raise StatusError("unsafe_public_field") from exc

        def visit(item: Any) -> None:
            if isinstance(item, str):
                if self._private.search(item) or _CREDENTIAL.search(item):
                    raise StatusError("unsafe_public_field")
            elif isinstance(item, Mapping):
                for key, entry in item.items():
                    visit(key)
                    visit(entry)
            elif isinstance(item, (list, tuple)):
                for entry in item:
                    visit(entry)

        visit(value)

    def text(
        self, value: Any, *, limit: int = 300, first_line: bool = False
    ) -> dict[str, Any]:
        if value is None:
            return {"status": "unavailable", "text": None, "truncated": False}
        if not isinstance(value, str):
            raise ValueError("invalid free text")
        hidden = {"status": "hidden", "text": None, "truncated": False}
        if self._text_environment.search(value):
            return hidden
        try:
            self.check(value)
            shown = value.split("\n", 1)[0] if first_line else value
            prefix = truncate(shown, limit)
            if prefix != value:
                self.check(prefix)
        except StatusError:
            return hidden
        return {
            "status": "visible",
            "text": prefix,
            "truncated": len(prefix) < len(shown),
        }
