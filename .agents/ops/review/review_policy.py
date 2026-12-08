"""Shared review utilities for authorship, publication and check observations."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

AGENTS = ("claude", "codex", "agy")
BRANCH_PREFIXES: Mapping[str, str] = {f"{name}/": name for name in AGENTS}
AGENT_LABELS: Mapping[str, str] = {f"agent:{name}": name for name in AGENTS}

# Authorship selects which PRs are reviewed, never who reviews them: the reviewer
# agent comes from the review policy in agents.conf (lib/review_settings.py).

NEEDS_HUMAN_LABEL = "needs-human"


# --------------------------------------------------------------------------- authorship


class AuthorConflictError(ValueError):
    """The PR carries contradicting authorship signals."""


def detect_author_agent(head_ref: str, labels: Iterable[str]) -> str | None:
    """Return the agent that authored a PR, or ``None`` when it cannot be determined.

    The branch prefix is the primary signal and ``agent:<name>`` labels are auxiliary.
    Contradicting signals raise instead of silently picking one side.
    """
    by_branch = next(
        (
            agent
            for prefix, agent in BRANCH_PREFIXES.items()
            if head_ref.startswith(prefix)
        ),
        None,
    )
    by_label = sorted(
        {AGENT_LABELS[label] for label in labels if label in AGENT_LABELS}
    )
    if len(by_label) > 1:
        raise AuthorConflictError(f"multiple agent labels on the PR: {by_label}")
    label_agent = by_label[0] if by_label else None
    if by_branch is not None and label_agent is not None and by_branch != label_agent:
        raise AuthorConflictError(
            f"branch {head_ref!r} says {by_branch} but label says {label_agent}"
        )
    return by_branch if by_branch is not None else label_agent


# --------------------------------------------------------------------------- path lists


def load_list_file(path: Path) -> tuple[str, ...]:
    """Read a one-entry-per-line file; ``#`` starts a comment. Empty lists are errors."""
    entries: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        entry = raw.split("#", 1)[0].strip()
        if entry:
            entries.append(entry)
    if not entries:
        raise ValueError(f"{path} contains no entries")
    return tuple(entries)


def neutralize_markers(text: str) -> str:
    """Prevent untrusted agent output and paths from forming HTML comments."""
    return text.replace("<!--", "&lt;!--").replace("-->", "--&gt;")


# --------------------------------------------------------------------------- CI state


class CheckState(StrEnum):
    SUCCESS = "success"
    PENDING = "pending"
    FAILURE = "failure"


@dataclass(frozen=True)
class Check:
    name: str
    state: CheckState


_RUN_OK = {"SUCCESS", "NEUTRAL", "SKIPPED"}
_RUN_BAD = {
    "FAILURE",
    "CANCELLED",
    "TIMED_OUT",
    "ACTION_REQUIRED",
    "STARTUP_FAILURE",
    "STALE",
}
_CONTEXT_STATES = {
    "SUCCESS": CheckState.SUCCESS,
    "PENDING": CheckState.PENDING,
    "EXPECTED": CheckState.PENDING,
    "FAILURE": CheckState.FAILURE,
    "ERROR": CheckState.FAILURE,
}


# gh prints an unset GraphQL DateTime (e.g. a queued CheckRun's startedAt) as Go's zero
# time instead of null.
_ZERO_TIME = datetime(1, 1, 1, tzinfo=UTC)
# Pessimism order used when the latest run of a check cannot be determined.
_SEVERITY = {CheckState.SUCCESS: 0, CheckState.PENDING: 1, CheckState.FAILURE: 2}


def check_started_at(item: Mapping[str, Any]) -> datetime | None:
    """``startedAt`` as an aware datetime, or ``None`` when unset (null, "" or zero time)."""
    raw = item.get("startedAt")
    if raw is None or raw == "":
        return None
    started = datetime.fromisoformat(str(raw))
    if started.tzinfo is None:
        raise ValueError(f"statusCheckRollup startedAt without timezone: {raw!r}")
    return None if started == _ZERO_TIME else started


def _check_from_rollup(item: Mapping[str, Any]) -> tuple[tuple[str, str], Check]:
    kind = item.get("__typename")
    if kind == "CheckRun":
        name = str(item["name"])
        status = item.get("status")
        if status != "COMPLETED":
            state = CheckState.PENDING
        elif item.get("conclusion") in _RUN_OK:
            state = CheckState.SUCCESS
        elif item.get("conclusion") in _RUN_BAD:
            state = CheckState.FAILURE
        else:
            raise ValueError(f"unknown CheckRun conclusion: {item.get('conclusion')!r}")
        return (str(item.get("workflowName") or ""), name), Check(name, state)
    if kind == "StatusContext":
        name = str(item["context"])
        raw_state = item.get("state")
        if raw_state not in _CONTEXT_STATES:
            raise ValueError(f"unknown StatusContext state: {raw_state!r}")
        return ("", name), Check(name, _CONTEXT_STATES[raw_state])
    raise ValueError(f"unknown statusCheckRollup entry type: {kind!r}")


def normalize_rollup(items: Iterable[Mapping[str, Any]]) -> tuple[Check, ...]:
    """Collapse a ``statusCheckRollup`` to the latest run per (workflow, check name).

    When the latest run cannot be determined (runs without ``startedAt``, or several runs
    sharing the latest time) the most pessimistic state among the candidates is used
    (failure > pending > success), preserving an unordered queued re-run as pending.
    """
    runs: dict[tuple[str, str], list[tuple[datetime | None, Check]]] = {}
    for item in items:
        key, check = _check_from_rollup(item)
        runs.setdefault(key, []).append((check_started_at(item), check))
    result: list[Check] = []
    for entries in runs.values():
        dated = [started for started, _ in entries if started is not None]
        newest = max(dated) if dated else None
        candidates = [
            check for started, check in entries if started is None or started == newest
        ]
        result.append(max(candidates, key=lambda check: _SEVERITY[check.state]))
    return tuple(result)
