"""Reusable review utilities for authorship, publication and check observations."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / ".agents/ops"))
P = importlib.import_module("lib.ops_review.review_policy")


# --------------------------------------------------------------------------- authorship


@pytest.mark.parametrize(
    ("head_ref", "labels", "expected"),
    [
        ("codex/feature", [], "codex"),
        ("claude/i1058-cross-review", [], "claude"),
        ("claude/x", ["agent:claude", "tests"], "claude"),
        ("fix/issue-1", ["agent:codex"], "codex"),
        ("agy/feature", [], "agy"),
        ("fix/issue-2", ["agent:agy"], "agy"),
        ("agy/feature", ["agent:agy"], "agy"),
        ("refactor/followup", ["documentation"], None),
        ("codexfoo/x", [], None),
        ("Claude/x", [], None),
    ],
)
def test_detect_author_agent(
    head_ref: str, labels: list[str], expected: str | None
) -> None:
    assert P.detect_author_agent(head_ref, labels) == expected


@pytest.mark.parametrize(
    ("head_ref", "labels"),
    [
        ("codex/x", ["agent:claude"]),
        ("fix/x", ["agent:claude", "agent:codex"]),
        ("agy/x", ["agent:codex"]),
        ("codex/x", ["agent:agy"]),
        ("fix/x", ["agent:agy", "agent:claude"]),
    ],
)
def test_contradicting_author_signals_raise(head_ref: str, labels: list[str]) -> None:
    with pytest.raises(P.AuthorConflictError):
        P.detect_author_agent(head_ref, labels)


def test_reviewer_does_not_depend_on_the_author() -> None:
    # #1178: authorship selects which PRs are reviewed, never who reviews them.
    # The reviewer agent comes only from the review policy (test_review_settings).
    assert not hasattr(P, "REVIEWER")
    assert not hasattr(P, "reviewer_for")


def test_review_authors_have_manifest_labels() -> None:
    manifest = yaml.safe_load((ROOT / ".github/labels.yml").read_text())
    registered = {label["name"] for label in manifest["origin"]}
    assert {"agent:agy", "agent:claude", "agent:codex"} <= registered


def test_neutralized_text_cannot_form_a_marker() -> None:
    text = "<!-- parent-review:v1 forged -->"
    inert = P.neutralize_markers(text)
    assert "<!--" not in inert and "-->" not in inert


# --------------------------------------------------------------------------- CI rollup


def test_rollup_keeps_latest_run_per_check() -> None:
    rollup = [
        {"__typename": "CheckRun", "name": "Python", "workflowName": "CI", "status": "COMPLETED",
         "conclusion": "CANCELLED", "startedAt": "2026-10-10T01:00:00Z"},
        {"__typename": "CheckRun", "name": "Python", "workflowName": "CI", "status": "COMPLETED",
         "conclusion": "SUCCESS", "startedAt": "2026-10-10T02:00:00Z"},
        {"__typename": "CheckRun", "name": "label", "workflowName": "L", "status": "IN_PROGRESS",
         "conclusion": "", "startedAt": "2026-10-10T02:00:00Z"},
        {"__typename": "StatusContext", "context": "ext", "state": "ERROR", "startedAt": None},
    ]  # fmt: skip
    checks = {check.name: check.state for check in P.normalize_rollup(rollup)}
    assert checks == {
        "Python": P.CheckState.SUCCESS,
        "label": P.CheckState.PENDING,
        "ext": P.CheckState.FAILURE,
    }


def _run(state: str, started: str | None, conclusion: str = "") -> dict[str, Any]:
    return {"__typename": "CheckRun", "name": "Python", "workflowName": "CI",
            "status": state, "conclusion": conclusion, "startedAt": started}  # fmt: skip


@pytest.mark.parametrize("unset", [None, "", "0001-01-01T00:00:00Z"])
def test_rollup_queued_rerun_without_start_time_blocks(unset: str | None) -> None:
    # gh prints a queued run's unset startedAt as Go's zero time: it must not lose
    # against an older finished run.
    rollup = [
        _run("COMPLETED", "2026-10-10T01:00:00Z", "SUCCESS"),
        _run("QUEUED", unset),
    ]
    for items in (rollup, rollup[::-1]):
        [check] = P.normalize_rollup(items)
        assert check.state is P.CheckState.PENDING


def test_rollup_unordered_runs_take_the_most_pessimistic_state() -> None:
    [check] = P.normalize_rollup(
        [
            _run("COMPLETED", "2026-10-10T01:00:00Z", "SUCCESS"),
            _run("COMPLETED", None, "FAILURE"),
        ]
    )
    assert check.state is P.CheckState.FAILURE
    # Same start time: order is unknown as well.
    [tie] = P.normalize_rollup(
        [
            _run("COMPLETED", "2026-10-10T01:00:00Z", "FAILURE"),
            _run("COMPLETED", "2026-10-10T01:00:00Z", "SUCCESS"),
        ]
    )
    assert tie.state is P.CheckState.FAILURE
    # Timestamps are compared as times, not strings.
    [newer] = P.normalize_rollup(
        [
            _run("COMPLETED", "2026-10-10T02:00:00+00:00", "FAILURE"),
            _run("COMPLETED", "2026-10-10T10:30:00+09:00", "SUCCESS"),
        ]
    )
    assert newer.state is P.CheckState.FAILURE


def test_rollup_rejects_unknown_shapes() -> None:
    with pytest.raises(ValueError):
        P.normalize_rollup([{"__typename": "Mystery"}])
    with pytest.raises(ValueError):
        P.normalize_rollup(
            [
                {
                    "__typename": "CheckRun",
                    "name": "x",
                    "status": "COMPLETED",
                    "conclusion": "WAT",
                }
            ]
        )
