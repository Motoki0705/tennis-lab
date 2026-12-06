"""State contracts for manual worker follow-ups."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def followup(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / ".agents/ops"))
    return importlib.import_module("parent.worker_followup")


def test_capacity_refusal_returns_only_the_reserved_resume(
    followup: Any, tmp_path: Path
) -> None:
    row = {"session": "claude:p", "generation": 1, "status": "active"}
    old_wait = {"kind": "queue", "job_ids": ["12_34_sample.job"]}
    consumed = followup.event_key(old_wait)
    legacy = {"id": "old", "delegation_id": "d", "resumptions": [consumed]}
    task: dict[str, Any] = {"delegation_id": "d", "manual_followup": legacy}
    current = tmp_path / "manual"
    followup.reserve(row, task, current, None, "implementing")
    record = task["manual_followup"]

    new_wait = {"kind": "local", "job_ids": ["20261203T000000Z_0123456789ab_local"]}
    record.update(state="resuming", wait=new_wait, monitor_started=True)
    refused = tmp_path / "automatic"
    followup.reserve(row, task, refused, record["id"], "implementing")
    assert followup.public_view(record)["auto_resumes"] == 1

    followup.reject_reserved_launch(
        record, refused, current, automatic=True, reason="capacity_blocked"
    )
    assert record["run_dir"] == str(current)
    assert record["run_dirs"] == [str(current)]
    assert record["wait"] == new_wait
    assert record["resumptions"] == legacy["resumptions"] == [consumed]
    view = followup.public_view(record)
    assert (view["state"], view["reason"], view["auto_resumes"]) == (
        "needs_parent",
        "capacity_blocked",
        0,
    )


@pytest.mark.parametrize(
    ("assignment_change", "started"),
    [
        ({"dispatch": {"id": "dispatch"}}, True),
        ({"session": "claude:successor"}, True),
        ({"generation": 2}, True),
        ({}, False),
    ],
    ids=["autonomous", "other-session", "old-generation", "unstarted"],
)
def test_terminal_notice_requires_the_current_manual_owner_and_a_run(
    followup: Any, assignment_change: dict[str, Any], started: bool
) -> None:
    row = {"session": "claude:p", "generation": 1, "status": "active", **assignment_change}
    record = {
        "id": "manual",
        "delegation_id": "d",
        "owner": "claude:p",
        "generation": 1,
        "state": "runtime_failed" if started else "error",
        "reason": "worker_runtime_failed" if started else "rejected_before_start",
        "monitor_started": False,
        "wait": None,
        "run_dir": "/runs/manual" if started else None,
    }

    assert followup.terminal_notice(row, record, 10, "primary") is None
    assert "worker_result_notifications" not in row
