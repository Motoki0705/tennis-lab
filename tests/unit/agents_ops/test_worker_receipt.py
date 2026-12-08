"""Receipt clock, assignment and termination evidence at the shared boundary."""

from __future__ import annotations

import copy
import importlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest


@dataclass
class Receipt:
    module: Any
    store: Any
    row: dict[str, Any]
    directory: Path
    record: dict[str, Any]
    now: float = 0
    intervals: list[float] = field(default_factory=list)
    output: list[dict[str, Any]] = field(default_factory=list)

    def save(self) -> None:
        self.store.write_json(
            self.store.path, {"version": 1, "parents": {"o/r#1": self.row}}
        )
        self.store.write_json(self.directory / "result.json", self.record)

    def sleep(self, seconds: float) -> None:
        self.intervals.append(seconds)
        self.now += seconds

    def receive(
        self,
        timeout: float,
        *,
        emit: Callable[[dict[str, Any]], None] | None = None,
        sleep: Callable[[float], None] | None = None,
        result_id: str | None = None,
    ) -> int:
        return int(
            self.module.receive(
                self.store,
                "o/r",
                1,
                "claude:fixture",
                emit or self.output.append,
                timeout=timeout,
                clock=lambda: self.now,
                sleep=sleep or self.sleep,
                result_id=result_id,
            )
        )


@pytest.fixture
def receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Receipt:
    module = importlib.import_module("parent.worker_receipt")
    store = importlib.import_module("parent.state").Store(tmp_path / "state")
    settings = importlib.import_module("lib.agent_settings")
    directory = store.directory / "registered"
    directory.mkdir(parents=True)
    task = {
        "delegated": True,
        "agent": "codex",
        "delegation_id": "a" * 32,
        "worktree": str(tmp_path / "worktree"),
        "branch": "codex/worker",
        "worker_runs": [
            {
                "delegation_id": "a" * 32,
                "run_dir": str(directory),
                "kind": "registered",
                "recorded_at": "2026-11-13T00:00:00+00:00",
            }
        ],
    }
    record = {
        "schema_version": 1,
        "run_id": "fixture-run",
        "run_dir": str(directory),
        "result": "completed",
        "turn_end_reason": "completed",
        "exit_code": 0,
        "task_success": None,
        "cleanup_complete": True,
        "finished_at": 100.0,
        "contract": {
            "task_id": task["delegation_id"],
            "cwd": task["worktree"],
            "branch": task["branch"],
            "mode": "write",
            "settings": settings.resolve(
                settings.DEFAULT_CONFIG, "codex", None, None, None, "write"
            ),
        },
    }
    row = {
        "session": "claude:fixture",
        "status": "active",
        "generation": 1,
        "tasks": {"10": task},
        "reviews": [],
    }
    value = Receipt(module, store, row, directory, record)
    value.save()
    (directory / "final.md").write_text(
        '報告本文。\nPARENT_RESULT {"schema_version":1,"state":"done","wait":null}'
    )

    def inspect(_runtime: Any, path: Path, *, timeout: float) -> dict[str, Any]:
        assert path == directory and 0 < timeout <= 60
        saved = json.loads((path / "result.json").read_text())
        summary = dict.fromkeys(
            ("runner_alive", "agent_alive", "agent_group_alive"), False
        )
        return {
            "record": saved,
            "summary": {**summary, **value.record.get("observed_liveness", {})},
        }

    monkeypatch.setattr(module.manual_workers.Runtime, "inspect", inspect)
    monkeypatch.setattr(module.worker_notifications, "project_display", lambda *_: None)
    return value


def test_receipt_deadline_uses_remaining_time(receipt: Receipt) -> None:
    receipt.row["tasks"].clear()
    receipt.save()
    assert receipt.receive(timeout=2.5) == 124
    assert receipt.intervals == [1.0, 1.0, 0.5]
    assert receipt.now == 2.5 and receipt.output[0]["event"] is None


def test_receipt_is_fenced_by_assignment_generation(receipt: Receipt) -> None:
    receipt.row["tasks"].clear()
    receipt.save()

    def handoff(_seconds: float) -> None:
        receipt.row["generation"] += 1
        receipt.save()

    with pytest.raises(ValueError, match="current parent assignment"):
        receipt.receive(timeout=2, sleep=handoff)
    assert receipt.output == []


@pytest.mark.parametrize("timeout", [-1, float("nan"), float("inf")])
def test_receipt_timeout_must_be_finite_and_nonnegative(
    receipt: Receipt, timeout: float
) -> None:
    with pytest.raises(ValueError, match="finite and nonnegative"):
        receipt.receive(timeout)
    assert receipt.intervals == [] and receipt.output == []


@pytest.mark.parametrize(
    "failure",
    [
        "cleanup",
        "runner_alive",
        "agent_alive",
        "agent_group_alive",
        "invocation",
        "delegation",
    ],
)
def test_unverified_registered_run_is_not_received(
    receipt: Receipt, failure: str
) -> None:
    if failure == "cleanup":
        receipt.record["cleanup_complete"] = False
    elif failure == "invocation":
        invocation = copy.deepcopy(receipt.record)
        invocation["contract"]["branch"] = "codex/another"
        receipt.store.write_json(receipt.directory / "invocation.json", invocation)
    elif failure == "delegation":
        receipt.row["tasks"]["10"]["delegation_id"] = "b" * 32
    else:
        receipt.record["observed_liveness"] = {failure: True}
    receipt.save()
    before = receipt.store.path.read_bytes()
    assert receipt.receive(timeout=0) == 124
    assert receipt.output[0]["event"] is None
    assert receipt.store.path.read_bytes() == before


def test_failed_output_leaves_the_same_result_unreceived(receipt: Receipt) -> None:
    lost_result = []

    def broken_output(value: dict[str, Any]) -> None:
        lost_result.append(value["event"]["id"])
        raise BrokenPipeError

    with pytest.raises(BrokenPipeError):
        receipt.receive(timeout=0, emit=broken_output)

    assert receipt.receive(timeout=0) == 0
    event = receipt.output[-1]["event"]
    assert [event["id"]] == lost_result
    assert receipt.output[-1]["status"] == "received"
    assert event["result"] == "done"
    assert receipt.receive(timeout=0) == 124 and receipt.output[-1]["event"] is None
    assert receipt.receive(timeout=0, result_id=event["id"]) == 0
    assert receipt.output[-1]["status"] == "already_received"
    assert receipt.output[-1]["event"] == event


def test_managed_parent_decision_outlasts_receipt_until_the_next_turn(
    receipt: Receipt,
) -> None:
    job = {
        "id": "first",
        "sequence": 1,
        "child": 10,
        "role": "implementation",
        "phase": "ended",
        "directory": str(receipt.directory),
        "delegation_id": "a" * 32,
        "worker_result": {"state": "needs_parent"},
    }
    jobs = {"first": job}
    receipt.row["dispatch"] = {"assignment_id": "assignment", "jobs": jobs}
    args = (receipt.store, receipt.row, receipt.row["session"])
    (unread,) = receipt.module.results(*args)
    assert unread.state == "needs_parent" and unread.received is False

    job["result_received"] = True
    assert receipt.module.results(*args) == []
    (pending,) = receipt.module.results(*args, include_received_decisions=True)
    assert pending.id == unread.id and pending.received is True

    jobs["resumed"] = {**job, "id": "resumed", "sequence": 2, "phase": "running"}
    assert receipt.module.results(*args, include_received_decisions=True) == []
