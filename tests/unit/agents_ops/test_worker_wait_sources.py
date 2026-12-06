"""Queue and local observations across real file renames and completion publication."""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from src.utils import training_queue

JOB = "100_1_fit.job"
LOCAL_JOB = "20261203T043136Z_0123456789ab_parity"


@pytest.fixture
def sources(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / ".agents/ops")
    )
    return importlib.import_module("parent.worker_wait_sources")


@pytest.fixture
def monitor_mod(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / ".agents/ops")
    )
    return importlib.import_module("parent.worker_monitor")


def test_queue_requeue_between_active_directory_reads(
    tmp_path: Path, sources: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    queued = tmp_path / "jobs" / JOB
    running = tmp_path / "running" / JOB
    queued.parent.mkdir()
    running.parent.mkdir()
    running.touch()
    original: Callable[[Path], bool] = training_queue.regular

    def regular(path: Path) -> bool:
        found = original(path)
        if path == queued and running.is_file():
            assert not found
            running.rename(queued)
        return found

    monkeypatch.setattr(training_queue, "regular", regular)
    assert (
        sources.queue_result(tmp_path, JOB, now=100.0, missing_completion_since={})
        is None
    )
    assert queued.is_file() and not running.exists()


@pytest.mark.parametrize("published", [True, False])
def test_queue_waits_for_bounded_completion_publication(
    tmp_path: Path, sources: Any, published: bool
) -> None:
    running = tmp_path / "running" / JOB
    terminal = tmp_path / "done" / JOB
    for directory in (running.parent, terminal.parent):
        directory.mkdir()
    running.touch()
    missing: dict[str, float] = {}
    assert (
        sources.queue_result(tmp_path, JOB, now=0.0, missing_completion_since=missing)
        is None
    )
    running.rename(terminal)
    assert (
        sources.queue_result(
            tmp_path, JOB, now=1000.0, missing_completion_since=missing
        )
        is None
    )
    assert (
        sources.queue_result(
            tmp_path, JOB, now=1059.0, missing_completion_since=missing
        )
        is None
    )
    if published:
        completion = training_queue.completion_path(tmp_path, JOB)
        completion.parent.mkdir(parents=True)
        completion.write_text(
            json.dumps(
                {
                    "version": 1,
                    "job": JOB,
                    "state": "done",
                    "time_source": "recorded",
                    "retention_started_at_ns": 100,
                    "finished_at_ns": 100,
                }
            )
        )
        result = sources.queue_result(
            tmp_path, JOB, now=1060.0, missing_completion_since=missing
        )
        assert result["state"] == "done"
    else:
        with pytest.raises(
            ValueError, match="missing training-queue completion record"
        ):
            sources.queue_result(
                tmp_path, JOB, now=1060.0, missing_completion_since=missing
            )


def test_resume_prompt_local_failure_preserves_delegated_limits(
    monitor_mod: Any,
) -> None:
    wait = {"kind": "local", "job_ids": [LOCAL_JOB]}
    observed = {
        "kind": "local",
        "jobs": [
            {
                "job_id": LOCAL_JOB,
                "state": "failed",
                "exit_code": 1,
                "log_excerpt": "parity check failed",
            }
        ],
    }
    guidance, result = monitor_mod.resume_prompt(wait, observed).rsplit("\n\n", 1)
    assert "失敗や取消があれば原因を修正して再実行する" not in guidance
    assert "再試行上限" in guidance
    assert "停止条件" in guidance
    assert "`needs_parent`" in guidance
    assert json.loads(result) == observed

    with pytest.raises(ValueError, match="unknown wait kind"):
        monitor_mod.resume_prompt({"kind": "ci"}, observed)


@pytest.mark.parametrize(
    ("resumptions", "generation", "expected_state", "expected_reason"),
    [
        ([], 1, "resuming", None),
        (["same"], 1, "needs_parent", "event_already_consumed"),
        ([f"r{i}" for i in range(10)], 1, "needs_parent", "automatic_resume_limit"),
        ([], 2, "waiting", None),
    ],
    ids=["fresh", "consumed", "legacy-limit", "old-generation"],
)
def test_monitor_accept_resumes_on_local_respecting_dedup_and_limit(
    tmp_path: Path,
    monitor_mod: Any,
    resumptions: list[str],
    generation: int,
    expected_state: str,
    expected_reason: str | None,
) -> None:
    followup_mod = importlib.import_module("parent.worker_followup")
    store = importlib.import_module("parent.state").Store(tmp_path / "state")
    wait = {"kind": "local", "job_ids": [LOCAL_JOB]}
    if resumptions == ["same"]:
        resumptions = [followup_mod.event_key(wait)]
    record = {
        "id": "chain-1",
        "delegation_id": "d" * 32,
        "owner": "claude:p",
        "generation": 1,
        "state": "waiting",
        "wait": wait,
        "resumptions": resumptions,
        "monitor_started": True,
        "run_dir": str(tmp_path / "run"),
        "phase": "implementing",
        "reason": None,
    }
    with store.locked():
        store.parents["o/r#1"] = {
            "session": "claude:p",
            "generation": generation,
            "status": "active",
            "reviews": [],
            "tasks": {
                "10": {
                    "delegation_id": "d" * 32,
                    "manual_followup": record,
                }
            },
        }
        store.save()
    monitor = monitor_mod.Monitor(store, "o/r", 1, 10, "primary", "chain-1")
    observed = {
        "kind": "local",
        "jobs": [{"job_id": LOCAL_JOB, "state": "done", "exit_code": 0}],
    }
    resumed = monitor.accept(observed, json.loads(json.dumps(record)))
    saved = store.read_data()["parents"]["o/r#1"]["tasks"]["10"]["manual_followup"]
    assert saved["state"] == expected_state
    assert saved["reason"] == expected_reason
    assert saved.get("observation") == (observed if generation == 1 else None)
    assert (resumed is not None) is (expected_state == "resuming")
