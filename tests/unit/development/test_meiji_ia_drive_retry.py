"""Run the record, output and final-save retry loops against a virtual outage."""

from __future__ import annotations

import importlib
import json
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

REMOTE = Path(__file__).resolve().parents[3] / ".agents/skills/tennis-meiji-ia/scripts/remote"


@dataclass
class Clock:
    seconds: float

    def monotonic(self) -> float:
        return self.seconds

    def sleep(self, seconds: float) -> None:
        self.seconds += seconds


@pytest.mark.parametrize("phase", ["monitor", "outputs", "final"])
@pytest.mark.parametrize("recovery", [620, None], ids=["recovers-before-cutoff", "unavailable-for-window"])
def test_drive_retry_takes_an_actual_attempt_at_the_cutoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str, recovery: int | None,
) -> None:
    monkeypatch.syspath_prepend(str(REMOTE))
    runtime = importlib.import_module("lsf_job")
    clock = Clock(0 if phase == "monitor" else 60)
    monkeypatch.setattr(runtime, "time", clock)
    job = runtime.Job(tmp_path, "20261201T100000Z-123a")
    job.record.mkdir(parents=True)
    job.status = {
        "state": {"monitor": "preflight", "outputs": "running", "final": "finalizing"}[phase],
        "history": [], "warnings": [], "outputs": {"drive_path": None},
    }
    attempts: list[float] = []
    published: list[dict] = []

    def transfer(snapshot: dict, *, deadline: float, **_flags: bool) -> None:
        # An expired per-attempt timeout refuses even to contact Drive.
        if deadline <= clock.monotonic():
            raise runtime.CommandFailed("deadline reached")
        if snapshot["state"] != "failed":
            attempts.append(clock.monotonic())
        if recovery is None or clock.monotonic() < recovery:
            raise runtime.CommandFailed("Drive unavailable")
        published.append(snapshot)
        job.stop_watch.set()

    job._publish = transfer
    if phase == "monitor":
        job.wake_watch = SimpleNamespace(wait=clock.sleep, clear=lambda: None)
        job._watch_record()
        if recovery is None:
            assert job.watch_failure.reason == "drive_save_failed"
        else:
            assert job.watch_failure is None
            assert job.drive_failed_since is None
    elif phase == "outputs":
        job._drive = lambda *_args: transfer(job.status, deadline=float("inf"))
        with nullcontext() if recovery else pytest.raises(runtime.JobFailure, match="drive_save_failed"):
            job._save_outputs("outputs/test/eval/sample/run")
    else:
        code = job._final_save("completed", None, 0)
        status = json.loads(job.status_path.read_text())
        if recovery is None:
            assert code == 1 and status["state"] == "failed" and status["reason"] == "drive_save_failed"
        else:
            assert code == 0 and status["state"] == "completed"
            assert published == [status]

    assert attempts == list(range(60, 661, 60))
    assert clock.monotonic() == 660
    assert len(published) == (0 if recovery is None else 1)
