"""GPU requests must retain the common worktree queue and argument boundaries."""

from __future__ import annotations

import json
import shlex
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from src.tasks.base.visualization import inference_queue
from src.utils import training_queue
from src.utils.training_queue import RETENTION_NS


@pytest.mark.parametrize("terminal", ["done", "failed", "cancelled"])
@pytest.mark.parametrize("expired", [False, True])
@pytest.mark.parametrize("result_exists", [False, True])
@pytest.mark.parametrize(
    "job",
    ["123.job", "0-8207631999999999999_2026-10-19T00-00-00-000000000Z_2_inference.job"],
)
def test_queue_uses_shared_root_and_preserves_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    terminal: str,
    expired: bool,
    job: str,
    result_exists: bool,
) -> None:
    root = tmp_path / "main repo"
    root.mkdir()
    monkeypatch.setattr(inference_queue, "shared_repository_root", lambda: root)
    seen: list[list[str]] = []
    request = {"checkpoint": "space `literal` $(literal).ckpt", "device": "cuda"}

    def run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append(args)
        assert kwargs["env"]["TRAINING_QUEUE_DIR"] == str(root / ".training_queue")
        if args[2] == "add":
            command = shlex.split(args[3])
            assert command[1:3] == [
                "-m",
                "src.tasks.base.scripts.inference_worker",
            ]
            source = Path(command[3])
            assert json.loads(source.read_text())["request"] == request
            if result_exists:
                (source.parent / "result.bin").write_bytes(b"result")
            record = dict(
                version=1,
                job=job,
                state=terminal,
                finished_at_ns=1,
                retention_started_at_ns=1,
                time_source="recorded",
            )
            if expired:
                record["expired_at_ns"] = RETENTION_NS + 2
            completion = (
                root / ".training_queue/control/completions" / f"{job[:-4]}.json"
            )
            completion.parent.mkdir(parents=True)
            completion.write_text(json.dumps(record))
            return subprocess.CompletedProcess(args, 0, f"queued: {job}\n", "")
        return subprocess.CompletedProcess(
            args, 1, "", "worker already running (PID 1)."
        )

    monkeypatch.setattr(inference_queue.subprocess, "run", run)
    if terminal == "done" and result_exists:
        assert (
            inference_queue.run_queued_inference(
                "blcs",
                service={},
                request=request,
            )
            == b"result"
        )
    else:
        with pytest.raises(
            RuntimeError, match="history expired" if expired else terminal
        ):
            inference_queue.run_queued_inference("blcs", service={}, request=request)
    assert seen[0][-2:] == ["--resource", "all"]
    assert seen[1][2] == "start"


@pytest.mark.parametrize("phase", ["queued", "running"])
def test_request_ends_when_the_queue_cannot_finish_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    """A stopped worker or a dead job must not leave the HTTP request waiting."""
    job = "0-8207631999999999999_2026-10-19T00-00-00-000000000Z_2_inference.job"
    problem = "the queue worker is stopped"
    monkeypatch.setattr(inference_queue, "shared_repository_root", lambda: tmp_path)
    actions: list[list[str]] = []

    def run(args: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        actions.append(args[2:])
        output = f"queued: {job}\n" if args[2] == "add" else ""
        return subprocess.CompletedProcess(args, 0, output, "")

    def follow(
        queue: Path, name: str, *, poll_seconds: float
    ) -> Iterator[training_queue.JobStatus]:
        assert (queue, name) == (tmp_path / ".training_queue", job)
        yield training_queue.JobStatus(job, phase, phase, "none")
        yield training_queue.JobStatus(job, phase, phase, "none", problem)

    monkeypatch.setattr(inference_queue.subprocess, "run", run)
    monkeypatch.setattr(inference_queue, "follow_job", follow)
    with pytest.raises(RuntimeError, match=problem):
        inference_queue.run_queued_inference("blcs", service={}, request={})
    # Only a job that has not started can be withdrawn.
    assert (["cancel", job] in actions) == (phase == "queued")


def test_unknown_worker_task_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown"):
        inference_queue.execute_request(
            {"task": "unknown", "service": {}, "request": {}}
        )


def test_worker_failure_is_recorded_and_reraised(tmp_path: Path) -> None:
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"task": "unknown", "service": {}, "request": {}}))
    with pytest.raises(ValueError, match="Unknown"):
        inference_queue.process_request(request)
    assert json.loads((tmp_path / "error.json").read_text())["type"] == "ValueError"
    assert not (tmp_path / "result.bin").exists()
