"""The match queue client and private worker through the real queue runtime."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from src.tennis_scene.match_pipeline import gpu_queue, gpu_worker
from src.tennis_scene.match_pipeline.deadline import STAGE_TIMEOUT
from src.tennis_scene.match_pipeline.gpu_queue import (
    QUEUE_SCRIPT,
    GPUStage,
    GPUStageTimeout,
    MatchGPUQueue,
)
from src.tennis_scene.match_pipeline.progress import StageFailure, StageResult
from src.utils.paths import PROJECT_ROOT
from src.utils.training_queue import read_completion
from tests.support.d_capacity import PROBE_PATH
from tests.support.d_capacity import fake_d_drive as fake_d_drive
from tests.support.time_limit import time_limit

FIXTURE_ARGS = ("-m", "tests.e2e.tennis_scene.test_match_gpu_queue")


def _probe(stage: GPUStage, workspace: Path, payload: dict[str, Any]) -> StageResult:
    if payload.get("cuda"):
        import torch

        values = torch.tensor([2, 3], device="cuda")
        assert (values * 4).tolist() == [8, 12]
    if "ready" in payload:
        Path(payload["ready"]).write_text("running\n")
        Path(payload["release"]).read_text()
    if (workspace / "inject-failure").is_file():
        raise RuntimeError("fixture GPU operation failed")
    artifact = workspace / f"{stage}.txt"
    artifact.write_text("complete")
    return StageResult((artifact,))


@pytest.fixture
def queue_service(tmp_path, monkeypatch, fake_d_drive):
    queue = tmp_path / "queue"
    monkeypatch.setenv("TRAINING_QUEUE_DIR", str(queue))
    monkeypatch.setenv("TRAINING_QUEUE_LOCK_FILE", str(tmp_path / "gpu.lock"))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((PROBE_PATH, str(PROJECT_ROOT))))
    monkeypatch.setattr(gpu_queue, "GPU_WORKER_ARGS", FIXTURE_ARGS)
    monkeypatch.setattr(gpu_queue, "POLL_SECONDS", 0.05)
    ready = tmp_path / "worker-ready"
    os.mkfifo(ready)
    with (
        (tmp_path / "worker.log").open("w") as output,
        subprocess.Popen(
            ["bash", QUEUE_SCRIPT, "serve", "--idle-timeout", "60"],
            cwd=PROJECT_ROOT,
            env={**os.environ, "TRAINING_QUEUE_START_READY_FILE": str(ready)},
            stdout=output,
            stderr=subprocess.STDOUT,
        ) as worker,
    ):
        try:
            with time_limit(10):
                assert ready.read_text().strip() == str(worker.pid)
            yield queue
        finally:
            worker.terminate()
            worker.wait(timeout=20)


def _fifos(tmp_path: Path, name: str) -> dict[str, str]:
    endpoints = {key: str(tmp_path / f"{name}-{key}") for key in ("ready", "release")}
    for path in endpoints.values():
        os.mkfifo(path)
    return endpoints


def test_reconnect_to_the_same_fifo_job_and_release_before_review(
    tmp_path, monkeypatch, queue_service, capsys
):
    from src.tennis_scene.match_pipeline import __main__ as command

    blocker = _fifos(tmp_path, "ahead")
    stage_gate = _fifos(tmp_path, "stage")
    prior = (
        subprocess.run(
            [
                "bash",
                QUEUE_SCRIPT,
                "add",
                f"printf 'running\\n' > {shlex.quote(blocker['ready'])}\n"
                f"read -r release < {shlex.quote(blocker['release'])}",
                "--name",
                "prior",
                "--resource",
                "all",
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            check=True,
            text=True,
            timeout=10,
        )
        .stdout.strip()
        .removeprefix("queued: ")
    )
    client = MatchGPUQueue(tmp_path / "build", tmp_path / "dino.so", "")
    stage = GPUStage.COURT_SEEDS
    registered: list[str] = []

    def interrupt_in(location):
        def wait(_client, queue, name, job):
            assert name == stage and (queue / location / job).is_file()
            registered.append(job)
            raise KeyboardInterrupt

        return wait

    with time_limit(45):
        assert Path(blocker["ready"]).read_text() == "running\n"
        with monkeypatch.context() as patch:
            patch.setattr(MatchGPUQueue, "_wait", interrupt_in("jobs"))
            with pytest.raises(KeyboardInterrupt):
                client.run(stage, stage_gate)

        job = registered[0]
        launch = client.workspace / "gpu-queue" / stage / "launch.json"
        spoofed = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.tennis_scene.match_pipeline",
                "--gpu-stage-worker",
                str(launch),
                sha256(launch.read_bytes()).hexdigest(),
                "--compute",
            ],
            cwd=PROJECT_ROOT,
            env={
                **os.environ,
                "TENNIS_RUN_ID": job.removesuffix(".job"),
                "TENNIS_GPU_RESOURCE": "all",
            },
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert spoofed.returncode == 2
        assert "requires the shared training queue allocation" in spoofed.stderr
        Path(blocker["release"]).write_text("go\n")
        assert Path(stage_gate["ready"]).read_text() == "running\n"
        with monkeypatch.context() as patch:
            patch.setattr(MatchGPUQueue, "_wait", interrupt_in("running"))
            with pytest.raises(KeyboardInterrupt):
                client.run(stage, stage_gate)
        Path(stage_gate["release"]).write_text("go\n")
        result = client.run(stage, stage_gate)
        assert registered == [job, job]
        assert result.details["queue_job"] == job
        assert result.files[0].read_text() == "complete"
        assert read_completion(queue_service, prior)["state"] == "done"
        assert read_completion(queue_service, job)["state"] == "done"

        # The review callback pauses the match watchdog. A separate all-slot
        # job must finish while the match is in this wait, before it resumes.
        announced = []
        monkeypatch.setattr(
            command, "announce_stage", lambda name, **_: announced.append(name)
        )
        command._review_wait(True)
        other = MatchGPUQueue(tmp_path / "other", tmp_path / "dino.so", "")
        after = other.run(GPUStage.OBSERVATIONS, {})
        assert announced == ["point-outcome-review"]
        assert (
            read_completion(queue_service, after.details["queue_job"])["state"]
            == "done"
        )
        command._review_wait(False)
        assert announced == ["point-outcome-review", "analytics"]
    assert "GPU job" in capsys.readouterr().out


def test_failure_and_stage_timeout_are_reported_and_capacity_returns(
    tmp_path, monkeypatch, queue_service
):
    client = MatchGPUQueue(tmp_path / "build", tmp_path / "dino.so", "")
    client.workspace.mkdir()
    marker = client.workspace / "inject-failure"
    marker.touch()
    stage = GPUStage.OBSERVATIONS
    with time_limit(45):
        with pytest.raises(
            StageFailure,
            match="observations: RuntimeError: fixture GPU operation failed",
        ) as failed:
            client.run(stage, {})
        job = failed.value.details["queue_job"]
        assert read_completion(queue_service, job)["state"] == "failed"
        marker.unlink()
        retry = client.run(stage, {})
        assert retry.details["queue_job"] != job
        assert (
            read_completion(queue_service, retry.details["queue_job"])["state"]
            == "done"
        )

        with monkeypatch.context() as patch:
            patch.setenv(STAGE_TIMEOUT, "1")
            gate = _fifos(tmp_path, "timed-out")
            with pytest.raises(
                GPUStageTimeout, match="tracked_scenes exceeded its 1-second deadline"
            ) as timeout:
                client.run(GPUStage.TRACKED_SCENES, gate)
        assert (
            read_completion(queue_service, timeout.value.details["queue_job"])["state"]
            == "failed"
        )
        assert list((client.workspace / "timeouts").glob("*.json"))
        later = MatchGPUQueue(tmp_path / "later", tmp_path / "dino.so", "")
        assert later.run(stage, {}).files[0].read_text() == "complete"


def test_stopped_worker_retains_the_pending_match_job(tmp_path, monkeypatch):
    queue = tmp_path / "stopped"
    monkeypatch.setenv("TRAINING_QUEUE_DIR", str(queue))
    client = MatchGPUQueue(tmp_path / "build", tmp_path / "dino.so", "")
    jobs = []
    for _ in range(2):
        with pytest.raises(
            StageFailure,
            match="court_seeds: the shared training queue worker is stopped",
        ) as stopped:
            client.run(GPUStage.COURT_SEEDS, {})
        jobs.append(stopped.value.details["queue_job"])
    assert jobs[0] == jobs[1]
    assert [path.name for path in (queue / "jobs").glob("*.job")] == jobs[:1]


if __name__ == "__main__":
    raise SystemExit(
        gpu_worker.run_worker(sys.argv[1:], python_args=FIXTURE_ARGS, operation=_probe)
    )
