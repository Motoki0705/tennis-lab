"""GPU stages of the match build as child processes of one GPU job."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.tennis_scene.match_pipeline import gpu_job, gpu_worker
from src.tennis_scene.match_pipeline.deadline import STAGE_TIMEOUT
from src.tennis_scene.match_pipeline.gpu_job import MatchGPUJob
from src.tennis_scene.match_pipeline.gpu_queue import GPUStage, GPUStageTimeout
from src.tennis_scene.match_pipeline.progress import StageFailure, StageResult

FIXTURE_ARGS = ("-m", "tests.integration.tennis_scene.test_match_gpu_job")


def _probe(stage: GPUStage, workspace: Path, payload: dict[str, Any]) -> StageResult:
    if payload.get("fail"):
        raise RuntimeError("fixture GPU operation failed")
    if payload.get("vanish"):
        os._exit(9)
    if payload.get("child"):
        # A helper that a stage forgot to end, and that would keep GPU memory.
        child = subprocess.Popen(["sleep", "300"])
        (workspace / "child.pid").write_text(str(child.pid))
    if payload.get("hang"):
        time.sleep(300)
    if payload.get("divided"):
        lengths = [clip["inputs"]["record"]["num_frames"] for clip in payload["clips"]]
        share = workspace / f"{sum(lengths)} frames.txt"
        share.write_text(os.environ["OPENBLAS_NUM_THREADS"])
        return StageResult((share,))
    artifact = workspace / f"{stage}.txt"
    artifact.write_text(os.environ.get("CUDA_VISIBLE_DEVICES", "unset"))
    return StageResult((artifact,), {"clips": payload["clips"]})


@pytest.fixture
def job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MatchGPUJob:
    monkeypatch.setattr(gpu_job, "GPU_WORKER_ARGS", FIXTURE_ARGS)
    monkeypatch.setenv("TENNIS_MEIJI_IA_RUN_ID", "run-a")
    monkeypatch.setenv("LSB_JOBID", "4900")
    monkeypatch.setenv("LSB_QUEUE", "gpu")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # as the CPU stages set it
    return MatchGPUJob(tmp_path, None, "0")


def _ended(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except FileNotFoundError:
        return True


def test_a_stage_runs_on_the_gpu_of_the_job_and_leaves_no_process(
    job: MatchGPUJob, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = job.run(GPUStage.COURT_SEEDS, {"clips": 3, "child": True})
    assert result.details == {"clips": 3, "gpu_job": "run-a"}
    assert result.files[0].read_text() == "0"
    pid = int((job.workspace / "child.pid").read_text())
    for _ in range(100):
        if _ended(pid):
            break
        time.sleep(0.05)
    assert _ended(pid)
    # A later job repeats a stage without looking for the earlier process.
    monkeypatch.setenv("TENNIS_MEIJI_IA_RUN_ID", "run-b")
    assert job.run(GPUStage.COURT_SEEDS, {"clips": 4}).details["clips"] == 4


def test_the_processes_of_a_stage_divide_its_clips_as_in_the_queue(
    job: MatchGPUJob,
) -> None:
    clips = [{"inputs": {"record": {"num_frames": n}}} for n in (100, 900, 300)]
    result = replace(job, processes=2).run(
        GPUStage.OBSERVATIONS, {"clips": clips, "divided": True}
    )
    assert {path.stem: path.read_text() for path in result.files} == {
        "900 frames": "1",
        "400 frames": "1",
    }


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        ({"fail": True}, r"RuntimeError: fixture GPU operation failed \(exit 1\)"),
        ({"vanish": True}, r"ended without a result \(exit 9\)"),
    ],
)
def test_a_failed_stage_names_its_reason(
    job: MatchGPUJob, payload: dict[str, Any], reason: str
) -> None:
    with pytest.raises(StageFailure, match=reason) as failure:
        job.run(GPUStage.OBSERVATIONS, payload)
    assert failure.value.details == {"gpu_job": "run-a"}


def test_a_stage_past_its_deadline_is_stopped_and_recorded(
    job: MatchGPUJob, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(STAGE_TIMEOUT, "2")
    with pytest.raises(GPUStageTimeout, match="exceeded its 2-second deadline"):
        job.run(GPUStage.TRACKED_SCENES, {"hang": True})
    assert list((job.workspace / "timeouts").glob("*.json"))


@pytest.mark.parametrize(
    ("variable", "value"),
    [("TENNIS_MEIJI_IA_RUN_ID", ""), ("LSB_JOBID", ""), ("LSB_QUEUE", "cpu")],
)
def test_outside_a_gpu_job_nothing_starts(
    job: MatchGPUJob,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    variable: str,
    value: str,
) -> None:
    # The stage workers import this file, so they do not load the whole command.
    from src.tennis_scene.match_pipeline import __main__ as command

    monkeypatch.setenv(variable, value)
    with pytest.raises(ValueError, match="on the gpu queue"):
        job.run(GPUStage.COURT_SEEDS, {"clips": 3})
    assert not list(job.workspace.iterdir())
    with pytest.raises(SystemExit):
        command.main(
            ["match_001", "--output", "out", "--players-per-side", "2"]
            + ["--gpu-stages", "job"]
        )
    assert "on the gpu queue" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("mode", "processes", "refused"),
    [("Exclusive_Process", 3, True), ("Exclusive_Process", 1, False)]
    + [("Default", 3, False)],
)
def test_several_processes_need_a_job_that_shares_its_gpu(
    job: MatchGPUJob,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
    processes: int,
    refused: bool,
) -> None:
    from src.tennis_scene.match_pipeline import __main__ as command

    tool = job.workspace / "bin/nvidia-smi"
    tool.parent.mkdir()
    tool.write_text(f"#!/bin/sh\necho {mode}\n")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tool.parent}:{os.environ['PATH']}")
    with pytest.raises(SystemExit):
        # The last option is refused by the next check.
        command.main(
            ["match_001", "--output", "out", "--players-per-side", "2"]
            + ["--gpu-stages", "job", "--gpu-processes", str(processes)]
            + ["--accept-observations", "record.json"]
        )
    message = capsys.readouterr().err
    assert ("--gpu-mode shared" in message) == refused
    assert ("--accept-observations requires" in message) != refused


if __name__ == "__main__":
    raise SystemExit(
        gpu_worker.run_worker(
            sys.argv[1:], python_args=FIXTURE_ARGS, operation=_probe
        )
    )
