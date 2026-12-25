"""Run the match build's GPU stages inside a GPU job that already owns the device."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from contextlib import suppress
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.utils.io import json_value, write_json_atomic

from .deadline import WORKER_FD, announce_stage
from .gpu_queue import (
    GPU_WORKER_ARGS,
    GPUStage,
    GPUStages,
    GPUStageTimeout,
    read_result,
    result_path,
)
from .progress import StageFailure, StageResult


def allocated_job() -> str:
    """The run that owns the GPU of the shared A100 server, or an error outside one."""
    run = os.environ.get("TENNIS_MEIJI_IA_RUN_ID", "")
    if (
        not run
        or not os.environ.get("LSB_JOBID")
        or os.environ.get("LSB_QUEUE") != "gpu"
    ):
        raise ValueError(
            "--gpu-stages job needs a run of scripts/meiji_ia.py on the gpu queue. "
            "Everywhere else the GPU stages go through the training queue"
        )
    return run


def require_shared_gpu(processes: int) -> None:
    """Refuse several GPU processes in a job whose GPU accepts only one, as by default."""
    if processes == 1:
        return
    query = ["nvidia-smi", "--query-gpu=compute_mode", "--format=csv,noheader"]
    answer = subprocess.run(query, capture_output=True, check=True, text=True)
    if answer.stdout.strip() == "Exclusive_Process":
        raise ValueError(
            "The GPU of this job accepts a single process. Submit the job with "
            f"--gpu-mode shared for the {processes} of --gpu-processes"
        )


class MatchGPUJob(GPUStages):
    def run(self, stage: GPUStage, payload: dict[str, Any]) -> StageResult:
        """Run one stage as a child process. Its output goes to the log of the job."""
        job = allocated_job()
        details = {"gpu_job": job}
        launch = self.workspace / "gpu-job" / stage / "launch.json"
        request = {**self.request(stage, json_value(payload)), "gpu_job": job}
        write_json_atomic(launch, request)
        environment = {
            key: value
            for key, value in os.environ.items()
            if key not in (WORKER_FD, "CUDA_VISIBLE_DEVICES")
        }
        # The worker keeps the deadline of the stage and records when it is exceeded.
        announce_stage(stage, self.workspace, timeout_factor=None)
        print(f"{stage}: running in GPU job {job}", flush=True)
        # A group of its own, but the session of this build: the supervisor of the
        # build still finds it, and nothing of a stage outlives the stage.
        with subprocess.Popen(
            [
                sys.executable,
                *GPU_WORKER_ARGS,
                str(launch),
                sha256(launch.read_bytes()).hexdigest(),
            ],
            env=environment | request["variables"],
            process_group=0,
        ) as worker:
            try:
                code = worker.wait()
            finally:
                with suppress(ProcessLookupError):
                    os.killpg(worker.pid, signal.SIGKILL)
        announce_stage(stage, self.workspace)
        receipt = read_result(result_path(launch, request), job)
        if code == 0 and receipt.get("status") == "complete":
            return StageResult(
                tuple(Path(path) for path in receipt["files"]),
                {**receipt["details"], **details},
            )
        reason = receipt.get("reason") or "the GPU stage ended without a result"
        timed_out = receipt.get("status") == "timed_out"
        failure = GPUStageTimeout if timed_out else StageFailure
        raise failure(f"{stage}: {reason} (exit {code})", details)

