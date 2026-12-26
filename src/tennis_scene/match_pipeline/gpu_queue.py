"""Submit and follow the match build's GPU stages in the shared training queue."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

from src.utils.io import json_value, write_json_atomic
from src.utils.paths import PROJECT_ROOT
from src.utils.training_queue import NEW_NAME, JobStatus, follow_job, regular

from .deadline import WORKER_FD, announce_stage, stage_timeout_seconds
from .progress import StageFailure, StageResult

QUEUE_SCRIPT = ".agents/skills/training-queue/scripts/training_queue.sh"
GPU_WORKER_FLAG = "--gpu-stage-worker"
GPU_WORKER_ARGS = ("-m", "src.tennis_scene.match_pipeline", GPU_WORKER_FLAG)
CALLER_CUDA_DEVICES = "TENNIS_MATCH_GPU_VISIBLE_DEVICES"
POLL_SECONDS = 1.0
HEARTBEAT_SECONDS = 60
PUBLICATION_GRACE_SECONDS = 10


class GPUStage(StrEnum):
    COURT_SEEDS = "court_seeds"
    OBSERVATIONS = "observations"
    TRACKED_SCENES = "tracked_scenes"


# The clips of these stages do not see each other. The court needs all of them at once.
DIVIDED_STAGES = frozenset({GPUStage.OBSERVATIONS, GPUStage.TRACKED_SCENES})


class GPUStageTimeout(StageFailure):
    """The queued workload ran past its stage deadline."""


def queue_directory() -> Path:
    if directory := os.environ.get("TRAINING_QUEUE_DIR"):
        return Path(directory).expanduser().resolve()
    common = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=PROJECT_ROOT,
        text=True,
    ).strip()
    return Path(common).parent / ".training_queue"


def _attribution() -> list[str]:
    options: list[str] = []
    for provider, variable in (
        ("codex", "CODEX_THREAD_ID"),
        ("claude", "CLAUDE_CODE_SESSION_ID"),
    ):
        if session := os.environ.get(variable):
            options.extend(("--provider", provider, "--session", session))
            break
    if issue := os.environ.get("TENNIS_MATCH_QUEUE_ISSUE"):
        if not re.fullmatch(r"[1-9][0-9]*", issue):
            raise ValueError("TENNIS_MATCH_QUEUE_ISSUE must be a positive issue number")
        options.extend(("--issue", issue))
    return options


def attempt_key(attempt: str) -> str:
    return f"match-gpu:{attempt}"


def result_path(launch: Path, request: dict[str, Any]) -> Path:
    return launch.with_name(f"{request['attempt']}.result.json")


def read_result(path: Path, job: str) -> dict[str, Any]:
    if not regular(path):
        return {}
    result: dict[str, Any] = json.loads(path.read_bytes())
    if result["job"] != job:
        raise ValueError("GPU stage result belongs to a different job")
    return result


@dataclass(frozen=True)
class GPUStages:
    """What every GPU stage gets, in the training queue and inside a GPU job."""

    workspace: Path
    extension: Path | None
    cuda_devices: str | None
    processes: int = 1

    def processes_of(self, stage: GPUStage) -> int:
        return self.processes if stage in DIVIDED_STAGES else 1

    def request(self, stage: GPUStage, payload: dict[str, Any]) -> dict[str, Any]:
        """A new attempt at the stage, for its worker."""
        # The solver of the body placement needs very many products of short vectors.
        # OpenBLAS would divide each one among all cores and wait for the slowest.
        variables = {"OPENBLAS_NUM_THREADS": "1"}
        if self.extension is not None:
            variables["TENNIS_LAB_DINO_EXTENSION"] = str(self.extension)
        if self.cuda_devices is not None:
            variables["CUDA_VISIBLE_DEVICES"] = self.cuda_devices
        return {
            "stage": stage.value,
            "attempt": uuid4().hex,
            "variables": variables,
            "deadline_seconds": stage_timeout_seconds(),
            "processes": self.processes_of(stage),
            "payload": payload,
        }


class MatchGPUQueue(GPUStages):
    def run(self, stage: GPUStage, payload: dict[str, Any]) -> StageResult:
        """Keep the attempt and FIFO position when the invoking process exits."""
        try:
            return self._run(stage, json_value(payload))
        except StageFailure:
            raise
        except Exception as error:
            raise StageFailure(f"{stage}: {error}", {}) from error

    def _run(self, stage: GPUStage, payload: dict[str, Any]) -> StageResult:
        queue = queue_directory()
        launch = self.workspace / "gpu-queue" / stage / "launch.json"
        request = json.loads(launch.read_bytes()) if regular(launch) else None
        if request is not None and (request["queue"], request["payload"]) != (
            str(queue),
            payload,
        ):
            raise ValueError(
                "the persisted GPU stage inputs or queue directory changed"
            )
        announce_stage(stage, self.workspace, timeout_factor=None)
        for can_recover in (True, False):
            if request is None or regular(
                launch.with_name(f"{request['attempt']}.failed")
            ):
                request = self._new_request(stage, queue, payload)
                write_json_atomic(launch, request)
            elif request["processes"] != self.processes_of(stage):
                print(
                    f"{stage}: the job of the earlier run goes on, with "
                    f"--gpu-processes {request['processes']}",
                    flush=True,
                )
            job = self._enqueue(queue, launch, request)
            status = self._wait(queue, stage, job)
            outcome = "abandoned" if status.lost else status.phase
            if outcome != "abandoned" or not can_recover:
                break
            write_json_atomic(
                launch.with_name(f"{request['attempt']}.failed"),
                {"queue_job": job, "reason": "abandoned"},
            )
            print(
                f"{stage}: GPU job {job} lost its owner and workload; registering a new attempt",
                flush=True,
            )
        assert request is not None
        # Checksum verification and progress publication run after GPU teardown.
        announce_stage(stage, self.workspace)
        receipt = read_result(result_path(launch, request), job)
        details = {"queue_job": job}
        if outcome == "done" and receipt.get("status") == "complete":
            return StageResult(
                tuple(Path(path) for path in receipt["files"]),
                {**receipt["details"], **details},
            )
        if outcome == "done":
            raise StageFailure(
                f"{stage}: queue job {job} completed without a stage result", details
            )

        log = queue / "logs" / f"{job.removesuffix('.job')}.log"
        ended = (status.completion or {}).get("outcome", {})
        code = ended.get("exit_code")
        reason = (
            "queue job lost its owner and workload"
            if outcome == "abandoned"
            else receipt.get("reason") or ended.get("reason") or f"queue job {outcome}"
        )
        suffix = f" (exit {code})" if code is not None else ""
        # Keep the queue's own history and record the failed attempt locally.
        write_json_atomic(launch.with_name(f"{request['attempt']}.failed"), details)
        failure = (
            GPUStageTimeout if receipt.get("status") == "timed_out" else StageFailure
        )
        raise failure(
            f"{stage}: {reason}{suffix}; queue job {job}, log: {log}", details
        )

    def _new_request(
        self, stage: GPUStage, queue: Path, payload: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            **self.request(stage, payload),
            "queue": str(queue),
            "python": sys.executable,
            "attribution": _attribution(),
        }

    def _enqueue(self, queue: Path, launch: Path, request: dict[str, Any]) -> str:
        command = shlex.join(
            [
                "exec",
                "env",
                "-u",
                WORKER_FD,
                *(
                    f"{key}={value}"
                    for key, value in sorted(request["variables"].items())
                ),
                request["python"],
                *GPU_WORKER_ARGS,
                str(launch),
                sha256(launch.read_bytes()).hexdigest(),
            ]
        )
        result = subprocess.run(
            [
                "bash",
                QUEUE_SCRIPT,
                "add",
                command,
                "--name",
                f"match-gpu-{request['stage']}",
                "--resource",
                "all",
                "--idempotency-key",
                attempt_key(request["attempt"]),
                *request["attribution"],
            ],
            cwd=PROJECT_ROOT,
            env={**os.environ, "TRAINING_QUEUE_DIR": str(queue)},
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if result.returncode:
            raise RuntimeError(
                f"training queue registration failed: {result.stderr.strip()}"
            )
        job = result.stdout.strip().removeprefix("queued: ")
        if not NEW_NAME.fullmatch(job):
            raise ValueError("training queue did not return a valid job ID")
        return job

    def _wait(self, queue: Path, stage: GPUStage, job: str) -> JobStatus:
        """Follow ``job`` until it has ended or has lost its owner and workload."""
        previous, reported_at = "", 0.0
        for status in follow_job(
            queue,
            job,
            poll_seconds=POLL_SECONDS,
            grace_seconds=PUBLICATION_GRACE_SECONDS,
        ):
            if status.completion is not None or status.lost:
                return status
            if status.problem is not None:
                raise StageFailure(
                    f"{stage}: {status.problem}; rerun to reattach to {job}",
                    {"queue_job": job},
                )
            message = f"{stage}: GPU job {job} {status.state} (wait={status.wait})"
            now = monotonic()
            if message != previous or now - reported_at >= HEARTBEAT_SECONDS:
                print(message, flush=True)
                previous, reported_at = message, now
        raise AssertionError("a job is followed until its completion")
