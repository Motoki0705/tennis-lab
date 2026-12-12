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
from time import monotonic, sleep
from typing import Any
from uuid import uuid4

from src.utils.io import json_value, write_json_atomic
from src.utils.paths import PROJECT_ROOT
from src.utils.training_queue import NEW_NAME, read_completion, regular

from .deadline import WORKER_FD, announce_stage, stage_timeout_seconds
from .progress import StageFailure, StageResult

QUEUE_SCRIPT = ".agents/skills/training-queue/scripts/training_queue.sh"
GPU_WORKER_FLAG = "--gpu-stage-worker"
GPU_WORKER_ARGS = ("-m", "src.tennis_scene.match_pipeline", GPU_WORKER_FLAG)
CALLER_CUDA_DEVICES = "TENNIS_MATCH_GPU_VISIBLE_DEVICES"
POLL_SECONDS = 1.0
HEARTBEAT_SECONDS = 60
PUBLICATION_GRACE_SECONDS = 10
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")


class GPUStage(StrEnum):
    COURT_SEEDS = "court_seeds"
    OBSERVATIONS = "observations"
    TRACKED_SCENES = "tracked_scenes"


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


def job_state(queue: Path, job: str) -> dict[str, str]:
    return _job_record(queue, job, "state")


def _job_record(queue: Path, job: str, suffix: str) -> dict[str, str]:
    path = queue / "state" / f"{job.removesuffix('.job')}.{suffix}"
    try:
        return (
            dict(line.split("=", 1) for line in path.read_text().splitlines())
            if regular(path)
            else {}
        )
    except FileNotFoundError:
        return {}


def _owner_alive(queue: Path, job: str) -> bool:
    owner = _job_record(queue, job, "owner")
    if not owner:
        return False
    pid, started = owner.get("pid", ""), owner.get("start_time", "")
    if (
        owner.get("job") != job
        or not re.fullmatch(r"[1-9][0-9]*", pid)
        or not re.fullmatch(r"[0-9]+", started)
    ):
        raise ValueError(f"invalid ownership record for GPU queue job {job}")
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return fields[19] == started and fields[0] not in {"Z", "X"}


def _workload_gone(state: dict[str, str]) -> bool:
    pgid = state.get("pgid", "")
    if re.fullmatch(r"[1-9][0-9]*", pgid):
        try:
            os.killpg(int(pgid), 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
    return False


def _worker_problem(queue: Path, *, queued: bool) -> str | None:
    try:
        pid = int((queue / "worker.pid").read_text())
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ValueError):
        state = "Z"
    if state in {"Z", "X", "T", "t"}:
        return "the shared training queue worker is stopped"
    if queued and (queue / "stop").exists():
        return "the shared training queue worker is stopping admission"
    return None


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


def execution_path(launch: Path, request: dict[str, Any]) -> Path:
    return launch.with_name(f"{request['attempt']}.execution.json")


def _previous_boot(execution: Path, job: str) -> bool:
    if not regular(execution):
        return False
    started = json.loads(execution.read_bytes())
    if started["job"] != job:
        raise ValueError(f"GPU execution record belongs to a different queue job: {job}")
    recorded_boot: str = started["boot_id"]
    return recorded_boot != BOOT_ID.read_text().strip()


def _result(path: Path, job: str) -> dict[str, Any]:
    if not regular(path):
        return {}
    result: dict[str, Any] = json.loads(path.read_bytes())
    if result["job"] != job:
        raise ValueError("GPU stage result belongs to a different queue job")
    return result


def _exit_code(log: Path) -> str | None:
    if not regular(log):
        return None
    with log.open("rb") as stream:
        stream.seek(max(0, stream.seek(0, os.SEEK_END) - 4096))
        codes = re.findall(rb"^exit_code=(\d+)$", stream.read(), re.M)
    return codes[-1].decode() if codes else None


@dataclass(frozen=True)
class MatchGPUQueue:
    workspace: Path
    extension: Path | None
    cuda_devices: str | None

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
            job = self._enqueue(queue, launch, request)
            outcome = self._wait(queue, stage, job, execution_path(launch, request))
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
        receipt = _result(result_path(launch, request), job)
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
        code = _exit_code(log)
        reason = (
            "queue job lost its owner and workload"
            if outcome == "abandoned"
            else receipt.get("reason") or f"queue job {outcome}"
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
        variables = {}
        if self.extension is not None:
            variables["TENNIS_LAB_DINO_EXTENSION"] = str(self.extension)
        if self.cuda_devices is not None:
            variables["CUDA_VISIBLE_DEVICES"] = self.cuda_devices
        return {
            "stage": stage.value,
            "queue": str(queue),
            "attempt": uuid4().hex,
            "python": sys.executable,
            "variables": variables,
            "attribution": _attribution(),
            "deadline_seconds": stage_timeout_seconds(),
            "payload": payload,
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

    def _wait(self, queue: Path, stage: GPUStage, job: str, execution: Path) -> str:
        previous, reported_at = "", 0.0
        missing_since: float | None = None
        unowned_since: float | None = None
        while True:
            if completion := read_completion(queue, job):
                return str(completion["state"])
            queued = (queue / "jobs" / job).is_file()
            running = (queue / "running" / job).is_file()
            state = job_state(queue, job)
            now = monotonic()
            if queued or running:
                missing_since = None
            elif missing_since is None:
                missing_since = now
            problem = _worker_problem(queue, queued=queued)
            if running and _previous_boot(execution, job):
                # An admitted job is never launched again from running/ by the queue.
                completion = read_completion(queue, job)
                return str(completion["state"]) if completion else "abandoned"
            if running and not _owner_alive(queue, job):
                if unowned_since is None:
                    unowned_since = now
                if now - unowned_since >= PUBLICATION_GRACE_SECONDS:
                    if completion := read_completion(queue, job):
                        return str(completion["state"])
                    if _workload_gone(state):
                        return "abandoned"
                    problem = (
                        "the GPU job has no verified owner and its workload "
                        "has not been proven stopped"
                    )
            else:
                unowned_since = None
            if (
                missing_since is not None
                and now - missing_since >= PUBLICATION_GRACE_SECONDS
            ):
                problem = "the queue has no active job or verified completion record"
            if problem:
                # A worker can exit immediately after writing the terminal record.
                if completion := read_completion(queue, job):
                    return str(completion["state"])
                raise StageFailure(
                    f"{stage}: {problem}; rerun to reattach to {job}",
                    {"queue_job": job},
                )
            status = state.get(
                "state", "queued" if queued else "publishing queue state"
            )
            wait = state.get("wait", "FIFO" if queued else "none")
            message = f"{stage}: GPU job {job} {status} (wait={wait})"
            if message != previous or now - reported_at >= HEARTBEAT_SECONDS:
                print(message, flush=True)
                previous, reported_at = message, now
            sleep(POLL_SECONDS)
