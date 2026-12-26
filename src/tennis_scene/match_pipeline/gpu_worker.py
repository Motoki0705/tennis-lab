"""Private entry point for one GPU stage of the training queue or of a GPU job."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
from collections.abc import Callable, Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.utils.io import write_json_atomic
from src.utils.processes import ProcessDied, call_in_processes
from src.utils.training_queue import NEW_NAME, regular, state_values

from .deadline import record_timeout
from .gpu_job import allocated_job
from .gpu_queue import GPU_WORKER_ARGS, GPUStage, attempt_key, result_path
from .progress import StageResult


def _require_allocation(request: dict[str, Any]) -> str:
    if "gpu_job" in request:
        owner: str = allocated_job()
        if owner != request["gpu_job"]:
            raise ValueError("GPU stage was requested by a different GPU job")
        return owner
    queue, attempt = Path(request["queue"]), request["attempt"]
    job = os.environ.get("TENNIS_RUN_ID", "") + ".job"
    if not NEW_NAME.fullmatch(job) or not re.fullmatch(r"[0-9a-f]{32}", attempt):
        raise ValueError("GPU stage requires the shared training queue allocation")
    registration = (
        queue
        / "control"
        / "registrations"
        / (sha256(attempt_key(attempt).encode()).hexdigest() + ".receipt")
    )
    state = state_values(queue, job)
    if (
        not regular(registration)
        or registration.read_text().split()[1:] != [job]
        or not regular(queue / "running" / job)
        or os.environ.get("TENNIS_GPU_RESOURCE") != "all"
        or (state.get("resource"), state.get("state"), state.get("pgid"))
        != ("all", "running", str(os.getpgrp()))
        or os.getsid(0) != os.getpgrp()
    ):
        raise ValueError("GPU stage requires the shared training queue allocation")
    return job


Operation = Callable[[GPUStage, Path, dict[str, Any]], StageResult]


class StageError(RuntimeError):
    """Why a stage failed, in words. Not every exception reaches another process."""


def execute_stage(
    stage: GPUStage, workspace: Path, payload: dict[str, Any]
) -> StageResult:
    # This import and all model loads occur only after validating the GPU allocation.
    from omegaconf import OmegaConf

    from src.tasks.base.annotation.reproducibility import checkout_identity
    from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
    from src.tennis_scene.match_layout import MatchLayout
    from src.tennis_scene.multiview_scene.configuration import MultiviewSceneConfig
    from src.tennis_scene.pipeline.imports.external_ball_geometry import (
        read_prepared_geometry,
    )
    from src.tennis_scene.pipeline.orchestration.clip_inputs import PreparedDatasetClip
    from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef
    from src.tennis_scene.pipeline.storage.codec import restore_type
    from src.utils.paths import PROJECT_ROOT

    from . import geometry, reconstruction

    if list(checkout_identity(PROJECT_ROOT)) != payload["code"]:
        raise ValueError(
            "the match build checkout changed while the GPU stage was queued"
        )
    match = MatchLayout(workspace / "working" / payload["match_id"])
    clips = restore_type(payload["clips"], tuple[PreparedDatasetClip, ...])
    code = payload["implementation"]
    if stage is GPUStage.TRACKED_SCENES:
        body = MultiviewSceneConfig.from_batch_yaml(payload["config"])
        prepared = {
            clip.inputs.record.clip_name: read_prepared_geometry(
                clip, ArtifactRef(**payload["geometry"][clip.inputs.record.clip_name])
            )
            for clip in clips
        }
        result: StageResult = reconstruction.build_tracked_scenes(
            match,
            clips,
            body,
            workspace / "tracked",
            prepared,
            code,
            payload["players_per_side"],
            payload["max_working_bytes"],
        )
        return result
    cfg = OmegaConf.create(payload["config"])
    runtime = PipelineRuntimeConfig.from_config(
        cfg, bind_inputs=False, bind_ball_detection=False
    )
    if stage is GPUStage.COURT_SEEDS:
        result = geometry.seed_courts(match, clips, runtime, workspace / "court", code)
    else:
        court, runtime = geometry.bind_court(match, runtime, payload["court_pins"])
        result = geometry.observe(clips, runtime, court, code)
    return result


def divide_clips(
    clips: Sequence[dict[str, Any]], shares: int
) -> list[list[dict[str, Any]]]:
    """Give each process about as many frames as the others, in the order of the match."""
    lengths = [clip["inputs"]["record"]["num_frames"] for clip in clips]
    frames = [0] * min(shares, len(clips))
    members: list[list[int]] = [[] for _ in frames]
    for clip in sorted(range(len(clips)), key=lambda index: -lengths[index]):
        share = frames.index(min(frames))
        frames[share] += lengths[clip]
        members[share].append(clip)
    return [[clips[index] for index in sorted(share)] for share in members]


def _compute(
    operation: Operation, stage: GPUStage, workspace: Path, payload: dict[str, Any]
) -> StageResult:
    try:
        return operation(stage, workspace, payload)
    except Exception as error:
        raise StageError(f"{type(error).__name__}: {error}") from error


def compute_stage(
    operation: Operation,
    stage: GPUStage,
    workspace: Path,
    payload: dict[str, Any],
    processes: int,
) -> StageResult:
    """Compute the stage. Several processes divide the clips and share the GPU.

    A single process leaves the GPU idle for more than half of the time, because it
    hands over the work in many small pieces.
    """
    if processes == 1:
        return _compute(operation, stage, workspace, payload)
    shares = divide_clips(payload["clips"], processes)
    try:
        results = call_in_processes(
            _compute,
            [
                (operation, stage, workspace, {**payload, "clips": clips})
                for clips in shares
            ],
        )
    except ProcessDied as error:
        advice = (
            ". The PC probably ran out of memory: "
            f"rerun with --gpu-processes below {len(shares)}"
        )
        killed = error.exit_code == -signal.SIGKILL
        raise StageError(f"{error}{advice if killed else ''}") from error
    return StageResult(tuple(path for result in results for path in result.files))


def run_worker(
    args: Sequence[str],
    *,
    python_args: Sequence[str] = GPU_WORKER_ARGS,
    operation: Operation = execute_stage,
) -> int:
    compute = len(args) == 3 and args[2] == "--compute"
    if len(args) != 2 and not compute:
        print("GPU stage worker requires a launch path and SHA-256", file=sys.stderr)
        return 2
    launch, digest = Path(args[0]), args[1]
    try:
        contents = launch.read_bytes()
        if sha256(contents).hexdigest() != digest:
            raise ValueError("GPU stage request changed since queue registration")
        request = json.loads(contents)
        stage = GPUStage(request["stage"])
        job = _require_allocation(request)
    except (OSError, ValueError, KeyError) as error:
        print(error, file=sys.stderr, flush=True)
        return 2
    workspace = launch.parents[2]
    receipt = result_path(launch, request)
    if compute:
        try:
            result = compute_stage(
                operation, stage, workspace, request["payload"], request["processes"]
            )
            write_json_atomic(
                receipt, {"job": job, "status": "complete", **vars(result)}
            )
        except Exception as error:
            named = isinstance(error, StageError)
            reason = str(error) if named else f"{type(error).__name__}: {error}"
            write_json_atomic(
                receipt, {"job": job, "status": "failed", "reason": reason}
            )
            print(f"{stage}: {reason}", file=sys.stderr, flush=True)
            return 1
        return 0

    # The subprocess stays in the process group of this worker, including on timeout.
    # The queue or the GPU job ends that group before it reports the stage.
    limit = request["deadline_seconds"]
    try:
        code = subprocess.run(
            [sys.executable, *python_args, str(launch), digest, "--compute"],
            timeout=limit,
            check=False,
        ).returncode
        return code if code >= 0 else 128 - code
    except subprocess.TimeoutExpired:
        reason = record_timeout(stage, workspace, limit)
        write_json_atomic(
            receipt, {"job": job, "status": "timed_out", "reason": reason}
        )
        return 124
