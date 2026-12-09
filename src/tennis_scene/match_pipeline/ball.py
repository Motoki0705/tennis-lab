"""Register the synchronized views with the existing Codex ball annotator."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, cast

from src.tasks.annotation.benchmark.blank import BlankRunMeasurements
from src.tasks.annotation.configuration import LocalVideoConfiguration, NewBudget
from src.tasks.annotation.contracts import (
    LocalVideoInput,
    StageCost,
    WorkerRuntimeSettings,
)
from src.tasks.annotation.scene_workflow import (
    SceneAnnotationRequest,
    SceneAnnotationWorkflow,
)
from src.tasks.ball_detection.annotation.video import VideoAnnotationInput
from src.tasks.ball_detection.annotation.video.agent.contracts import DEFAULT_POLICY
from src.tasks.base.annotation.artifacts import read_document
from src.tasks.base.annotation.media import probe_video
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import ExecutionPlan, ResourceBudget, StageCapacity
from src.tasks.base.annotation.worker_decision import WorkerDecision
from src.tennis_scene.ball_positions import export_video_ball_positions
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.provenance.artifacts import document_digest

from .progress import StageResult

_MIB = 1024**2
_GIB = 1024**3


def video_inputs(source: ClipSource, match_id: str) -> tuple[LocalVideoInput, ...]:
    inputs = []
    for video in source.videos:
        timeline = probe_video(video.path)
        if (
            len(timeline.pts) != source.num_frames
            or (timeline.width, timeline.height) != source.size
            or abs(float(timeline.rate) - source.fps) > 1e-5
        ):
            raise ValueError(
                f"{source.clip_id}/{video.camera_id}: annotation input grid changed"
            )
        inputs.append(
            LocalVideoInput(
                path=str(video.path),
                annotation=VideoAnnotationInput.model_validate(
                    {
                        "source": {
                            "recording_id": match_id,
                            "camera_id": video.camera_id,
                            "file_name": video.path.name,
                            "media_sha256": video.sha256,
                            "size_bytes": video.path.stat().st_size,
                            "width": video.width,
                            "height": video.height,
                            "frame_count": source.num_frames,
                            "time_base": str(timeline.time_base),
                            "nominal_fps": str(timeline.rate),
                        },
                        "target": {
                            "target_semantics": "active_ball",
                            "track_id": "play-ball",
                        },
                        "frame_range": {"start": 0, "stop": source.num_frames},
                        "frames": tuple(
                            {"frame_index": index, "pts": pts}
                            for index, pts in enumerate(timeline.pts)
                        ),
                    }
                ),
            )
        )
    return tuple(inputs)


def annotate_ball(
    output: MatchLayout,
    source: ClipSource,
    *,
    worker: WorkerDecision,
    binary: str,
    scope_id: str,
    code: tuple[str, str],
    additional_storage_bytes: int,
) -> StageResult:
    layout = AnnotationLayout.production()
    layout.root.mkdir(parents=True, exist_ok=True)
    codex_home = (
        Path(os.environ.get("CODEX_HOME", "~/.codex")).expanduser().resolve(strict=True)
    )
    roots = tuple(map(str, dict.fromkeys((layout.repository, layout.root, codex_home))))
    scope = NewBudget(
        scope_id=scope_id,
        roots=roots,
        previously_allocated_bytes=0,
        previously_used_gpu_seconds=0,
        max_pending_per_stage=2,
    )
    campaign_id = f"match-ball-{document_digest((scope_id, source.clip_id))[:20]}"
    budget = ResourceBudget(
        codex_workers=2,
        additional_storage_bytes=additional_storage_bytes,
        minimum_free_bytes=20 * _GIB,
        total_pss_bytes=6 * _GIB,
        gpu_seconds=None,
        stages=(
            StageCapacity(
                stage="review", kind="codex", parallel=2, threads_per_process=1
            ),
            StageCapacity(
                stage="render", kind="cpu", parallel=2, threads_per_process=1
            ),
        ),
    )
    runtime = WorkerRuntimeSettings(
        codex_binary=binary,
        codex_home=str(codex_home),
        costs=(
            StageCost(
                stage="review",
                pss_bytes=_GIB,
                storage_bytes=128 * _MIB,
                timeout_seconds=5400,
                gpu_seconds=0,
            ),
            StageCost(
                stage="render",
                pss_bytes=_GIB,
                storage_bytes=8 * _MIB,
                timeout_seconds=120,
                gpu_seconds=0,
            ),
        ),
    )
    config = LocalVideoConfiguration(
        campaign=ExecutionPlan(
            campaign_id=campaign_id,
            phase="production",
            annotation_root=str(layout.root),
            code_commit=code[0],
            code_diff_digest=code[1],
            agent_model=cast(Literal["gpt-6.1-sol"], worker.agent_model),
            agent_effort=worker.agent_effort,
            resources=budget,
        ),
        videos=video_inputs(source, output.match_id),
        publish_dataset=False,
        budget=scope,
        runtime=runtime,
    )
    workflow = SceneAnnotationWorkflow(
        layout,
        SceneAnnotationRequest(
            configuration=config, policy=DEFAULT_POLICY, publication=None
        ),
    )
    completed = workflow.annotate()
    revisions, expected = workflow.inputs(completed)
    measurements = read_document(layout, completed.measurements, BlankRunMeasurements)
    path = export_video_ball_positions(
        output,
        output.clip_name(source.clip_id),
        revisions,
        created_by=worker.agent_model,
        expected_inputs=expected,
    )
    details = {
        "model": worker.agent_model,
        "effort": worker.agent_effort,
        "cameras": {
            row.camera_id: {
                "seconds": row.usage.elapsed_worker_seconds,
                "usage": row.usage.totals,
                "attempts": row.usage.attempts,
                "image_requests": row.image_requests,
            }
            for row in measurements.results
        },
    }
    return StageResult((path,), details)
