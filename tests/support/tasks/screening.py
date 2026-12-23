from __future__ import annotations

import json
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from src.tasks.annotation.contracts import (
    Runtime,
    StageCost,
)
from src.tasks.annotation.controller import Controller
from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    read_document,
    write_asset,
    write_document,
)
from src.tasks.base.annotation.collection.contracts import (
    PreparationConfig,
    SourceCandidate,
)
from src.tasks.base.annotation.collection.service import Collection
from src.tasks.base.annotation.contracts import ArtifactRef
from src.tasks.base.annotation.execution.contracts import (
    QueueConfiguration,
)
from src.tasks.base.annotation.media import encode_video
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import CampaignPlan, file_digest, save_plan
from src.tasks.base.annotation.resources import (
    BudgetLimits,
    ResourceManager,
)
from src.tasks.base.annotation.screening.contracts import (
    ClipDecision,
    Interval,
    PresentedImages,
    PreviewReceipt,
    ScreeningPolicy,
    ScreeningRequest,
    SourceDecision,
)
from src.tasks.base.annotation.screening.service import (
    Screening,
    attempt_directory,
    request_preview,
)


@dataclass
class Example:
    layout: AnnotationLayout
    screening: Screening
    source: SourceCandidate
    request_ref: ArtifactRef
    request: ScreeningRequest
    detail_ref: ArtifactRef
    detail: PreviewReceipt

    def decision(self, *, empty: bool = False) -> SourceDecision:
        return SourceDecision(
            source_sha256=self.request.source.media.digest,
            requested_maximum=2,
            status="insufficient",
            match_type="singles",
            surface="fixture",
            setting="fixture",
            camera="fixture",
            clips=()
            if empty
            else (
                ClipDecision(
                    start=0.0,
                    stop=15.0,
                    normal_speed=True,
                    in_play=(Interval(start=2.0, stop=12.0),),
                    reason="test fixture, not a real judgment",
                    evidence_images=tuple(
                        page.image.path for page in self.detail.pages
                    ),
                ),
            ),
            rejected=(),
            notes="only one fixture window qualifies" if not empty else "no play",
        )

    def finish(
        self,
        *,
        decision: SourceDecision | None = None,
        shown: tuple[ArtifactRef, ...] | None = None,
        name: str = "normal",
    ) -> ArtifactRef:
        decision = self.decision() if decision is None else decision
        directory = attempt_directory(self.layout, self.request)
        result = write_document(
            self.layout, directory / "work" / f"{name}.json", decision
        )
        overview = read_document(self.layout, self.request.overview, PreviewReceipt)
        shown = (
            tuple(
                page.image
                for preview in (overview, self.detail)
                for page in preview.pages
            )
            if shown is None
            else shown
        )
        events = write_asset(
            self.layout,
            self.layout.path("campaigns", "fixture", f"{name}.events.txt"),
            b"SYNTHETIC TEST PRESENTATION EVENTS: no real model was used\n",
        )
        presentation = write_document(
            self.layout,
            self.layout.path("campaigns", "fixture", f"{name}.presentation.json"),
            PresentedImages(
                request_digest=self.request_ref.digest, events=events, images=shown
            ),
        )
        return self.screening.finalize(
            self.request_ref, result, presentation, (self.detail_ref,)
        )


def controller_for(example: Example) -> Controller:
    return create_controller(example.layout, example.screening.plan)


def create_controller(layout: AnnotationLayout, plan: CampaignPlan) -> Controller:
    resources = ResourceManager.create(
        layout,
        scope_id="preview",
        limits=BudgetLimits.from_budget(plan.resources),
        roots=(layout.repository,),
        previously_allocated_bytes=0,
        previously_used_gpu_seconds=0,
        max_pending_per_stage=10,
    )
    script = layout.repository / "queue.sh"
    script.write_text("# synthetic queue --idempotency-key\n")
    return Controller(
        layout,
        Runtime(
            plan=annotation_reference(layout, save_plan(layout, plan)),
            scope=resources.reference,
            queue=QueueConfiguration(
                script=str(script),
                script_digest=file_digest(script),
                directory=str(layout.repository / ".training_queue"),
                session="fixture",
                issue=1088,
            ),
            codex_binary="codex",
            codex_home=str(layout.path("cache", "codex")),
            costs=tuple(
                StageCost(
                    stage=stage.stage,
                    pss_bytes=256 * 1024**2,
                    storage_bytes=10 * 1024**2,
                    timeout_seconds=20.0 if stage.kind == "gpu" else 120,
                    gpu_seconds=30.0 if stage.kind == "gpu" else 0.0,
                )
                for stage in plan.resources.stages
            ),
        ),
    )


def setup(
    tmp_path: Path,
    seconds: int = 32,
    *,
    fps: int | Fraction = 10,
    frame_count: int | None = None,
    timestamps_ms: tuple[int, ...] | None = None,
    jpeg: bool = False,
    acquire: bool = True,
    videos_per_channel: int = 1,
    maximum_unprepared_sources: int = 1,
) -> tuple[AnnotationLayout, Screening, SourceCandidate]:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    inputs = layout.path("campaigns", "inputs")
    policy = write_document(layout, inputs / "policy.json", ScreeningPolicy())
    prep = write_document(
        layout,
        inputs / "preparation.json",
        PreparationConfig(
            format_selector="bestvideo",
            crf=None if jpeg else 25,
            preset=None if jpeg else "ultrafast",
            retained_media="jpeg_q90" if jpeg else "video",
            source_retention="delete_after_verified_frames" if jpeg else "keep",
            excluded_source_retention="delete_after_verified_exclusion"
            if jpeg
            else "keep",
            minimum_clip_frames=32,
            maximum_unprepared_sources=maximum_unprepared_sources,
        ),
    )
    reference = policy.model_dump(mode="json")
    plan = CampaignPlan.model_validate_json(
        json.dumps(
            {
                "campaign_id": "fixture",
                "phase": "preview",
                "annotation_root": str(layout.root),
                "counts": {
                    "channels": 1,
                    "videos_per_channel": videos_per_channel,
                    "max_clips_per_video": 2,
                },
                "selection": reference,
                "preparation": prep.model_dump(),
                "code_commit": "a" * 40,
                "code_diff_digest": "b" * 64,
                "agent_model": "gpt-6.1-sol",
                "agent_effort": "max",
                "resources": {
                    "codex_workers": 1,
                    "additional_storage_bytes": 30 * 1024**3,
                    "minimum_free_bytes": 1,
                    "total_pss_bytes": 22 * 1024**3,
                    "gpu_seconds": 43200,
                    "stages": [
                        {
                            "stage": "screen",
                            "kind": "codex",
                            "parallel": 1,
                            "threads_per_process": 1,
                        },
                        {
                            "stage": "render",
                            "kind": "cpu",
                            "parallel": 1,
                            "threads_per_process": 1,
                        },
                        {
                            "stage": "history",
                            "kind": "io",
                            "parallel": 1,
                            "threads_per_process": 1,
                        },
                        {
                            "stage": "prepare",
                            "kind": "cpu",
                            "parallel": 1,
                            "threads_per_process": 1,
                        },
                        {
                            "stage": "acquire",
                            "kind": "io",
                            "parallel": 1,
                            "threads_per_process": 1,
                        },
                        {
                            "stage": "infer_ball",
                            "kind": "gpu",
                            "parallel": 1,
                            "threads_per_process": 1,
                        },
                    ],
                },
                "tasks": [
                    {
                        "task": "ball",
                        "model": {
                            "task": "ball",
                            "version": "fixture",
                            "training_weights": reference,
                            "inference_weights": reference,
                            "configuration": reference,
                        },
                        "inference": reference,
                        "review": None,
                        "learning": None,
                        "products": [
                            {
                                "product": "ball",
                                "dataset_task": "ball_detection",
                                "component": "frames",
                                "base_snapshot": None,
                                "generation_policy": reference,
                            }
                        ],
                    }
                ],
            }
        )
    )
    media_path = inputs / "video.mp4"
    if timestamps_ms is None:
        time_base = 1 / Fraction(fps)
        timestamps = tuple(
            range(math.ceil(seconds * fps) if frame_count is None else frame_count)
        )
        end_pts = len(timestamps)
    else:
        time_base = Fraction(1, 1000)
        timestamps = timestamps_ms
        end_pts = seconds * 1000
    encode_video(
        media_path,
        width=64,
        height=32,
        time_base=time_base,
        rate=Fraction(fps),
        frames=(
            (
                av.VideoFrame.from_ndarray(
                    np.full((32, 64, 3), i % 255, np.uint8), format="rgb24"
                ),
                timestamp,
                following - timestamp,
            )
            for i, (timestamp, following) in enumerate(
                zip(
                    timestamps,
                    (*timestamps[1:], end_pts),
                    strict=True,
                )
            )
        ),
        crf=25,
        preset="ultrafast",
    )
    source = SourceCandidate(
        provider="local",
        channel_id="fixture",
        video_id="fixture",
        title="fixture",
        origin_url="local:fixture",
        selection_reason="synthetic fixture",
        evidence=policy,
        local_media=annotation_reference(layout, media_path),
    )
    collection = Collection(layout, plan)
    collection.register([source])
    if acquire:
        collection.acquire(source.source_id)
    return layout, Screening(collection), source


@pytest.fixture
def example(tmp_path: Path) -> Example:
    layout, screening, source = setup(tmp_path)
    return make_example(layout, screening, source)


def make_example(
    layout: AnnotationLayout, screening: Screening, source: SourceCandidate
) -> Example:
    ref = screening.request(
        screening.prepare(source.source_id),
        layout.path(
            "campaigns",
            screening.plan.campaign_id,
            "workers",
            source.source_id,
            "attempt-1",
        ),
    )
    request = read_document(layout, ref, ScreeningRequest)
    detail = request_preview(layout, request, start=0.0, stop=15.0, step=0.5)
    return Example(
        layout,
        screening,
        source,
        ref,
        request,
        detail,
        read_document(layout, detail, PreviewReceipt),
    )
