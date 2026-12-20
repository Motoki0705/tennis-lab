from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    read_document,
    write_document,
)
from src.tasks.base.annotation.collection.contracts import (
    AcquisitionReceipt,
    PreparationConfig,
    SelectionReceipt,
    SourceCandidate,
    TimeWindow,
)
from src.tasks.base.annotation.collection.service import (
    Collection,
)
from src.tasks.base.annotation.contracts import (
    ArtifactRef,
)
from src.tasks.base.annotation.media import encode_video
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import CampaignPlan


@pytest.fixture
def layout(tmp_path: Path) -> AnnotationLayout:
    result = AnnotationLayout.testing(tmp_path / "annotation")
    result.path("campaigns", "inputs").mkdir(parents=True)
    return result


def plan_for(
    layout: AnnotationLayout,
    name: str = "campaign-a",
    *,
    lead: int = 2,
    jpeg: bool = False,
    videos_per_channel: int = 2,
) -> CampaignPlan:
    policy = layout.path("campaigns", "inputs", "policy.txt")
    policy.parent.mkdir(parents=True, exist_ok=True)
    policy.write_text("fixture selection evidence")
    reference = annotation_reference(layout, policy)
    preparation = write_document(
        layout,
        layout.path("campaigns", "inputs", f"prepare-{lead}.json"),
        PreparationConfig(
            format_selector="bestvideo",
            crf=None if jpeg else 25,
            preset=None if jpeg else "ultrafast",
            retained_media="jpeg_q90" if jpeg else "video",
            source_retention="delete_after_verified_frames" if jpeg else "keep",
            minimum_clip_frames=32,
            maximum_unprepared_sources=lead,
        ),
    )
    plan: CampaignPlan = CampaignPlan.model_validate_json(
        json.dumps(
            {
                "campaign_id": name,
                "phase": "preview",
                "annotation_root": str(layout.root),
                "counts": {
                    "channels": 2,
                    "videos_per_channel": videos_per_channel,
                    "max_clips_per_video": 2,
                },
                "selection": reference.model_dump(),
                "preparation": preparation.model_dump(),
                "code_commit": "a" * 40,
                "code_diff_digest": "b" * 64,
                "agent_model": "gpt-6.1-sol",
                "agent_effort": "max",
                "resources": {
                    "codex_workers": 2,
                    "additional_storage_bytes": 30 * 1024**3,
                    "minimum_free_bytes": 30 * 1024**3,
                    "total_pss_bytes": 22 * 1024**3,
                    "gpu_seconds": 43200,
                    "stages": [
                        {
                            "stage": "review",
                            "kind": "codex",
                            "parallel": 2,
                            "threads_per_process": 1,
                        }
                    ],
                },
                "tasks": [
                    {
                        "task": task,
                        "model": {
                            "task": task,
                            "version": "v1",
                            "training_weights": reference.model_dump(),
                            "inference_weights": reference.model_dump(),
                            "configuration": reference.model_dump(),
                        },
                        "inference": reference.model_dump(),
                        "review": None,
                        "learning": None,
                        "products": [
                            {
                                "product": task,
                                "dataset_task": task,
                                "dataset_version": "v2",
                                "component": "frames",
                                "base_snapshot": None,
                                "generation_policy": reference.model_dump(),
                            }
                        ],
                    }
                    for task in (("ball",) if jpeg else ("ball", "player"))
                ],
            }
        )
    )
    return plan


def candidate(
    layout: AnnotationLayout,
    plan: CampaignPlan,
    video: str,
    channel: str = "channel-a",
    *,
    media: ArtifactRef | None = None,
) -> SourceCandidate:
    if media is None:
        path = layout.path("campaigns", "inputs", video + ".mp4")
        seed = sum(map(ord, video))
        frames = (
            av.VideoFrame.from_ndarray(
                np.full((32, 64, 3), (seed + index) % 256, np.uint8),
                format="rgb24",
            )
            for index in range(320)
        )
        encode_video(
            path,
            width=64,
            height=32,
            time_base=Fraction(1, 1000),
            rate=Fraction(10),
            frames=((frame, index * 100, 100) for index, frame in enumerate(frames)),
            crf=25,
            preset="ultrafast",
        )
        media = annotation_reference(layout, path)
    return SourceCandidate(
        provider="local",
        channel_id=channel,
        video_id=video,
        title=video,
        origin_url=f"local:{video}",
        selection_reason="test selection",
        evidence=plan.selection,
        local_media=media,
    )


def select(
    collection: Collection,
    source: SourceCandidate,
    *,
    windows: tuple[TimeWindow, ...] | None = None,
) -> ArtifactRef:
    acquired = read_document(
        collection.layout, collection.acquire(source.source_id), AcquisitionReceipt
    )
    if windows is None:
        windows = (
            TimeWindow(start=0.0, stop=15.0, target_start=1.0, target_stop=14.0),
            TimeWindow(start=16.0, stop=31.0, target_start=17.0, target_stop=30.0),
        )
    decision = SelectionReceipt(
        source_id=source.source_id,
        source_digest=acquired.source.media.digest,
        policy=collection.plan.selection,
        evidence=collection.plan.selection,
        requested_maximum=2,
        windows=windows,
        shortage_reason="not enough play" if len(windows) < 2 else None,
    )
    ref = write_document(
        collection.layout,
        collection.layout.path(
            "campaigns",
            collection.plan.campaign_id,
            source.source_id + ".selection.json",
        ),
        decision,
    )
    collection.select(ref)
    return ref
