from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from src.tasks.ball_detection.data.datasets.contracts import BallObservation as Ball
from src.tasks.ball_detection.data.datasets.contracts import WebClip, clip_paths
from src.tasks.ball_detection.data.datasets.contracts import (
    WebFrame as BallFrameAnnotation,
)
from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.data.datasets.writer import dataset_writer
from src.tasks.ball_detection.visualization.presentation.annotation_correction_inputs import (
    Candidate,
    load_comparison,
)
from src.tasks.base.annotation.media import encode_video, probe_video
from src.utils.checksum import dual_sha256 as sha256_file
from src.utils.paths import PROJECT_ROOT


def _peak(x: float, y: float, score: float = 0.9) -> Candidate:
    return Candidate(center_px=[x, y], score=score)


def _ball(
    center: list[float] | None, *, status: str = "visible", track_id: str = "ball"
) -> Ball:
    kind = {
        "visible": "observed",
        "occluded": "unresolved" if center is None else "occlusion_estimated",
    }.get(status, status)
    result: Ball = Ball.model_validate(
        dict(
            track_id=track_id,
            kind=kind,
            xy_native=center,
            xy_image=None if center is None else [v / 2 for v in center],
            occluded=status == "occluded",
            reported_visibility=status,
            confidence=None,
            support_frames=[0, 2] if status == "interpolated" else None,
        )
    )

    return result


def _frame(*balls: Ball, reviewed: bool = True, index: int = 0) -> BallFrameAnnotation:
    return BallFrameAnnotation(
        frame_index=index,
        pts=index,
        source_frame_index=None,
        source_pts=None,
        is_target=True,
        reviewed=reviewed,
        balls=tuple(balls),
        break_before=False,
        notes="",
    )


@dataclass(frozen=True)
class Inputs:
    root: Path
    campaign: Path
    video: Path
    manifest_path: Path
    annotation_path: Path
    cache_path: Path


def _save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def inputs(tmp_path: Path) -> Inputs:
    root, campaign = tmp_path / "annotations", tmp_path / "campaign"
    video = root / "videos/source/testclip.mp4"
    video.parent.mkdir(parents=True)
    frames = [
        av.VideoFrame.from_ndarray(
            np.full((90, 160, 3), (30 + i * 10, 60, 90), dtype=np.uint8), format="rgb24"
        )
        for i in range(8)
    ]
    encode_video(
        video,
        width=160,
        height=90,
        time_base=Fraction(1, 1000),
        rate=Fraction(10),
        frames=((frame, i * 100, 100) for i, frame in enumerate(frames)),
        crf=17,
        preset="fast",
    )
    timeline = probe_video(video)
    annotation_frames = [
        _frame(_ball([30, 30]), index=0),
        _frame(_ball([30, 30]), index=1),
        _frame(_ball([90, 60]), index=2),
        _frame(_ball([50, 30], status="occluded"), index=3),
        _frame(index=4),
        _frame(index=5),
        _frame(_ball([30, 30]), reviewed=False, index=6),
        _frame(_ball(None, status="out_of_frame"), index=7),
    ]
    dataset = root / "web"
    clip_id = "chat_annotation/video__testclip"
    shard, index_path = clip_paths(clip_id)
    meta = WebClip(
        dataset="web",
        clip_id=clip_id,
        recording_id="video",
        frame_count=8,
        native_size=(160, 90),
        image_size=(80, 45),
        fps=str(timeline.rate),
        time_base=str(timeline.time_base),
        shard=shard,
        image_index=index_path,
        annotation="annotations/video__testclip.jsonl",
        annotation_sha256="a" * 64,
        media_sha256=sha256_file(video),
        title="fixture",
        annotation_status="partial",
        annotation_issues=("One unreviewed frame",),
        source_time_base=None,
        source_media_sha256=None,
    )
    with dataset_writer(dataset, "web") as writer:
        writer.encode_clip(
            meta,
            (
                (
                    r.model_copy(update={"pts": timeline.pts[i]}),
                    np.full((45, 80, 3), i * 10, np.uint8),
                )
                for i, r in enumerate(annotation_frames)
            ),
        )
        writer.publish([(meta, "train")])
    peaks = [
        [_peak(30, 30)],
        [_peak(10, 10), _peak(30, 30, 0.5)],
        [_peak(10, 10)],
        [],
        [_peak(10, 10)],
        [],
        [_peak(10, 10)],
        [],
    ]
    cache = {
        "schema": "campaign_ball_candidates.v1",
        "proposals_only": True,
        "identity": {
            "video_sha256": meta.media_sha256,
            "checkpoint_sha256": "b" * 64,
            "threshold": 0.05,
            "max_peaks": 3,
        },
        "frames": {
            str(i): {"candidates": [p.model_dump() for p in ps]}
            for i, ps in enumerate(peaks)
        },
    }
    result = Inputs(
        dataset,
        campaign,
        video,
        dataset / "clips.jsonl",
        dataset / meta.annotation,
        campaign / "cache/cands_ball/video__testclip.json",
    )
    _save(result.cache_path, cache)
    return result


def _comparison(inputs: Inputs):
    return load_comparison(
        BallDataset(inputs.root, "web"), inputs.campaign, "video__testclip", radius_px=8
    )


def _config(
    inputs: Inputs, *, mode: str = "rank", overrides: Sequence[str] = ()
) -> DictConfig:
    with initialize_config_dir(
        version_base="1.3",
        config_dir=str(PROJECT_ROOT / "src/tasks/ball_detection/configs"),
    ):
        return compose(
            config_name="visualize_annotation_correction",
            overrides=[
                f"paths.data_root={inputs.root.parent}",
                f"paths.campaign_dir={inputs.campaign}",
                f"paths.output_root={inputs.root.parent / 'runs'}",
                f"mode={mode}",
                "clip_id=null",
                "frames.range=null",
                "dataset_dir=web",
                *overrides,
            ],
        )
