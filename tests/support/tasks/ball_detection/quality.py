from __future__ import annotations

from pathlib import Path

from src.tasks.ball_detection.visualization.inference.service import (
    DetectionService,
)
from tests.support.tasks.ball_detection.web import (
    SourceFrame,
    ball,
    frame,
    write_web_clip,
)


def quality_service(tmp_path: Path) -> DetectionService:
    directory = tmp_path / "data/ball_detection/web"
    write_web_clip(directory, "chat_annotation/video__clip", [
        frame(0, ball()),
        frame(1, ball("occlusion_estimated")),
        frame(2, ball("occlusion_estimated")),
        frame(3, ball("unresolved", None)),
        frame(4, ball("out_of_frame", None)),
        frame(5),
        frame(6, annotated=False),
        frame(7, ball(), ball("unresolved", None, "b002")),
        frame(8, ball(), ball(track="b002")),
        SourceFrame(9, True, False, True, "unlabeled", (ball(),)),
    ])
    write_web_clip(directory, "chat_annotation/video-test__clip", [
        frame(0, ball("out_of_frame", None)), frame(1),
    ], split="test")
    return DetectionService(tmp_path, data_root=tmp_path / "data")
