"""The drawn boxes go through the pose stage and come back as a fills file."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from src.tasks.mono_scene_fm.multiview import fill_boxes
from src.tasks.mono_scene_fm.multiview.fill_poses import Estimate, read
from src.tasks.mono_scene_fm.multiview.filling import DrawnFiles
from src.tasks.mono_scene_fm.multiview.people import Videos
from src.tasks.mono_scene_fm.multiview.pose_scores import VITPOSE_H
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonPoseFeaturesOutput,
    require_alignment,
)
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.utils.io import save_json

CROP = "2" * 64
MODEL = VITPOSE_H, CROP
FRAMES = 20
VIDEOS = tuple(
    SourceVideo(f"cam{v}", Path(f"cam{v}.mp4"), "0" * 64, FRAMES, 59.94, 1920, 1080)
    for v in range(3)
)


def skeleton(view: int, frame: int, box: np.ndarray) -> np.ndarray:
    """Names its view, frame and box, so that a mixed-up row shows."""
    points: np.ndarray = np.full((17, 3), 0.9, np.float32)
    points[:4, 0], points[4, :2] = box, (view, frame)
    return points


def estimator(model: str = VITPOSE_H, off: float = 0) -> Estimate:
    def estimate(
        video: SourceVideo, detections: PersonDetectionOutput
    ) -> PersonPoseFeaturesOutput:
        rows = require_alignment(video, detections)
        frames: np.ndarray = np.repeat(
            np.arange(FRAMES), np.diff(detections.frame_offsets)
        )
        points = [
            skeleton(int(video.camera_id[-1]), t, box)
            for t, box in zip(frames, detections.boxes_xyxy, strict=True)
        ]
        return PersonPoseFeaturesOutput(
            video.camera_id,
            detections.frame_offsets,
            rows,
            np.stack(points) + np.float32(off),
            model,
            CROP,
        )

    return estimate


@pytest.fixture
def boxes(tmp_path: Path) -> Path:
    """Five boxes of two views in no order of time, and two known detections."""
    view, frame = np.array([1, 1, 2, 1, 2]), np.array([7, 3, 9, 3, 0])
    box: np.ndarray = np.arange(20, dtype=np.float32).reshape(5, 4)
    known_view, known_frame = np.array([0, 1]), np.array([4, 3])
    known_box = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], np.float32)
    directory = tmp_path / "boxes"
    directory.mkdir()
    np.savez(
        directory / "a.npz",
        player=np.array([0, 0, 1, 1, 1]),
        view=view,
        frame=frame,
        boxes=box,
        reference_views=np.ones((5, 3), bool),
        reference_frames=np.zeros((5, 2), np.int64),
        known_view=known_view,
        known_frame=known_frame,
        known_boxes=known_box,
        known_keypoints=np.stack(
            [
                skeleton(v, t, b)
                for v, t, b in zip(known_view, known_frame, known_box, strict=True)
            ]
        ),
    )
    record: dict[str, Any] = dict(
        version=fill_boxes.VERSION,
        videos_sha256="v",
        model_identity=VITPOSE_H,
        preprocessing_identity=CROP,
        left_right_rule={},
        box_rule={},
        code_sha256=[],
        clips=[dict(clip="a", sha256=file_sha256(directory / "a.npz"))],
    )
    save_json(record, directory / "manifest.json")
    return directory


def videos(digest: str = "v") -> Videos:
    source = ClipSource("a", VIDEOS)
    return cast(
        Videos,
        SimpleNamespace(
            sha256=digest, verify=lambda names: None, source=lambda n: source
        ),
    )


def test_every_box_gets_its_own_skeleton(boxes: Path, tmp_path: Path) -> None:
    read(videos(), boxes, tmp_path / "drawn", estimator(), MODEL)
    files = DrawnFiles(tmp_path / "drawn")
    drawn = files.read("a")
    assert files.model_identity == VITPOSE_H and len(drawn.view) == 5
    for v, t, box, points in zip(
        drawn.view, drawn.frame, drawn.boxes, drawn.keypoints, strict=True
    ):
        assert np.array_equal(points, skeleton(v, t, box))
    assert files.made["boxes"]["sha256"] == file_sha256(boxes / "manifest.json")
    assert files.made["pose"]["reproduced"] == dict(
        median_px=0, p99_px=0, score_p99=0, rows=2
    )


@pytest.mark.parametrize(
    ("digest", "estimate", "message"),
    [
        ("other", estimator(), "same videos"),
        (
            "v",
            estimator(model="1" * 64),
            f"a: another pose model: model {VITPOSE_H} of .* here {'1' * 64}",
        ),
        ("v", estimator(off=0.1), "not reproduced"),
    ],
)
def test_nothing_is_written_by_another_model_or_for_other_videos(
    boxes: Path, tmp_path: Path, digest: str, estimate: Estimate, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        read(videos(digest), boxes, tmp_path / "drawn", estimate, MODEL)
    assert not (tmp_path / "drawn").exists()
