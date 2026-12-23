"""Two tracked players, one of whom no camera sees in frame 1."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.multiview_pose.schema import FramePoseCandidates, RowRejection
from src.tennis_scene.multiview_tracking.schema import PoseTracks, TrackingConfig
from src.tennis_scene.multiview_tracking.tracking import track
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonPoseFeaturesOutput,
)
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.utils.geometry.triangulation import PointRejection


def two_players_with_a_gap() -> tuple[
    ClipSource,
    PoseTracks,
    FramePoseCandidates,
    tuple[PersonDetectionOutput, ...],
    tuple[PersonPoseFeaturesOutput, ...],
]:
    camera_ids = ("cam2", "cam0", "cam1")
    source = ClipSource(
        "test/clip0",
        tuple(
            SourceVideo(c, Path(f"{c}.mp4"), "a" * 64, 6, 30.0, 100, 100)
            for c in camera_ids
        ),
    )
    timeline = [(f, p) for f in range(6) for p in range(2) if (f, p) != (1, 0)]
    measurements: NDArray[np.float32] = np.zeros(
        (len(timeline), 17, 3), dtype=np.float32
    )
    valid: NDArray[np.bool_] = np.zeros((len(timeline), 17), dtype=bool)
    valid[:, [5, 6, 11, 12]] = True
    rows = np.array(
        [
            [2 * f + p, 2 * f + p if p == 1 else -1, 2 * f + p if p == 0 else -1]
            for f, p in timeline
        ],
        dtype=np.int64,
    )
    for i, (_, p) in enumerate(timeline):
        y = 5 if p else -4
        measurements[i, [5, 6, 11, 12]] = [
            [-0.2, y, 1.5],
            [0.2, y, 1.5],
            [-0.15, y, 1.0],
            [0.15, y, 1.0],
        ]
    support = (rows >= 0)[..., None] & valid[:, None]
    detector_offsets = np.arange(0, 13, 2)
    codes = []
    for values in rows.T:
        c: NDArray[np.uint8] = np.full(
            12, RowRejection.INSUFFICIENT_VIEWS, dtype=np.uint8
        )
        c[values[values >= 0]] = RowRejection.ASSIGNED
        codes.append(c)
    candidates = FramePoseCandidates(
        camera_ids=camera_ids,
        frame_offsets=np.array([0, 2, 3, 5, 7, 9, 11]),
        source_rows=rows,
        positions_m=measurements,
        joint_valid=valid,
        joint_rejection_codes=np.where(
            valid, PointRejection.VALID, PointRejection.INSUFFICIENT_VIEWS
        ).astype(np.uint8),
        inlier_mask=support,
        reprojection_px=np.zeros_like(support, dtype=np.float32),
        reprojection_valid=support,
        scores=np.ones(11, np.float32),
        ambiguous=np.zeros(11, bool),
        competing_assignment=np.zeros(11, bool),
        relative_score_gap=np.zeros(11, np.float32),
        detection_offsets=(detector_offsets,) * 3,
        row_rejection_codes=tuple(codes),
    )
    tracks = track(candidates, fps=source.fps, config=TrackingConfig(1))
    detection_rows = np.arange(12)
    boxes = np.array(
        [[10 + 3 * row, 20, 22 + 3 * row, 50] for row in range(12)], np.float32
    )
    detections = tuple(
        PersonDetectionOutput(
            c, detector_offsets, boxes, np.ones(12, np.float32), detection_rows
        )
        for c in camera_ids
    )
    poses = tuple(
        PersonPoseFeaturesOutput(
            c,
            detector_offsets,
            detection_rows,
            np.array(
                [[[5 + 12 * view + 5 * row, 60, 0.9]] * 17 for row in range(12)],
                np.float32,
            ),
            "a" * 64,
            "b" * 64,
        )
        for view, c in enumerate(camera_ids)
    )
    return source, tracks, candidates, detections, poses
