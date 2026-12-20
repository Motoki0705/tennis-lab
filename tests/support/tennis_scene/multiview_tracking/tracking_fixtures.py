from dataclasses import dataclass

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.multiview_pose.schema import FramePoseCandidates, RowRejection
from src.tennis_scene.multiview_tracking import tracking
from src.tennis_scene.multiview_tracking.association import Association
from src.tennis_scene.multiview_tracking.reassignment import ReprojectionViews
from src.utils.geometry.triangulation import PinholeCamera, PointRejection


@dataclass(frozen=True)
class Person:
    x: float
    y: float
    cameras: tuple[bool, ...] = (True, True, True)
    nose: bool = True
    ambiguous: bool = False
    build: float = 1.0


def candidates(timeline: list[list[Person]]) -> FramePoseCandidates:
    people = [p for frame in timeline for p in frame]
    count = len(people)
    views = len(people[0].cameras) if people else 3
    camera_ids = ("cam2", "cam5", "cam0", "cam7")[:views]
    offsets = np.cumsum([0, *(len(frame) for frame in timeline)], dtype=np.int64)
    positions: NDArray[np.float32] = np.zeros((count, 17, 3), np.float32)
    valid: NDArray[np.bool_] = np.zeros((count, 17), bool)
    support: NDArray[np.bool_] = np.asarray([p.cameras for p in people], bool).reshape(
        count, views
    )
    for i, p in enumerate(people):
        valid[i, [5, 6, 11, 12]] = True
        positions[i, [5, 6, 11, 12]] = [
            [p.x - 0.2 * p.build, p.y, 1.25 + 0.25 * p.build],
            [p.x + 0.2 * p.build, p.y, 1.25 + 0.25 * p.build],
            [p.x - 0.15 * p.build, p.y, 1.25 - 0.25 * p.build],
            [p.x + 0.15 * p.build, p.y, 1.25 - 0.25 * p.build],
        ]
        if p.nose:
            valid[i, 0] = True
            positions[i, 0] = [p.x, p.y + 0.08, 1.7]
    ambiguous: NDArray[np.bool_] = np.asarray([p.ambiguous for p in people], bool)
    inliers = valid[:, None] & support[..., None]
    return FramePoseCandidates(
        camera_ids,
        offsets,
        np.where(support, np.arange(count)[:, None], -1),
        positions,
        valid,
        np.where(valid, PointRejection.VALID, PointRejection.INSUFFICIENT_VIEWS).astype(
            np.uint8
        ),
        inliers,
        np.zeros(inliers.shape, np.float32),
        inliers,
        np.where(support.sum(axis=1) == 3, 2.9, 0.95).astype(np.float32),
        ambiguous,
        np.where(ambiguous, 0.01, 0).astype(np.float32),
        ambiguous,
        (offsets,) * views,
        tuple(
            np.where(
                rows, RowRejection.ASSIGNED, RowRejection.INSUFFICIENT_VIEWS
            ).astype(np.uint8)
            for rows in support.T
        ),
    )


def _projected_source_rows(
    inputs: FramePoseCandidates,
    cameras: tuple[PinholeCamera, ...] | None = None,
) -> ReprojectionViews:
    intrinsic = np.array([[1000.0, 0.0, 600.0], [0.0, 1000.0, 400.0], [0.0, 0.0, 1.0]])
    if cameras is None:
        cameras = tuple(
            PinholeCamera(cid, intrinsic, np.eye(3), np.array([0.0, 0.0, 10.0]))
            for cid in inputs.camera_ids
        )
    boxes = []
    poses = []
    for cam in cameras:
        uv, _ = cam.project(inputs.positions_m)
        poses.append(
            np.concatenate((uv, inputs.joint_valid[..., None]), axis=-1).astype(
                np.float32
            )
        )
        xy = uv[:, [5, 6, 11, 12]].mean(axis=1)
        boxes.append(
            np.concatenate((xy - [29, 50], xy + [29, 50]), axis=-1).astype(np.float32)
        )
    return ReprojectionViews(cameras, tuple(boxes), tuple(poses), "4" * 64)


def _fixed_stage_one(monkeypatch: pytest.MonkeyPatch, ids: list[int]) -> None:
    # Freeze the deliberately fragmented geometry result while retaining the
    # ordinary Stage-2 and public artifact code.
    predecessors: NDArray[np.int64] = np.full(len(ids), -1, dtype=np.int64)
    last: dict[int, int] = {}
    for i, identity in enumerate(ids):
        predecessors[i] = last.get(identity, -1)
        last[identity] = i
    margins: NDArray[np.float64] = np.where(predecessors < 0, -1.0, 0.25)
    assoc = Association(predecessors, margins, 4, 2)
    monkeypatch.setattr(tracking, "associate", lambda *_: assoc)
