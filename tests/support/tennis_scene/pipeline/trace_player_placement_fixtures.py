from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.tennis_scene.motion_alignment.temporal import (
    TemporalPlacementConfig,
)
from src.tennis_scene.pipeline.components.body.gvhmr import (
    GVHMROutput,
    RecoveredBody,
    RecoveredBodySegment,
)
from src.tennis_scene.pipeline.components.body.reconstruction import (
    PlacementTrace,
    ReconstructedPlayers,
    reconstruct_player_bodies,
)
from src.tennis_scene.pipeline.components.body.types import BodyGeometry, BodyParameters
from src.tennis_scene.pipeline.components.people.triangulation import PlayerSkeleton
from src.tennis_scene.pipeline.observation_types import (
    GroupedObservations,
    ObjectObservations,
)
from src.utils.geometry.triangulation import PinholeCamera

FRAMES = 16


VERTICES = 4


IDENTITY = 7


REPROJECTION_PX = 20.0


JOINTS = np.array(
    [
        [0.0, 0.0, 1.75],
        [-0.0625, 0.125, 1.75],
        [0.0625, 0.125, 1.75],
        [-0.125, 0.0625, 1.75],
        [0.125, 0.0625, 1.75],
        [-0.25, 0.0, 1.5],
        [0.25, 0.0, 1.5],
        [-0.375, 0.125, 1.25],
        [0.375, 0.125, 1.25],
        [-0.5, 0.25, 1.0],
        [0.5, 0.25, 1.0],
        [-0.125, 0.0, 1.0],
        [0.125, 0.0, 1.0],
        [-0.125, 0.0, 0.5],
        [0.125, 0.0, 0.5],
        [-0.125, 0.0, 0.125],
        [0.125, 0.0, 0.125],
    ],
    np.float32,
)


VERTEX_POINTS = np.array(
    [[0.25, -0.125, 1.125], [0.5, 0, 1.5], [-0.25, 0.375, 0.75], [0.125, -0.25, 1.75]],
    np.float32,
)


class _FakeGeometry:
    """Tiny articulated mesh; only the external SMPL reconstructor is replaced."""

    def __init__(self) -> None:
        self.unloaded = False
        self.calls: list[BodyParameters] = []

    def load(self) -> None:
        pass

    @property
    def root_regressor(self) -> NDArray[np.float64]:
        return np.array([1.0, 0.0, 0.0, 0.0])

    def reconstruct(self, parameters: BodyParameters) -> BodyGeometry:
        self.calls.append(parameters)
        vertices = np.broadcast_to(
            VERTEX_POINTS, (len(parameters.body_pose), VERTICES, 3)
        ).copy()
        vertices[:, 3, 0] += parameters.body_pose[:, 0]
        rotation = Rotation.from_rotvec(parameters.global_orient).as_matrix()
        vertices = (
            np.einsum("tij,tvj->tvi", rotation, vertices) + parameters.transl[:, None]
        )
        joints = np.einsum("tij,kj->tki", rotation, JOINTS) + parameters.transl[:, None]
        return BodyGeometry(vertices.astype(np.float32), joints.astype(np.float32))

    def unload(self) -> None:
        self.unloaded = True


@dataclass(frozen=True)
class _Case:
    skeleton: PlayerSkeleton
    grouped: GroupedObservations
    raw: ObjectObservations
    cameras: tuple[PinholeCamera, ...]
    recovered: GVHMROutput
    geometry: _FakeGeometry
    config: TemporalPlacementConfig


def _build_case(*, camera_quarter_turn: bool = False, four_views: bool = False) -> _Case:
    intrinsic = np.array([[800.0, 0, 640.0], [0, 800.0, 360.0], [0, 0, 1.0]])
    first_rotation = (
        np.array([[0.0, -1, 0], [1.0, 0, 0], [0, 0, 1]])
        if camera_quarter_turn
        else np.eye(3)
    )
    cameras: tuple[PinholeCamera, ...] = (
        PinholeCamera("cam0", intrinsic, first_rotation, np.array([0.0, 0, 8])),
        PinholeCamera(
            "cam1",
            intrinsic,
            Rotation.from_euler("y", 0.4).as_matrix(),
            np.array([0.5, 0, 8.0]),
        ),
    )
    if four_views:
        cameras += (
            PinholeCamera("cam2", intrinsic, np.eye(3), np.array([-0.75, 0.5, 7.0])),
            PinholeCamera("cam3", intrinsic, np.eye(3), np.array([0.25, -1.0, 9.0])),
        )
    views = len(cameras)
    segments = []
    for source, beta in (
        (np.array([0, 5], np.int64), 0.25),
        (np.array([8, 11, 13], np.int64), 0.75),
    ):
        pose: NDArray[np.float32] = np.zeros((len(source), 63), np.float32)
        pose[:, 0] = 0.02 * source
        orient: NDArray[np.float32] = np.zeros((len(source), 3), np.float32)
        orient[:, 2] = np.pi / 2 if camera_quarter_turn else 0
        betas: NDArray[np.float32] = np.zeros((len(source), 10), np.float32)
        betas[:, 0] = beta
        # Camera-space translation cancels; it must not enter court placement.
        transl = np.column_stack(
            (2 + 0.1 * source, np.full(len(source), -0.5), np.full(len(source), 3))
        ).astype(np.float32)
        segments.append(
            RecoveredBodySegment(
                source, BodyParameters(pose, orient, betas, transl), len(source)
            )
        )

    valid: NDArray[np.bool_] = np.zeros((FRAMES, 17), bool)
    valid[:6] = True
    valid[8:14] = True
    valid[[3, 10], 3:] = False
    # A hand-specified known solution: scale 5/4, yaw +90 degrees,
    # hip (3/2, -2, 5/4). No production placement helper generates targets.
    target: NDArray[np.float32] = np.zeros((FRAMES, 17, 3), np.float32)
    target[:6, :, 0] = 1.5 - 1.25 * JOINTS[:, 1]
    target[:6, :, 1] = -2 + 1.25 * JOINTS[:, 0]
    target[:6, :, 2] = 1.25 + 1.25 * (JOINTS[:, 2] - 1)
    target[8:14] = [2, -0.5, 1]  # Collapsed bones cannot determine yaw.
    target[~valid] = 0
    uv: NDArray[np.float32] = np.zeros((1, views, FRAMES, 17, 2), np.float32)
    for view, camera in enumerate(cameras):
        projected, front = camera.project(target.astype(np.float64))
        assert front[valid].all()
        uv[0, view, valid] = projected[valid]
    inliers = np.broadcast_to(valid[None, None], (1, views, FRAMES, 17)).copy()
    confidence = np.where(
        inliers, np.array([0.8] + [1.0] * (views - 1))[None, :, None, None], 0
    ).astype(np.float32)
    skeleton = PlayerSkeleton(
        target[None].copy(),
        valid[None].copy(),
        np.zeros((1, FRAMES, 17), np.uint8),
        inliers,
        np.where(inliers, 2, 0).astype(np.float32),
    )
    grouped = GroupedObservations(
        np.array([IDENTITY], np.int64),
        uv,
        confidence,
        inliers.copy(),
        np.zeros((1, views, FRAMES), np.int64),
    )
    raw = ObjectObservations(
        tuple(camera.camera_id for camera in cameras),
        (1280, 720),
        30.0,
        np.zeros((views, FRAMES, 1, 17, 2), np.float32),
        np.zeros((views, FRAMES, 1, 17), np.float32),
        np.ones((views, FRAMES, 1), bool),
        np.zeros((views, 1), np.int64),
        np.zeros((views, FRAMES, 1, 3), np.float32),
    )
    return _Case(
        skeleton,
        grouped,
        raw,
        cameras,
        GVHMROutput((RecoveredBody(IDENTITY, "cam0", tuple(segments)),)),
        _FakeGeometry(),
        TemporalPlacementConfig(),
    )


def _reconstruct(
    case: _Case,
    trace_sink: Callable[[int, PlacementTrace], None] | None = None,
    *,
    reprojection_px: float = REPROJECTION_PX,
) -> ReconstructedPlayers:
    return reconstruct_player_bodies(
        case.grouped,
        case.raw,
        case.skeleton,
        case.cameras,
        case.recovered,
        body=case.geometry,
        reprojection_px=reprojection_px,
        placement_config=case.config,
        trace_sink=trace_sink,
    )
