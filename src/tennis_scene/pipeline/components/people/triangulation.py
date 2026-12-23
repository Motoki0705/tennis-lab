"""Player skeleton triangulation component."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.pipeline.components.court.camera_alignment import (
    CameraAlignmentOutput,
)
from src.tennis_scene.pipeline.components.people.identity import IDENTITIES_PORT
from src.tennis_scene.pipeline.contracts import ClipSource, ComponentIO, InputPort
from src.tennis_scene.pipeline.observation_types import GroupedObservations
from src.utils.geometry.triangulation import (
    PinholeCamera,
    PointTriangulationConfig,
    triangulate_points,
)


@dataclass(frozen=True)
class PlayerTriangulationInput:
    source: ClipSource
    alignment: CameraAlignmentOutput
    observations: GroupedObservations


@dataclass(frozen=True)
class PlayerSkeleton:
    positions: NDArray[np.float32]  # (P,T,17,3)
    valid: NDArray[np.bool_]
    reasons: NDArray[np.uint8]
    inliers: NDArray[np.bool_]  # (P,V,T,17)
    reprojection_px: NDArray[np.float32]


def require_observed_inliers(skeleton: PlayerSkeleton, grouped: GroupedObservations, player: int) -> None:
    """Reject a 3D pose made with a lower 2D threshold than the grouped observations.

    Grouping zero-fills the pixels below its threshold. The mesh gate would
    compare the body with those zeros as if they were measurements.
    """
    unseen = int((skeleton.inliers[player] & ~grouped.visibility[player]).sum())
    if unseen:
        raise ValueError(
            f"Player {int(grouped.identities[player])}: the 3D pose uses {unseen} joint observation(s) outside the image or below the 2D visibility threshold"
        )


@dataclass(frozen=True)
class PlayerTriangulationOutput:
    skeleton: PlayerSkeleton | None


class PlayerTriangulationModule:
    def __init__(
        self,
        camera_ids: tuple[str, ...],
        *,
        reprojection_px: float,
        joint_confidence: float,
        enabled: bool = True,
    ) -> None:
        self.reprojection_px = reprojection_px
        self.joint_confidence = joint_confidence
        self.enabled = enabled
        self.io = ComponentIO(
            "player_triangulation",
            PlayerTriangulationInput,
            PlayerTriangulationOutput,
            {
                "alignment": InputPort("aligned_cameras"),
                "calibration": InputPort("local_court_calibration"),
                "identities": IDENTITIES_PORT,
                **{f"pose_{camera}": InputPort("person_poses", 2) for camera in camera_ids},
            },
            "player_skeletons",
        )

    def process(self, inputs: PlayerTriangulationInput) -> PlayerTriangulationOutput:
        geometry = inputs.alignment.geometry
        if geometry is None or not self.enabled:
            return PlayerTriangulationOutput(None)
        scale = inputs.source.pixel_threshold_scale
        return PlayerTriangulationOutput(
            triangulate_players(
                inputs.observations,
                geometry.cameras,
                reprojection_px=self.reprojection_px * scale,
                joint_confidence=self.joint_confidence,
            )
        )


def triangulate_players(
    grouped: GroupedObservations,
    cameras: tuple[PinholeCamera, ...],
    *,
    reprojection_px: float,
    joint_confidence: float = 0.3,
) -> PlayerSkeleton:
    players, views, frames, joints, _ = grouped.uv_px.shape
    if joints != 17:
        raise ValueError("Player triangulation requires COCO17")
    results = [
        triangulate_points(
            grouped.uv_px[p],
            grouped.visibility[p] & (grouped.confidence[p] >= joint_confidence),
            cameras,
            config=PointTriangulationConfig(reprojection_px, (-0.5, 4.0)),
            confidence=grouped.confidence[p],
        )
        for p in range(players)
    ]
    return PlayerSkeleton(
        np.stack([r.positions for r in results])
        if results
        else np.zeros((0, frames, 17, 3), np.float32),
        np.stack([r.valid for r in results])
        if results
        else np.zeros((0, frames, 17), bool),
        np.stack([r.reasons for r in results])
        if results
        else np.zeros((0, frames, 17), np.uint8),
        np.stack([r.inliers for r in results])
        if results
        else np.zeros((0, views, frames, 17), bool),
        np.stack([r.reprojection_px for r in results])
        if results
        else np.zeros((0, views, frames, 17), np.float32),
    )
