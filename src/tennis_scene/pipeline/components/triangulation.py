"""Player skeleton triangulation component."""

from __future__ import annotations

from dataclasses import dataclass

from src.tennis_scene.pipeline.components.court.camera_alignment import (
    CameraAlignmentOutput,
)
from src.tennis_scene.pipeline.components.identity import IDENTITIES_PORT
from src.tennis_scene.pipeline.components.player_reconstruction import (
    PlayerSkeleton,
    triangulate_players,
)
from src.tennis_scene.pipeline.contracts import ClipSource, ComponentIO, InputPort
from src.tennis_scene.pipeline.observation_types import GroupedObservations


@dataclass(frozen=True)
class TriangulationInput:
    source: ClipSource
    alignment: CameraAlignmentOutput
    observations: GroupedObservations


@dataclass(frozen=True)
class PlayerTriangulationOutput:
    skeleton: PlayerSkeleton | None


class PlayerTriangulationModule:
    def __init__(self, camera_ids: tuple[str, ...], *, reprojection_px: float, joint_confidence: float, enabled: bool = True) -> None:
        self.reprojection_px, self.joint_confidence, self.enabled = reprojection_px, joint_confidence, enabled
        self.io = ComponentIO("player_triangulation", TriangulationInput, PlayerTriangulationOutput,
            {"alignment": InputPort("aligned_cameras"), "calibration": InputPort("local_court_calibration"),
             "identities": IDENTITIES_PORT, **{f"pose_{c}": InputPort("person_poses", 2) for c in camera_ids}}, "player_skeletons")

    def process(self, inputs: TriangulationInput) -> PlayerTriangulationOutput:
        geometry = inputs.alignment.geometry
        if geometry is None or not self.enabled:
            return PlayerTriangulationOutput(None)
        scale = inputs.source.pixel_threshold_scale
        return PlayerTriangulationOutput(triangulate_players(inputs.observations, geometry.cameras,
            reprojection_px=self.reprojection_px * scale, joint_confidence=self.joint_confidence))
