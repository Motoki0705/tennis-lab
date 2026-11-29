"""Single-ball triangulation from aligned camera observations."""

from __future__ import annotations

from dataclasses import dataclass

from src.tennis_scene.pipeline.components.ball.ball_points import BALL_POINTS_PORT
from src.tennis_scene.pipeline.components.ball.ball_reconstruction import (
    BallReconstructionResult,
    reconstruct_ball,
)
from src.tennis_scene.pipeline.components.court.camera_alignment import (
    CameraAlignmentOutput,
)
from src.tennis_scene.pipeline.contracts import ClipSource, ComponentIO, InputPort
from src.tennis_scene.pipeline.observation_types import GroupedObservations


@dataclass(frozen=True)
class BallTriangulationInput:
    source: ClipSource
    alignment: CameraAlignmentOutput
    observations: GroupedObservations


@dataclass(frozen=True)
class BallTriangulationOutput:
    ball: BallReconstructionResult | None


class BallTriangulationModule:
    def __init__(
        self,
        camera_ids: tuple[str, ...],
        *,
        reprojection_px: float,
        min_frames: int,
        enabled: bool = True,
    ) -> None:
        self.reprojection_px = reprojection_px
        self.min_frames = min_frames
        self.enabled = enabled
        self.io = ComponentIO(
            "ball_triangulation",
            BallTriangulationInput,
            BallTriangulationOutput,
            {
                "alignment": InputPort("aligned_cameras"),
                "calibration": InputPort("local_court_calibration"),
                **{f"ball_{camera}": BALL_POINTS_PORT for camera in camera_ids},
            },
            "ball_trajectory",
        )

    def process(self, inputs: BallTriangulationInput) -> BallTriangulationOutput:
        geometry = inputs.alignment.geometry
        if geometry is None or not self.enabled:
            return BallTriangulationOutput(None)
        scale = inputs.source.pixel_threshold_scale
        return BallTriangulationOutput(
            reconstruct_ball(
                inputs.observations,
                geometry.cameras,
                fps=inputs.source.fps,
                reprojection_px=self.reprojection_px * scale,
                min_frames=self.min_frames,
            )
        )
