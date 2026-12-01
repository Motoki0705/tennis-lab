"""Validate the decided court sides against matched observations and build the cameras."""

from __future__ import annotations

from dataclasses import dataclass

from src.tennis_scene.pipeline.components.ball.ball_points import BALL_POINTS_PORT
from src.tennis_scene.pipeline.components.court.camera_geometry import (
    CameraGeometryConfig,
    CameraGeometryResult,
    SideEvidence,
    resolve_camera_geometry,
)
from src.tennis_scene.pipeline.components.court.court_calibration import (
    CourtCalibrationOutput,
)
from src.tennis_scene.pipeline.components.court.court_side import (
    SIDE_PORT,
    CourtSideOutput,
)
from src.tennis_scene.pipeline.components.people.identity import IDENTITIES_PORT
from src.tennis_scene.pipeline.contracts import ClipSource, ComponentIO, InputPort
from src.tennis_scene.pipeline.frame_sampling import sampled_frame_indices
from src.tennis_scene.pipeline.observation_types import GroupedObservations


@dataclass(frozen=True)
class CameraAlignmentInput:
    source: ClipSource
    calibration: CourtCalibrationOutput
    side: CourtSideOutput
    people: GroupedObservations
    balls: GroupedObservations | None


@dataclass(frozen=True)
class CameraAlignmentOutput:
    geometry: CameraGeometryResult | None


def observation_ports(camera_ids: tuple[str, ...], *, include_ball: bool = True) -> dict[str, InputPort]:
    return {"calibration": InputPort("local_court_calibration"), "identities": IDENTITIES_PORT,
        **{f"pose_{c}": InputPort("person_poses", 2) for c in camera_ids},
        **({f"ball_{c}": BALL_POINTS_PORT for c in camera_ids} if include_ball else {})}


class CameraAlignmentModule:
    def __init__(self, camera_ids: tuple[str, ...], config: CameraGeometryConfig, *, player_reprojection_px: float,
                 ball_reprojection_px: float, joint_confidence: float, max_frames: int, include_ball: bool = True) -> None:
        self.config = config
        self.player_reprojection_px, self.ball_reprojection_px = player_reprojection_px, ball_reprojection_px
        self.joint_confidence, self.max_frames = joint_confidence, max_frames
        self.io = ComponentIO("camera_alignment", CameraAlignmentInput, CameraAlignmentOutput,
            {**observation_ports(camera_ids, include_ball=include_ball), "side": SIDE_PORT}, "aligned_cameras")

    def process(self, inputs: CameraAlignmentInput) -> CameraAlignmentOutput:
        balls = inputs.balls
        if not inputs.people.visibility.any() and (balls is None or not balls.visibility.any()):
            return CameraAlignmentOutput(None)
        if inputs.side.camera_ids != inputs.calibration.calibration.camera_ids or inputs.side.reference_camera != inputs.calibration.reference_camera:
            raise ValueError("Camera alignment requires side results for the declared cameras/reference")
        source = inputs.source
        sample = sampled_frame_indices(source.num_frames, source.fps, max_frames=self.max_frames)
        scale = source.pixel_threshold_scale
        evidence: list[SideEvidence] = []
        if inputs.people.visibility.any():
            torso = [5, 6, 11, 12]
            evidence.append(SideEvidence("plcs", inputs.people.uv_px[:, :, sample][:, :, :, torso],
                (inputs.people.visibility & (inputs.people.confidence >= self.joint_confidence))[:, :, sample][:, :, :, torso], self.player_reprojection_px * scale))
        if balls is not None and balls.visibility.any():
            evidence.append(SideEvidence("ball", balls.uv_px[:, :, sample], balls.visibility[:, :, sample], self.ball_reprojection_px * scale))
        geometry = resolve_camera_geometry(inputs.calibration.calibration, inputs.calibration.reference_camera,
            inputs.side.view_half_turns, tuple(evidence), config=self.config)
        return CameraAlignmentOutput(geometry)
