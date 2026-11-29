"""Bind source media and stored observations to preprocessing inputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from src.tennis_scene.pipeline.components.ball.ball_detection import BallDetectionInput
from src.tennis_scene.pipeline.components.court.court_calibration import (
    CourtCalibrationInput,
)
from src.tennis_scene.pipeline.components.court.court_kp import CourtDetectionInput
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionInput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonAppearanceFeaturesInput,
    PersonFeaturesInput,
)
from src.tennis_scene.pipeline.components.people.person_tracking import (
    PersonTrackingInput,
)
from src.tennis_scene.pipeline.components.people.player_selection import (
    PlayerSelectionInput,
)
from src.tennis_scene.pipeline.components.people.pose_estimation import (
    PoseEstimationInput,
)
from src.tennis_scene.pipeline.contracts import AssemblyContext
from src.utils.video.reader import OpenCVDecodeIdentity


@dataclass(frozen=True)
class BallDetectionInputAssembler:
    version: int = 1

    def assemble(self, context: AssemblyContext, artifacts: Mapping[str, Any]) -> BallDetectionInput:
        if context.camera_id is None:
            raise ValueError("Ball detection requires a camera scope")
        return BallDetectionInput(context.source.video(context.camera_id))


@dataclass(frozen=True)
class CourtDetectionInputAssembler:
    version: int = 1

    def assemble(self, context: AssemblyContext, artifacts: Mapping[str, Any]) -> CourtDetectionInput:
        if context.camera_id is None:
            raise ValueError("Court detection requires a camera scope")
        return CourtDetectionInput(context.source.video(context.camera_id))


@dataclass(frozen=True)
class CourtCalibrationInputAssembler:
    version: int = 1

    def assemble(self, context: AssemblyContext, artifacts: Mapping[str, Any]) -> CourtCalibrationInput:
        return CourtCalibrationInput(context.source, tuple(artifacts[c] for c in context.source.camera_ids))


@dataclass(frozen=True)
class PersonDetectionInputAssembler:
    version: int = 2

    def assemble(self, context: AssemblyContext, artifacts: Mapping[str, Any]) -> PersonDetectionInput:
        if context.camera_id is None:
            raise ValueError("Person detection requires a camera scope")
        return PersonDetectionInput(context.source.video(context.camera_id))


@dataclass(frozen=True)
class PersonTrackingInputAssembler:
    version: int = 2

    def assemble(self, context: AssemblyContext, artifacts: Mapping[str, Any]) -> PersonTrackingInput:
        if context.camera_id is None:
            raise ValueError("Tracking requires a camera scope")
        return PersonTrackingInput(context.source.video(context.camera_id), artifacts["detections"], artifacts["poses"], artifacts["appearance"])


@dataclass(frozen=True)
class PoseEstimationInputAssembler:
    version: int = 2

    def assemble(self, context: AssemblyContext, artifacts: Mapping[str, Any]) -> PoseEstimationInput:
        if context.camera_id is None:
            raise ValueError("Pose requires a camera scope")
        return PoseEstimationInput(context.source.video(context.camera_id), artifacts["selection"].tracks)


@dataclass(frozen=True)
class PlayerSelectionInputAssembler:
    version: int = 1

    def assemble(self, context: AssemblyContext, artifacts: Mapping[str, Any]) -> PlayerSelectionInput:
        if context.camera_id is None:
            raise ValueError("Player selection requires a camera scope")
        return PlayerSelectionInput(context.source.video(context.camera_id), artifacts["calibration"], artifacts["tracks"])


@dataclass(frozen=True)
class PersonPoseFeaturesInputAssembler:
    version: int = 1

    def assemble(self, context: AssemblyContext, artifacts: Mapping[str, Any]) -> PersonFeaturesInput:
        if context.camera_id is None:
            raise ValueError("Pose features require a camera scope")
        return PersonFeaturesInput(context.source.video(context.camera_id), artifacts["detections"])


@dataclass(frozen=True)
class PersonAppearanceFeaturesInputAssembler:
    version: int = 2
    expected_decoder: OpenCVDecodeIdentity | None = None

    def assemble(self, context: AssemblyContext, artifacts: Mapping[str, Any]) -> PersonAppearanceFeaturesInput:
        if context.camera_id is None:
            raise ValueError("Appearance features require a camera scope")
        return PersonAppearanceFeaturesInput(context.source.video(context.camera_id), artifacts["detections"], self.expected_decoder)
