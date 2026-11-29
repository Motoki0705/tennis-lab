"""Bind one camera's detector evidence and, when required, presentation times."""
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.tennis_scene.pipeline.components.ball.ball_detection import BallDetectionOutput
from src.tennis_scene.pipeline.components.ball.ball_points import BallPointsInput
from src.tennis_scene.pipeline.components.ball.selection.candidates import (
    BallCandidateDecoder,
)
from src.tennis_scene.pipeline.contracts import AssemblyContext
from src.utils.video.reader import read_video_timestamps


@dataclass(frozen=True)
class BallPointsInputAssembler:
    decoder: BallCandidateDecoder | None = None
    require_timestamps: bool = False
    version: int = 4

    def assemble(self, context: AssemblyContext, artifacts: Mapping[str, Any]) -> BallPointsInput:
        row = artifacts["detections"]
        if not isinstance(row, BallDetectionOutput):
            raise TypeError("Ball points require detector observations")
        if row.camera_id != context.camera_id or not np.array_equal(row.frame_indices, np.arange(context.source.num_frames)):
            raise ValueError("Ball detection camera/timeline mismatch")
        timestamps = None
        if self.require_timestamps:
            if row.evidence is None or self.decoder is None:
                raise ValueError("Evidence-based ball selection requires saved model evidence and decoder settings")
            video = context.source.video(row.camera_id)
            timestamps = read_video_timestamps(video.path, num_frames=video.num_frames, size_wh=context.source.size)
        return BallPointsInput(row, context.source.size, context.source.fps, self.decoder, timestamps)
