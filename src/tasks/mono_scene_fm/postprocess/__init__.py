"""Frozen post2 correction of one monocular prediction. No labels or events."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from src.utils.geometry.triangulation import PinholeCamera

from ..evaluation.body import Body, Motion
from ..models.feedback import LimbFK
from ..models.state import Scene
from ..models.transformer import PlayerSlots
from ..skeleton.store import Skeleton
from .ankles import AnkleModel
from .ball import correct_ball
from .players import correct_players


class Post2:
    def __init__(self, ckpt: Path, weights: Path, *, anchor: bool = True):
        self.anchor = anchor
        self.ankles = AnkleModel(weights)
        self.fk = LimbFK(ckpt)
        self.body, self.body_sha256 = Body.load(ckpt, torch.device("cpu"))

    def __call__(
        self,
        prediction: Scene,
        camera: PinholeCamera,
        pose: Skeleton,
        detector: np.ndarray,
        slots: PlayerSlots | None = None,
    ) -> tuple[Scene, Motion]:
        """Return the corrected scene and its FK, reusing the wrists for scoring.

        ``slots`` names the occupied ones. Without it all four hold a player.
        """
        frames = len(prediction.ball)
        calibration = np.column_stack(
            (camera.intrinsic, camera.rotation, camera.translation)
        )
        if (
            pose.joints.shape != (frames, 4, 17, 4)
            or detector.shape != (frames, 4)
            or not np.array_equal(pose.camera.numpy(), calibration.astype(np.float32))
        ):
            raise ValueError("Post2 requires matching camera and timeline")
        players = correct_players(prediction, camera, pose, self.fk, self.ankles, slots)
        refined = prediction._replace(players=players)
        motion = self.body(refined)
        wrists = motion.relative[:, :, 20:22] + motion.pelvis[:, :, None]
        if slots is not None:
            # Nobody hits the ball from an empty slot: its hands are out of reach.
            wrists = np.where(np.array(slots)[:, None, None], wrists, [0, 0, -1e6])
        ball = correct_ball(camera, motion.ball, detector, wrists, anchor=self.anchor)
        return refined._replace(ball=torch.from_numpy(ball)), replace(motion, ball=ball)
