from __future__ import annotations

import numpy as np

from src.tennis_scene.schema import SceneResult


def _scene() -> SceneResult:
    return SceneResult(num_frames=4, fps=60.0, width=640, height=360,
        court_kp=np.zeros((3, 4, 14, 2), np.float32), court_vis=np.zeros((3, 4, 14), np.float32),
        player_position=np.zeros((0, 4, 3), np.float32), player_yaw=np.zeros((0, 4), np.float32),
        ball_vis=np.array([[True, True, True, False], [False, True, True, False], [False, False, False, False]]),
        ball_3d_valid=np.array([False, True, False, False]),
        # All coordinates are zero: coordinate values must not determine validity.
        ball_3d=np.zeros((4, 3), np.float32))
