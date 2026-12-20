from __future__ import annotations

import numpy as np

from src.tasks.person_tracking.contracts import DetectionFeatures, ScoreOrigin


def mixed(frame: int = 0) -> DetectionFeatures:
    return DetectionFeatures(
        frame=frame,
        rows=np.array([frame * 10 + 2, frame * 10 + 7], np.int64),
        boxes=np.array([[0, 0, 20, 60], [80, 0, 100, 60]], np.float32),
        scores=np.array([0.9, 0], np.float32),
        poses=np.zeros((2, 17, 3), np.float32),
        embeddings=np.eye(2, dtype=np.float32),
        appearance_valid=np.ones(2, bool),
        score_origin=np.array([ScoreOrigin.MODEL, ScoreOrigin.MISSING], np.uint8),
    )
