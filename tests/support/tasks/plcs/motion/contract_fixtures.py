from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from src.tasks.plcs.motion import (
    Coco17MotionClip,
    MotionSourceKind,
)


def _clip(*, frames: int = 4, fps: float = 30.0) -> Coco17MotionClip:
    root: NDArray[np.float32] = np.zeros((frames, 3), dtype=np.float32)
    root[:, 0] = np.arange(frames, dtype=np.float32)
    joints = np.repeat(root[:, None], 17, axis=1)
    joints[:, 5, 1] += 0.5
    return Coco17MotionClip(
        source_id="fixture-motion",
        source_path="/data/fixture.mp4",
        source_kind=MotionSourceKind.GVHMR,
        category="tennis",
        gender="neutral",
        fps=fps,
        timestamps_s=np.arange(frames, dtype=np.float64) / fps,
        joints_3d_m=joints,
        root_translation_m=root,
        root_rotation=np.repeat(np.eye(3, dtype=np.float32)[None], frames, axis=0),
        joint_confidence=np.full((frames, 17), 0.75, dtype=np.float32),
        frame_valid=np.asarray([True] * (frames - 1) + [False], dtype=np.bool_),
        provenance={"camera_id": "cam1", "nested": {"track_id": 4}},
    )
