from __future__ import annotations

import numpy as np

from src.synthetic_data_generation.dataset.runtime import (
    ForegroundDelta,
    RenderSampleKey,
)


def _delta(frame: int, camera_id: str, pixel: int) -> ForegroundDelta:
    return ForegroundDelta(
        key=RenderSampleKey(frame, camera_id),
        pixel_indices=np.asarray([pixel], dtype=np.int32),
        rgb=np.asarray([[1.0, 0.5, 0.0]], dtype=np.float32),
        alpha=np.asarray([1.0], dtype=np.float32),
        depth=np.asarray([2.0], dtype=np.float32),
        instance_ids=np.asarray([7], dtype=np.int32),
    )
