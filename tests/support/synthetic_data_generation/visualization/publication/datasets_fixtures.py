from __future__ import annotations

import numpy as np


def _frames() -> tuple[np.ndarray, ...]:
    return tuple(
        np.full((64, 64, 3), color, dtype=np.uint8)
        for color in ((220, 20, 60), (20, 120, 220), (20, 180, 90))
    )
