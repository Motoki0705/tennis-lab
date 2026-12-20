import numpy as np
from numpy.typing import NDArray


def _frames(n: int = 3) -> NDArray[np.uint8]:
    frames: NDArray[np.uint8] = np.zeros((n, 64, 96, 3), np.uint8)
    frames[..., 0] = np.arange(n)[:, None, None] * 35 + 60
    frames[..., 1] = 110
    return frames
