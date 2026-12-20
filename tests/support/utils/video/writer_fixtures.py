import numpy as np


def make_frames(n: int = 6, height: int = 32, width: int = 48) -> np.ndarray:
    """Solid-color frames with per-frame distinct intensity."""
    frames: np.ndarray = np.zeros((n, height, width, 3), dtype=np.uint8)
    for i in range(n):
        frames[i, :, :, 0] = 30 + i * 30
        frames[i, :, :, 1] = 120
    return frames
