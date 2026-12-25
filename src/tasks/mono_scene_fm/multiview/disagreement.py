"""When the 3D joints of a player disagree with what a camera clearly shows.

The reprojection error of the triangulation covers only the joints that it used. A leg
can fit two views and be far off in the third, whose joints were then left out.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..generate_dataset.inputs import Arrays

SURE = 0.5  # confidence of a 2D joint
JOINTS = 2  # that many of them in one view
HEIGHT = 0.1  # further off than this share of the player's height there
BODY = slice(5, None)  # COCO17 without the face


def apart(data: Arrays, player: int) -> NDArray[np.bool_]:
    """[frame of cam0] for the arrays of ``players.load_tracked``."""
    seen, y = data["observed"][:, :, player], data["uv"][:, :, player, :, 1]
    tall = [np.ptp(h[s], axis=1) for h, s in zip(y, seen, strict=True)]
    height = np.array([np.median(t) if len(t) else np.inf for t in tall])
    missed = data["reprojection_px"][player] > HEIGHT * height[:, None, None]
    sure = data["confidence"][:, :, player] >= SURE
    counted = (missed & sure & data["joint_valid"][player])[..., BODY]
    result: NDArray[np.bool_] = (counted.sum(-1) >= JOINTS).any(0)
    return result
