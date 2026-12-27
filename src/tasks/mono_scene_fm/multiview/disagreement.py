"""When the 3D joints of a player disagree with what a camera clearly shows.

The reprojection error of the triangulation covers only the joints that it used. A leg
can fit two views and be far off in the third, whose joints were then left out. A used
joint may be off by 24 px, which is half the height of the far player in cam0.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..generate_dataset.inputs import Arrays

SURE = 0.5  # confidence of a 2D joint
JOINTS = 2  # that many of them in one view
HEIGHT = 0.1  # further off than this share of the player's height there
BODY = slice(5, None)  # COCO17 without the face


def missed(
    data: Arrays, player: int, confidence: float, height_share: float = HEIGHT
) -> NDArray[np.bool_]:
    """[view, frame of cam0, joint] for the arrays of ``players.load_tracked``.

    The 3D joint lies off the 2D joint of a view, whether the triangulation used that
    view or not. 2D joints below ``confidence`` do not count.
    """
    seen, y = data["observed"][:, :, player], data["uv"][:, :, player, :, 1]
    tall = [np.ptp(h[s], axis=1) for h, s in zip(y, seen, strict=True)]
    height = np.array([np.median(t) if len(t) else np.inf for t in tall])
    off = data["reprojection_px"][player] > height_share * height[:, None, None]
    counted = data["confidence"][:, :, player] >= confidence
    result: NDArray[np.bool_] = off & counted & data["joint_valid"][player]
    return result


def apart(data: Arrays, player: int, height_share: float = HEIGHT) -> NDArray[np.bool_]:
    """[frame of cam0] Times to look at: several joints of the body in one view."""
    counted = missed(data, player, SURE, height_share)[..., BODY]
    result: NDArray[np.bool_] = (counted.sum(-1) >= JOINTS).any(0)
    return result
