"""The same rally in a mirror. The court keeps its lines when x changes its sign.

A mirrored view is a complete example of its own: the video, the camera and the labels
change together, so its scene projects to the mirrored pixels. The left limbs become the
right ones, and of two partners the other one is farther to the left. That swaps their
slots, because the slots follow the positions (see ``allmatch.teacher``).
"""

from __future__ import annotations

from typing import TypeVar

import numpy as np
import torch
from numpy.typing import NDArray

from ..features.inputs import Inputs, Row
from ..generate_dataset.inputs import IMAGE_SIZE, Arrays

MIRROR = np.diag([-1.0, 1.0, 1.0])
# The other side of the body: 22 joints of SMPL-X, and 17 of COCO.
BODY = (0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15, 17, 16, 19, 18, 21, 20)
COCO = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15)
# diag(-1, 1, 1) R diag(-1, 1, 1), for the first two rows of R.
SIX = np.array([1, -1, -1, -1, 1, 1], np.float32)
# How each array of the labels changes. An array with another name stops the flip.
SAME = {
    "frame",
    "cam0_frame",
    "pts",
    "ball_weight",
    "ball_in_play",
    "ball_intervals",
    "ball_contact_intervals",
}
POINTS = {"ball_3d", "player_position", "player_kp_3d"}
BY_PLAYER = {  # axis of the players
    "player_position": 1,
    "root_6d": 1,
    "body_6d": 1,
    "player_smpl_valid": 1,
    "player_weight": 1,
    "player_pelvis_weight": 1,
    "player_position_smoothed": 1,
    "player_kp_3d": 1,
    "player_kp_3d_vis": 1,
    "smpl_betas": 0,
    "scale": 0,
    "body_camera": 0,
    "body_camera_matches": 0,
    "player_track_ids": 0,
}
Frames = TypeVar("Frames", NDArray[np.uint8], torch.Tensor)


def slot_order(players_per_side: int) -> tuple[int, int, int, int]:
    """Which slot of the view fills each slot of the mirrored one."""
    if players_per_side not in (1, 2):
        raise ValueError("Expected one or two players per side")
    # A single player stays in the first slot of the side.
    return (1, 0, 3, 2) if players_per_side == 2 else (0, 1, 2, 3)


def flip_frames(rgb: Frames) -> Frames:
    """Pixel centres are integers, so column u moves to 767 - u."""
    if rgb.ndim != 4 or tuple(rgb.shape[1:]) != (*IMAGE_SIZE[::-1], 3):
        raise ValueError("Expected frames [T,448,768,3]")
    if isinstance(rgb, torch.Tensor):
        return rgb.flip(2)
    return np.ascontiguousarray(rgb[:, :, ::-1])


def flip_table(table: Arrays) -> Arrays:
    """The camera of the mirrored video. It stays a rotation with positive focal lengths."""
    image = np.diag([-1.0, 1.0, 1.0])
    image[0, 2] = IMAGE_SIZE[0] - 1
    K, R, t = table["K"], table["R"], table["t"]
    if K.shape != (3, 3) or R.shape != (3, 3) or t.shape != (3,):
        raise ValueError("Expected one pinhole camera")
    return {
        **table,
        "K": (image @ K @ MIRROR).astype(K.dtype),
        "R": (MIRROR @ R @ MIRROR).astype(R.dtype),
        "t": (MIRROR @ t).astype(t.dtype),
    }


def flip_labels(labels: Arrays, players_per_side: int) -> Arrays:
    unknown = set(labels) - SAME - POINTS - set(BY_PLAYER)
    if unknown:
        raise ValueError(f"No rule to mirror {sorted(unknown)}")
    order = list(slot_order(players_per_side))
    result = {}
    for name, value in labels.items():
        if name in POINTS:
            value = value * np.array([-1, 1, 1], value.dtype)
        elif name in ("root_6d", "body_6d"):
            value = value * SIX
        if name == "body_6d":
            value = value[:, :, [j - 1 for j in BODY[1:]]]
        elif name in ("player_kp_3d", "player_kp_3d_vis"):
            value = value[:, :, list(COCO)]
        if name in BY_PLAYER:
            value = value.take(order, axis=BY_PLAYER[name])
        result[name] = value
    return result


class MirroredInputs:
    """The training views of ``source`` in the mirror, with the names they have there.

    The version of their features is what tells the two apart.
    """

    def __init__(self, source: Inputs):
        self.source, self.manifest_sha = source, source.manifest_sha
        self.rows: list[Row] = [r for r in source.rows if r["split"] == "train"]

    def read(self, row: Row) -> Arrays:
        return flip_table(self.source.read(row))

    def decode(self, row: Row, table: Arrays) -> NDArray[np.uint8]:
        return flip_frames(self.source.decode(row, table))
