"""One fixed permutation per example. Only input values are interpolated."""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation, Slerp

from src.utils.geometry.matrices import (
    SMPL_Y_UP_TO_COURT_Z_UP,
    axis_angle_to_rotation_matrix,
    rotation_matrix_z,
)
from src.utils.geometry.rotation_conversions import matrix_to_rotation_6d

from .inputs import Arrays, court_rotation
from .scene import Scene


def slot_order(
    position: NDArray[np.float32], valid: NDArray[np.bool_]
) -> NDArray[np.int64]:
    """Player-major arrays on the sampled grid. Zero Y casts no vote."""
    if (
        valid.ndim != 2
        or valid.shape[0] != 4
        or valid.dtype != np.bool_
        or position.shape != (*valid.shape, 3)
        or not np.isfinite(position[valid]).all()
    ):
        raise ValueError("Expected four players with finite valid positions")
    missing = np.flatnonzero(~valid.any(axis=1))
    if len(missing):
        raise ValueError(
            f"{len(missing)} players without valid SMPL samples: {missing.tolist()}"
        )
    votes = np.sign(np.where(valid, position[..., 1], 0)).sum(axis=1)
    slots: list[int] = []
    for side in (-1, 1):
        team = np.flatnonzero(votes * side > 0)
        if len(team) != 2:
            raise ValueError(f"Expected two players per side, got votes {votes}")
        common = np.flatnonzero(valid[team].all(axis=0))
        if not len(common):
            raise ValueError(f"No jointly valid sample on side {side}")
        x = position[team, common[0], 0]
        if x[0] == x[1]:
            raise ValueError(f"Ambiguous slot order on side {side}")
        slots.extend(team[np.argsort(x)].tolist())
    return np.array(slots, np.int64)


def fill_motion(
    position: NDArray[np.float32],
    orientation: NDArray[np.float32],
    valid: NDArray[np.bool_],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """One player's [F,3] positions and [F,J,3,3] rotations."""
    known = np.flatnonzero(valid)
    if not len(known) or not (
        np.isfinite(position[known]).all() and np.isfinite(orientation[known]).all()
    ):
        raise ValueError("Motion needs finite valid anchors")
    result = position.copy()
    rotations = orientation.copy()
    holes = np.flatnonzero(~valid)
    if len(holes):
        for axis in range(3):
            result[holes, axis] = np.interp(holes, known, position[known, axis])
        rotations[: known[0]] = orientation[known[0]]
        rotations[known[-1] + 1 :] = orientation[known[-1]]
        middle = holes[(known[0] < holes) & (holes < known[-1])]
        if len(middle):
            for joint in range(orientation.shape[1]):
                interp = Slerp(known, Rotation.from_matrix(orientation[known, joint]))
                rotations[middle, joint] = interp(middle).as_matrix()
    return result, rotations


def body_rotations(
    yaw: NDArray[np.float32],
    compensation: NDArray[np.float32],
    body_pose: NDArray[np.float32],
    valid: NDArray[np.bool_],
    court: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Root in the canonical court, then 21 local joints. Invalid rows are zero."""
    matrices = np.zeros((*valid.shape, 22, 3, 3), np.float32)
    # The export stores the renderer's compensation. Undo it before applying yaw.
    matrices[valid, 0] = (
        court
        @ rotation_matrix_z(yaw[valid])
        @ SMPL_Y_UP_TO_COURT_Z_UP
        @ axis_angle_to_rotation_matrix(compensation[valid]).swapaxes(-1, -2)
    )
    matrices[valid, 1:] = axis_angle_to_rotation_matrix(
        body_pose[valid].reshape(-1, 21, 3)
    )
    return matrices


def player_arrays(
    scene: Scene, frame: NDArray[np.int32], camera_index: int, half_turn: bool
) -> Arrays:
    data = scene.arrays
    rotation = court_rotation(half_turn)
    valid = data["player_smpl_valid"][:, frame]
    position = data["player_position"][:, frame] @ rotation.T
    slots = slot_order(position, valid)
    matrices = body_rotations(
        data["player_yaw"][:, frame],
        data["smpl_global_orient"][:, frame],
        data["smpl_body_pose"][:, frame],
        valid,
        rotation,
    )
    for row in slots:
        position[row], matrices[row] = fill_motion(
            position[row], matrices[row], valid[row]
        )
    six = (
        matrix_to_rotation_6d(torch.from_numpy(matrices[slots])).numpy().swapaxes(0, 1)
    )
    body_camera = scene.body_camera[slots]
    mask = valid[slots].T
    return dict(
        player_track_ids=data["player_track_ids"][slots],
        player_position=position[slots].swapaxes(0, 1),
        root_6d=six[:, :, 0],
        body_6d=six[:, :, 1:],
        smpl_betas=data["smpl_betas"][slots],
        scale=scene.scale[slots],
        player_smpl_valid=mask,
        player_weight=mask.astype(np.float32),
        player_kp_3d=data["player_kp_3d"][slots][:, frame].swapaxes(0, 1) @ rotation.T,
        player_kp_3d_vis=data["player_kp_3d_vis"][slots][:, frame].swapaxes(0, 1),
        body_camera=body_camera,
        body_camera_matches=body_camera == camera_index,
    )
