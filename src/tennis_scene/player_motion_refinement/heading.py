"""Court-forward angles, rendering rotations, and two physical-time filters."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.tennis_scene.player_motion_refinement.contracts import (
    HeadingWindowConfig,
    OneEuroConfig,
)
from src.utils.geometry.matrices import SMPL_Y_UP_TO_COURT_Z_UP

UPRIGHT = np.asarray(SMPL_Y_UP_TO_COURT_Z_UP, np.float64)
MIN_AXIS_PROJECTION = 1e-6


def wrap(angle: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray((angle + np.pi) % (2 * np.pi) - np.pi)


def runs(mask: NDArray[np.bool_]) -> Iterator[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return iter(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


def continuous_runs(
    valid: NDArray[np.bool_],
    pairs: NDArray[np.bool_],
) -> Iterator[tuple[int, int]]:
    joined = pairs & valid[:-1] & valid[1:]
    starts = np.flatnonzero(valid & ~np.r_[False, joined])
    stops = np.flatnonzero(valid & ~np.r_[joined, False]) + 1
    return iter(zip(starts.tolist(), stops.tolist(), strict=True))


def z_rotation(yaw: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(Rotation.from_euler("z", yaw[:, None]).as_matrix())


def render_rotation(
    yaw: NDArray[np.float32],
    compensation: NDArray[np.float32],
) -> NDArray[np.float64]:
    return (
        z_rotation(yaw.astype(np.float64))
        @ UPRIGHT
        @ np.asarray(Rotation.from_rotvec(compensation).as_matrix()).swapaxes(-1, -2)
    )


def render_parameters(
    rotation: NDArray[np.float64],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    if (np.linalg.norm(rotation[:, :2, 0], axis=1) <= MIN_AXIS_PROJECTION).any():
        raise ValueError("Body left axis has no stable horizontal projection")
    yaw = np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0]).astype(np.float32)
    encoded = rotation.swapaxes(-1, -2) @ z_rotation(yaw.astype(np.float64)) @ UPRIGHT
    return yaw, np.asarray(Rotation.from_matrix(encoded).as_rotvec(), np.float32)


def forward_angle(rotation: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(np.arctan2(rotation[..., 1, 2], rotation[..., 0, 2]))


def one_euro(
    heading: NDArray[np.float64],
    times: NDArray[np.float64],
    config: OneEuroConfig,
) -> NDArray[np.float64]:
    """Causal One Euro using the shortest innovation and raw angular velocity."""
    filtered = heading.copy()
    speed = 0.0
    derivatives = wrap(np.diff(heading)) / np.diff(times)
    for index, (dt, derivative) in enumerate(
        zip(np.diff(times), derivatives, strict=True), 1
    ):
        derivative_rate = 2 * np.pi * config.derivative_cutoff_hz * dt
        speed += (derivative - speed) * derivative_rate / (1 + derivative_rate)
        cutoff = config.min_cutoff_hz + config.beta_hz_per_rad_s * abs(speed)
        rate = 2 * np.pi * cutoff * dt
        innovation = wrap(np.asarray(heading[index] - filtered[index - 1]))
        filtered[index] = filtered[index - 1] + innovation * rate / (1 + rate)
    return wrap(filtered)


def acceleration_operator(times: NDArray[np.float64]) -> NDArray[np.float64]:
    """Difference consecutive midpoint velocities on a non-uniform time grid."""
    dt = np.diff(times)
    weights = 2 / (dt[1:] + dt[:-1])
    left, right = weights / dt[:-1], weights / dt[1:]
    row = np.arange(len(times) - 2)
    matrix: NDArray[np.float64] = np.zeros((len(row), len(times)), dtype=np.float64)
    matrix[row, row] = left
    matrix[row, row + 1] = -(left + right)
    matrix[row, row + 2] = right
    return matrix


def window_heading(
    heading: NDArray[np.float64],
    time_s: NDArray[np.float64],
    quality: NDArray[np.float64],
    config: HeadingWindowConfig,
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]:
    """Fit wrapped pseudo-Huber residuals with a squared angular acceleration penalty."""
    half = config.window_s / 2
    left = np.asarray(np.searchsorted(time_s, time_s - half - 1e-12), dtype=np.int64)
    right = np.asarray(
        np.searchsorted(time_s, time_s + half + 1e-12, side="right") - 1, dtype=np.int64
    )
    result = heading.copy()
    for index, (start, end) in enumerate(zip(left, right, strict=True)):
        if end - start < 2:
            # A line through one or two measured points already minimizes the loss.
            left[index] = right[index] = index
            continue
        section = slice(start, end + 1)
        observed = np.unwrap(heading[section])
        solved = observed.copy()
        acceleration = acceleration_operator(time_s[section])
        penalty = config.strength_s4 * acceleration.T @ acceleration
        diagonal = np.diag_indices(len(solved))
        for _ in range(config.iterations):
            residual = wrap(observed - solved)
            weights = quality[section] / np.hypot(1, residual / config.huber_rad)
            matrix = penalty.copy()
            matrix[diagonal] += weights
            update = np.linalg.solve(matrix, weights * (solved + residual))
            if np.max(np.abs(update - solved)) < 1e-6:
                solved = update
                break
            solved = update
        result[index] = solved[index - start]
    return wrap(result), left, right


def slerp(
    left: Rotation,
    right: Rotation,
    fractions: NDArray[np.float64],
) -> Rotation:
    """Shortest SO(3) arcs, one column per rotation and a row per timestamp."""
    tangent = np.atleast_2d((left.inv() * right).as_rotvec())
    increments = Rotation.from_rotvec(
        (fractions[:, None, None] * tangent).reshape(-1, 3)
    )
    base = Rotation.from_quat(
        np.tile(np.atleast_2d(left.as_quat()), (len(fractions), 1))
    )
    return base * increments
