"""Uniform three-dimensional arc-length sampling for closed Court orbits."""

from __future__ import annotations

import math
from functools import cache

import numpy as np
from numpy.typing import NDArray

from src.synthetic_data_generation.dataset.court.components.camera_sampling.shapes import (
    unit_shape_points,
)
from src.synthetic_data_generation.dataset.court.contracts import (
    OrbitCenter,
    OrbitPathSamples,
    OrbitSamplingMode,
    OrbitSamplingPolicy,
    OrbitShape,
    OrbitTrajectorySpec,
)

_DENSE_SAMPLE_COUNT = 4_096


@cache
def _dense_unit_curve(
    shape: OrbitShape,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the read-only dense angles and unit points every orbit starts from."""
    theta = np.linspace(
        0.0,
        2.0 * math.pi,
        num=_DENSE_SAMPLE_COUNT + 1,
        endpoint=True,
        dtype=np.float64,
    )
    unit_points = unit_shape_points(shape, theta)
    theta.setflags(write=False)
    unit_points.setflags(write=False)
    return theta, unit_points


def sample_uniform_arc_length(
    trajectory: OrbitTrajectorySpec,
    center: OrbitCenter,
    policy: OrbitSamplingPolicy,
) -> OrbitPathSamples:
    """Sample a closed 3-D curve with a strict maximum adjacent step."""
    if policy.mode is not OrbitSamplingMode.UNIFORM_ARC_LENGTH:
        raise ValueError(f"Unknown orbit sampling mode: {policy.mode!r}.")
    if center.key() != (
        trajectory.center_kind,
        trajectory.center_court_instance_id,
    ):
        raise ValueError("Trajectory and resolved orbit centre disagree.")
    dense_theta, dense_unit_points = _dense_unit_curve(trajectory.shape)
    dense_points = _points_local(trajectory, dense_theta, dense_unit_points)
    dense_steps = np.linalg.norm(np.diff(dense_points, axis=0), axis=1)
    if np.any(dense_steps <= 0.0) or not np.isfinite(dense_steps).all():
        raise ValueError("Trajectory does not define a finite positive-length curve.")
    cumulative = np.concatenate(
        (np.zeros(1, dtype=np.float64), np.cumsum(dense_steps))
    )
    total_length = float(cumulative[-1])
    count = max(
        policy.minimum_sample_count,
        math.ceil(total_length / policy.max_arc_step_m),
    )
    count = _round_up(count, policy.sample_count_multiple)
    while True:
        target_lengths = np.arange(count, dtype=np.float64) * (total_length / count)
        theta = np.interp(target_lengths, cumulative, dense_theta)
        local = _points_local(
            trajectory, theta, unit_shape_points(trajectory.shape, theta)
        )
        scene = center.scene_from_center.apply(local)
        closed = np.vstack((scene, scene[:1]))
        adjacent_steps = np.linalg.norm(np.diff(closed, axis=0), axis=1)
        maximum = float(np.max(adjacent_steps))
        if maximum <= policy.max_arc_step_m + 1.0e-9:
            break
        count += policy.sample_count_multiple
    return OrbitPathSamples(
        trajectory_group_id=trajectory.trajectory_group_id,
        theta_radians=theta,
        points_local_m=local,
        points_scene_m=scene,
        adjacent_steps_m=adjacent_steps,
        total_arc_length_m=total_length,
    )


def _points_local(
    trajectory: OrbitTrajectorySpec,
    theta: NDArray[np.float64],
    unit_points: NDArray[np.float64],
) -> NDArray[np.float64]:
    major = trajectory.radius_x_m
    minor = trajectory.radius_y_m
    unrotated = unit_points * np.asarray((major, minor))
    cosine = math.cos(trajectory.orientation_radians)
    sine = math.sin(trajectory.orientation_radians)
    rotation = np.asarray(((cosine, -sine), (sine, cosine)), dtype=np.float64)
    xy = unrotated @ rotation.T
    if trajectory.vertical_cycles == 0:
        vertical = np.full_like(theta, trajectory.base_height_m)
    else:
        vertical = trajectory.base_height_m + trajectory.vertical_amplitude_m * np.sin(
            trajectory.vertical_cycles * theta + trajectory.vertical_phase_radians
        )
    points = np.column_stack((xy, vertical))
    if not np.isfinite(points).all() or np.any(points[:, 2] <= 0.0):
        raise ValueError("Trajectory produces a non-finite or non-positive camera height.")
    return points


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


__all__ = ["sample_uniform_arc_length"]
