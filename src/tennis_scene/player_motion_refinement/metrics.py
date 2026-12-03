"""Compare geometry and motion with fixed samples and physical units."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.player_motion_refinement.contracts import (
    FieldEvidence,
    RefinedPlayerMotion,
    Timeline,
)
from src.tennis_scene.player_motion_refinement.heading import (
    continuous_runs,
    forward_angle,
    runs,
    wrap,
)
from src.tennis_scene.player_motion_refinement.v5_replay import ReplayClip
from src.utils.geometry.triangulation import PinholeCamera

HeadingEvaluator = Callable[[ReplayClip, RefinedPlayerMotion], dict[str, Any]]
TURN_WINDOW_S = 0.15
TURN_SPEED_RAD_S = float(np.deg2rad(90))


def distribution(values: NDArray[np.floating]) -> dict[str, float | int | None]:
    finite = values[np.isfinite(values)]
    if not finite.size:
        return {"n": 0, "median": None, "p95": None, "rms": None}
    return {
        "n": int(finite.size),
        "median": float(np.median(finite)),
        "p95": float(np.percentile(finite, 95)),
        "rms": float(np.sqrt(np.mean(finite.astype(np.float64) ** 2))),
    }


def refinement_delays(
    timeline: Timeline,
    evidence: FieldEvidence,
    players: NDArray[np.int64],
    frames: NDArray[np.int64],
) -> NDArray[np.float64]:
    latest = np.searchsorted(
        timeline.frames, evidence.latest_refinement_frame[players, frames]
    )
    return np.asarray(
        np.maximum(0, timeline.time_s[latest] - timeline.time_s[frames]), np.float64
    )


def fixed_reprojection(
    clip: ReplayClip, motion: RefinedPlayerMotion
) -> NDArray[np.float64]:
    """Score supplied 2D points using the same mask for every configuration."""
    return fixed_point_residuals(
        clip.cameras, motion.joints_court, motion.state.mesh_valid,
        clip.observed_uv_px, clip.inputs.raw.inlier_views & clip.observed_uv_valid,
    )


def fixed_point_residuals(
    cameras: tuple[PinholeCamera, ...],
    joints_court: NDArray[np.float32],
    mesh_valid: NDArray[np.bool_],
    pixels: NDArray[np.floating],
    fixed: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Project onto the fixed visible input inliers in native pixels."""
    residual = np.full(fixed.shape, np.nan)
    for view, camera in enumerate(cameras):
        projected, front = camera.project(joints_court)
        use = fixed[:, :, view] & mesh_valid[..., None] & front
        residual[:, :, view][use] = np.linalg.norm(
            (projected - pixels[:, :, view])[use],
            axis=-1,
        )
    return residual


def _kinematics(
    heading: NDArray[np.float64],
    valid: NDArray[np.bool_],
    times: NDArray[np.float64],
    pairs: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    acceleration, jerk = np.full(valid.shape, np.nan), np.full(valid.shape, np.nan)
    for p, row in enumerate(valid):
        for start, stop in continuous_runs(row, pairs[p]):
            if stop - start < 3:
                continue
            t = times[start:stop]
            v = wrap(np.diff(heading[p, start:stop])) / np.diff(t)
            midpoint = (t[1:] + t[:-1]) / 2
            acc = np.diff(v) / np.diff(midpoint)
            acceleration[p, start + 1 : stop - 1] = acc
            acceler_time = (midpoint[1:] + midpoint[:-1]) / 2
            jerk[p, start + 2 : stop - 1] = np.diff(acc) / np.diff(acceler_time)
    return acceleration, jerk


def _turn_groups(clip: ReplayClip, minimum_projection: float) -> NDArray[np.int8]:
    """Use a centered displacement speed on the fixed saved heading timeline."""
    saved, support = clip.inputs.saved, clip.inputs.support
    time_s = support.timeline.time_s
    labels = np.zeros(saved.heading_valid.shape, np.int8)
    valid = saved.heading_valid & (
        np.linalg.norm(saved.rotation[..., :2, 2], axis=-1) >= minimum_projection
    )
    pairs = support.tracks.continuous_pairs(support.timeline)
    for p, row in enumerate(valid):
        for start, stop in continuous_runs(row, pairs[p]):
            t = time_s[start:stop]
            left = np.asarray(np.searchsorted(t, t - TURN_WINDOW_S / 2), dtype=np.int64)
            right = np.asarray(
                np.searchsorted(t, t + TURN_WINDOW_S / 2, side="right") - 1,
                dtype=np.int64,
            )
            use = right > left
            angle = np.unwrap(forward_angle(saved.rotation[p, start:stop]))
            speed = np.abs(angle[right[use]] - angle[left[use]]) / (
                t[right[use]] - t[left[use]]
            )
            labels[p, start + np.flatnonzero(use)] = np.where(
                speed >= TURN_SPEED_RAD_S, 2, 1
            )
    return labels


def natural_metrics(
    clip: ReplayClip,
    motion: RefinedPlayerMotion,
    *,
    heading_evaluator: HeadingEvaluator | None = None,
) -> dict[str, Any]:
    mesh, raw_mesh = motion.state.mesh_valid, clip.inputs.raw.mesh_valid
    timeline = motion.timeline
    lengths = np.array([b - a for row in mesh for a, b in runs(~row)], dtype=np.int64)
    pairs = motion.tracks.continuous_pairs(timeline)
    # The conditioning rule is fixed for the benchmark, including when a caller
    # uses a different filtering cutoff for the solver.
    minimum_projection = 0.10
    labels = _turn_groups(clip, minimum_projection)
    valid = (
        (labels > 0)
        & motion.state.heading.valid
        & (
            np.linalg.norm(motion.state.rotation[..., :2, 2], axis=-1)
            >= minimum_projection
        )
    )
    acc, jerk = _kinematics(motion.forward_heading_rad, valid, timeline.time_s, pairs)
    future = {}
    for name, evidence in (
        ("root", motion.state.root),
        ("heading", motion.state.heading),
        ("pose", motion.state.pose),
    ):
        p, f = np.nonzero(evidence.valid)
        delays = refinement_delays(timeline, evidence, p, f)
        future[name] = {**distribution(delays), "max": float(delays.max(initial=0))}
    return {
        "mesh_availability": {
            "denominator_kind": "selected_player_frames",
            "frames": int(mesh.size),
            "mesh_frames": int(mesh.sum()),
            "mesh_fraction": float(mesh.mean()) if mesh.size else None,
            "missing_frames": int((~mesh).sum()),
            "missing_episodes": {
                str(k): int(v)
                for k, v in zip(*np.unique(lengths, return_counts=True), strict=True)
            },
            "longest_missing_seconds": float(lengths.max(initial=0) / timeline.fps),
            "gained_mesh_frames": int((mesh & ~raw_mesh).sum()),
            "lost_mesh_frames": int((~mesh & raw_mesh).sum()),
        },
        "kinematics_grouping": {
            "reference": "saved_forward_heading",
            "window_s": TURN_WINDOW_S,
            "turn_speed_rad_s": TURN_SPEED_RAD_S,
            "minimum_forward_projection": minimum_projection,
        },
        "kinematics": {
            label: {
                "group_frames": int((labels == i).sum()),
                "angular_acceleration_abs_rad_s2": distribution(
                    np.abs(acc[labels == i])
                ),
                "angular_jerk_abs_rad_s3": distribution(np.abs(jerk[labels == i])),
            }
            for i, label in ((1, "still_or_slow"), (2, "turn"))
        },
        "additional_future_seconds": future,
        "geometry_heading": heading_evaluator(clip, motion)
        if heading_evaluator is not None
        else None,
    }


def reprojection_metrics(
    residual: NDArray[np.float64],
    common: NDArray[np.bool_],
    fixed_count: int,
) -> dict[str, Any]:
    return {
        "scope": "input_view_reprojection",
        "fixed_points": fixed_count,
        "missing_points": fixed_count - int(np.isfinite(residual).sum()),
        "valid_points_px": distribution(residual),
        "common_points_px": distribution(residual[common]),
    }
