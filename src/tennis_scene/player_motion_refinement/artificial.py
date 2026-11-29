"""Evaluate recovery towards the original estimates after fixed corruptions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.tennis_scene.player_motion_refinement.contracts import (
    MotionState,
    RefinementConfig,
)
from src.tennis_scene.player_motion_refinement.geometry import MeshGeometry, geometry_at
from src.tennis_scene.player_motion_refinement.heading import (
    continuous_runs,
    wrap,
    z_rotation,
)
from src.tennis_scene.player_motion_refinement.metrics import (
    distribution,
    refinement_delays,
)
from src.tennis_scene.player_motion_refinement.refine import (
    MotionSupport,
    SavedState,
    refine_state,
)
from src.tennis_scene.player_motion_refinement.v5_replay import ReplayClip

GAP_FRAMES = (1, 3, 6, 12, 30)
CONTEXT_FRAMES = 6
WINDOW_FRAMES = max(GAP_FRAMES) + 2 + 2 * CONTEXT_FRAMES
DEFAULT_SEED = 2743


@dataclass(frozen=True)
class Window:
    player: int
    start: int
    stop: int


def artificial_windows(clip: ReplayClip) -> tuple[Window, ...]:
    """D0's fixed high-quality window rule, before the geometry-reference subset."""
    inputs = clip.inputs
    raw, saved, support = inputs.raw, inputs.saved, inputs.support
    base = (
        raw.mesh_valid
        & support.tracks.track_observed
        & (clip.observed_uv_valid.any(-1).sum(-1) >= 3)
        & (raw.observed_coco17_valid.sum(-1) >= 13)
        & (raw.mesh_reprojection_px <= 30)
        & (np.linalg.norm(saved.rotation[..., :2, 2], axis=-1) >= 0.10)
    )
    windows: list[Window] = []
    pairs = support.tracks.continuous_pairs(support.timeline)
    for player, row in enumerate(base):
        for start, stop in continuous_runs(row, pairs[player]):
            windows.extend(
                Window(player, frame, frame + WINDOW_FRAMES)
                for frame in range(start, stop - WINDOW_FRAMES + 1, WINDOW_FRAMES)
            )
    return tuple(windows)


def _window_inputs(
    clip: ReplayClip, window: Window
) -> tuple[SavedState, MotionSupport]:
    saved, support = clip.inputs.saved, clip.inputs.support
    time = slice(window.start, window.stop)
    p = slice(window.player, window.player + 1)
    section = (p, time)
    tracks, timeline = support.tracks, support.timeline
    return SavedState(
        saved.root_m[section],
        saved.rotation[section],
        saved.local_pose[section],
        saved.root_valid[section],
        saved.heading_valid[section],
        saved.pose_valid[section],
        saved.heading_uses_source_tilt[section],
    ), MotionSupport(
        replace(
            timeline,
            frames=timeline.frames[time],
            time_s=timeline.time_s[time],
            source_frames=timeline.source_frames[time],
        ),
        replace(
            tracks,
            global_id=tracks.global_id[section],
            track_observed=tracks.track_observed[section],
            track_present=tracks.track_present[section],
            identity_ambiguous=tracks.identity_ambiguous[section],
            fragment_join=tracks.fragment_join[section],
            exit_risk=tracks.exit_risk[section],
            body_segment=tracks.body_segment[section],
            body_camera=tracks.body_camera[section],
            body_sample_frames=tracks.body_sample_frames[section],
            cut_before=tracks.cut_before[time],
            court_break_before=tracks.court_break_before[time],
        ),
        support.support_views[section],
        support.heading_weight[section],
        support.scale[p],
    )


def _corrupt(saved: SavedState, kind: str, targets: slice, sign: int) -> SavedState:
    if kind in ("heading_spike", "heading_reversal"):
        angle = np.pi / 2 if kind == "heading_spike" else np.pi
        rotation = saved.rotation.copy()
        rotation[0, targets] = (
            z_rotation(np.array([sign * angle])) @ rotation[0, targets]
        )
        return replace(saved, rotation=rotation)
    root, heading, pose = (
        saved.root_valid.copy(),
        saved.heading_valid.copy(),
        saved.pose_valid.copy(),
    )
    if kind == "all_missing":
        root[:, targets] = False
    if kind in ("heading_missing", "all_missing"):
        heading[:, targets] = False
    if kind in ("pose_missing", "all_missing"):
        pose[:, targets] = False
    return replace(saved, root_valid=root, heading_valid=heading, pose_valid=pose)


def _jumps(
    root: NDArray[np.float32],
    rotation: NDArray[np.float64],
    root_valid: NDArray[np.bool_],
    heading_valid: NDArray[np.bool_],
    time_s: NDArray[np.float64],
    first: int,
    stop: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    speed_jumps, turn_jumps = np.full(2, np.nan), np.full(2, np.nan)
    for side, indices in enumerate(
        (np.arange(first - 2, first + 1), np.arange(stop - 1, stop + 2))
    ):
        dt = np.diff(time_s[indices])
        if root_valid[indices].all():
            velocities = np.diff(root[indices], axis=0) / dt[:, None]
            speed_jumps[side] = np.linalg.norm(velocities[1] - velocities[0])
        if heading_valid[indices].all():
            rotations = rotation[indices]
            increment = Rotation.from_matrix(
                rotations[1:] @ rotations[:-1].swapaxes(-2, -1)
            )
            velocities_rot = increment.as_rotvec() / dt[:, None]
            turn_jumps[side] = np.linalg.norm(velocities_rot[1] - velocities_rot[0])
    return speed_jumps, turn_jumps


def _score(
    saved: SavedState,
    state: MotionState,
    saved_joints: NDArray[np.float32],
    vertices: NDArray[np.float32],
    betas: NDArray[np.float32],
    support: MotionSupport,
    geometry: MeshGeometry,
    start: int,
    stop: int,
) -> dict[str, NDArray[np.float64]]:
    targets = np.arange(start, stop)
    root = targets[state.root.valid[0, targets]]
    head = targets[state.heading.valid[0, targets]]
    meshes = targets[state.mesh_valid[0, targets]]
    _, joints = geometry_at(
        state,
        vertices,
        betas,
        support.scale,
        geometry,
        np.zeros_like(meshes),
        meshes,
    )
    rm = state.rotation[0, head]
    relative = rm @ saved.rotation[0, head].swapaxes(-2, -1)
    angular = Rotation.from_matrix(relative).magnitude() if len(head) else np.empty(0)
    speed_jump, turn_jump = _jumps(
        state.root_m[0],
        state.rotation[0],
        state.root.valid[0],
        state.heading.valid[0],
        support.timeline.time_s,
        start,
        stop,
    )
    raw_speed, raw_turn = _jumps(
        saved.root_m[0],
        saved.rotation[0],
        saved.root_valid[0],
        saved.heading_valid[0],
        support.timeline.time_s,
        start,
        stop,
    )
    return {
        "root_error_m": np.asarray(
            np.linalg.norm(state.root_m[0, root] - saved.root_m[0, root], axis=-1),
            np.float64,
        ),
        "root_rotation_error_rad": np.asarray(angular, np.float64),
        "heading_error_rad": np.abs(
            wrap(
                np.arctan2(rm[:, 1, 2], rm[:, 0, 2])
                - np.arctan2(
                    saved.rotation[0, head, 1, 2], saved.rotation[0, head, 0, 2]
                ),
            )
        ),
        "coco17_error_m": np.asarray(
            np.linalg.norm(joints - saved_joints[meshes], axis=-1).ravel(), np.float64
        ),
        "boundary_velocity_jump_m_s": speed_jump,
        "boundary_angular_velocity_jump_rad_s": turn_jump,
        "boundary_velocity_jump_difference_m_s": speed_jump - raw_speed,
        "boundary_angular_velocity_jump_difference_rad_s": turn_jump - raw_turn,
    }


def artificial_metrics(
    clip: ReplayClip,
    geometry: MeshGeometry,
    config: RefinementConfig,
    windows: tuple[Window, ...],
    seed: int,
) -> dict[str, Any]:
    """Run 17 deterministic corruption cases per window on bare motion states."""
    aggregated: dict[str, dict[str, list[NDArray[np.float64]]]] = {}
    results: list[dict[str, Any]] = []
    cases = tuple(
        (kind, length)
        for kind in ("heading_missing", "pose_missing", "all_missing")
        for length in GAP_FRAMES
    ) + (("heading_spike", 1), ("heading_reversal", 1))
    for window in windows:
        saved, support = _window_inputs(clip, window)
        player_id = int(clip.inputs.player_ids[window.player])
        key = f"{seed}:{support.timeline.clip_id}:{player_id}:{window.start}"
        sign = (-1, 1)[sha256(key.encode()).digest()[0] % 2]
        start = CONTEXT_FRAMES + 1
        vertices = clip.inputs.saved_vertices[
            window.player : window.player + 1, window.start : window.stop
        ]
        betas = clip.inputs.betas[window.player : window.player + 1]
        saved_joints = geometry.court_joints(
            vertices[0], saved.rotation[0], saved.root_m[0]
        )
        for kind, count in cases:
            stop = start + count
            corrupted = _corrupt(saved, kind, slice(start, stop), sign)
            state = refine_state(corrupted, support, config)
            scores = _score(
                saved,
                state,
                saved_joints,
                vertices,
                betas,
                support,
                geometry,
                start,
                stop,
            )
            group = f"{kind}/{count}"
            series = aggregated.setdefault(group, {})
            test = slice(start, stop)
            for field, evidence in (
                ("root", state.root),
                ("heading", state.heading),
                ("pose", state.pose),
            ):
                scores[f"{field}_available"] = evidence.valid[0, test].astype(
                    np.float64
                )
                eligible = start + np.flatnonzero(evidence.valid[0, test])
                scores[f"{field}_additional_future_s"] = refinement_delays(
                    support.timeline,
                    evidence,
                    np.zeros_like(eligible),
                    eligible,
                )
            scores["mesh_available"] = state.mesh_valid[0, test].astype(np.float64)
            for metric, values in scores.items():
                series.setdefault(metric, []).append(values)
            results.append(
                {
                    "case": group,
                    "raw_player_id": player_id,
                    "window_start": window.start,
                    "window_stop": window.stop,
                    "injection_frames": [window.start + start, window.start + stop],
                    "injected_duration_s": count / support.timeline.fps,
                    "heading_sign": sign
                    if kind.startswith(("heading_spike", "heading_reversal"))
                    else None,
                    "mesh_available_frames": int(state.mesh_valid[0, test].sum()),
                }
            )
    return {
        "reference": "original_estimate_recovery_agreement",
        "injection_stage": "after_scene_and_hmr_before_refinement",
        "seed": seed,
        "gap_frames": list(GAP_FRAMES),
        "window_frames": WINDOW_FRAMES,
        "context_frames_per_side": CONTEXT_FRAMES,
        "windows": len(windows),
        "cases": results,
        "groups": {
            group: {
                "case_count": len(metrics["mesh_available"]),
                "coverage": {
                    metric: {
                        "available": int(values.sum()),
                        "target_frames": int(values.size),
                    }
                    for metric, parts in metrics.items()
                    if metric.endswith("_available")
                    for values in [np.concatenate(parts)]
                },
                "distributions": {
                    metric: distribution(np.concatenate(parts))
                    for metric, parts in metrics.items()
                    if not metric.endswith("_available")
                },
                "maximum_additional_future_s": {
                    metric.removesuffix("_additional_future_s"): float(
                        max(part.max(initial=0) for part in parts)
                    )
                    for metric, parts in metrics.items()
                    if metric.endswith("_additional_future_s")
                },
            }
            for group, metrics in aggregated.items()
        },
    }
