"""Offline refinement of independently valid root, heading and articulation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.tennis_scene.player_motion_refinement.contracts import (
    FieldEvidence,
    GapRejection,
    GPConfig,
    Method,
    MotionState,
    Origin,
    RefinementConfig,
    Timeline,
    TrackSupport,
    source_breaks,
)
from src.tennis_scene.player_motion_refinement.heading import (
    MIN_AXIS_PROJECTION,
    continuous_runs,
    forward_angle,
    one_euro,
    runs,
    slerp,
    window_heading,
    wrap,
    z_rotation,
)
from src.utils.schema.player import COCO17_TORSO_TWIST_JOINTS


@dataclass(frozen=True)
class SavedState:
    root_m: NDArray[np.float32]
    rotation: NDArray[np.float64]
    local_pose: NDArray[np.float32]
    root_valid: NDArray[np.bool_]
    heading_valid: NDArray[np.bool_]
    pose_valid: NDArray[np.bool_]
    heading_uses_source_tilt: NDArray[np.bool_]


@dataclass(frozen=True)
class MotionSupport:
    timeline: Timeline
    tracks: TrackSupport
    support_views: NDArray[np.bool_]  # (P,T,V), input triangulation support
    heading_weight: NDArray[np.float64]  # (P,T), positive measurement weight
    scale: NDArray[np.float64]  # (P,), fixed over the clip


def heading_weights(
    inliers: NDArray[np.bool_],
    confidence: NDArray[np.float32],
    reprojection_px: NDArray[np.float32],
    sigma_px: float,
) -> NDArray[np.float64]:
    """Weight available torso evidence with confidence and reprojection quality."""
    inliers = inliers[..., COCO17_TORSO_TWIST_JOINTS]
    scores = confidence[..., COCO17_TORSO_TWIST_JOINTS]
    residual = reprojection_px[..., COCO17_TORSO_TWIST_JOINTS]
    terms = np.where(inliers, scores / (1 + (residual / sigma_px) ** 2), 0)
    # Some placed headings rely on other joints. Give these a small positive weight.
    count = inliers.sum(axis=(2, 3))
    return np.asarray(
        np.maximum(0.05, terms.sum(axis=(2, 3)) / np.maximum(count, 1)),
        np.float64,
    )


def _saved_evidence(
    valid: NDArray[np.bool_],
    support: MotionSupport,
    *,
    uses_body: bool = False,
    source_tilt: NDArray[np.bool_] | None = None,
) -> FieldEvidence:
    frame = np.broadcast_to(support.timeline.frames, valid.shape)
    anchors = np.broadcast_to(frame[..., None], (*valid.shape, 2))
    native = support.tracks.body_sample_frames
    latest = np.maximum(frame, native[..., 1]) if uses_body else frame
    method = np.full(valid.shape, Method.saved, np.uint8)
    if source_tilt is not None:
        if (source_tilt & (native[..., 0] < 0)).any():
            raise ValueError("Saved yaw needs a verified body sample for its tilt")
        method[source_tilt] = Method.yaw_with_source_tilt
        anchors = np.where(
            source_tilt[..., None],
            np.stack((np.minimum(frame, native[..., 0]), latest), axis=-1),
            anchors,
        )
    return FieldEvidence(
        valid.copy(),
        np.where(valid, Origin.observed_supported, Origin.unavailable).astype(np.uint8),
        np.where(valid, method, Method.unavailable).astype(np.uint8),
        np.where(valid, GapRejection.none, GapRejection.no_raw_state).astype(np.uint8),
        support.support_views & valid[..., None],
        np.where(valid[..., None], anchors, -1),
        np.where(valid, latest, -1),
        np.where(valid, frame, -1),
        np.zeros(valid.shape, np.int32),
        np.full(valid.shape, np.nan, np.float32),
    )


def _smooth_heading(
    state: MotionState,
    support: MotionSupport,
    pairs: NDArray[np.bool_],
    config: RefinementConfig,
) -> None:
    times = support.timeline.time_s
    frames = support.timeline.frames
    evidence = state.heading
    stable = evidence.valid & (
        np.linalg.norm(state.rotation[..., :2, 2], axis=-1)
        >= config.min_forward_projection
    )
    for player, eligible in enumerate(stable):
        for start, stop in continuous_runs(eligible, pairs[player]):
            if stop - start < 2:
                continue
            branch = slice(start, stop)
            rotation = state.rotation[player, branch]
            heading = forward_angle(rotation)
            if config.heading == "one_euro":
                adjusted = one_euro(heading, times[branch], config.one_euro)
                left: NDArray[np.int64] = np.zeros(stop - start, np.int64)
                right = np.arange(stop - start)
                method = Method.one_euro
            else:
                adjusted, left, right = window_heading(
                    heading,
                    times[branch],
                    support.heading_weight[player, branch],
                    config.window,
                )
                method = Method.heading_window
            change = wrap(adjusted - heading)
            time_indices = np.arange(stop - start)
            processed = (left != time_indices) | (right != time_indices)
            use = processed & (np.abs(change) > 1e-9)
            if use.any():
                corrected = np.flatnonzero(use) + start
                state.rotation[player, corrected] = (
                    z_rotation(change[use]) @ rotation[use]
                )
                evidence.origin[player, corrected] = Origin.corrected
            indices = np.flatnonzero(processed) + start
            evidence.method[player, indices] = method
            evidence.correction[player, indices] = np.where(use, change, 0)[processed]
            evidence.anchor_frames[player, indices, 0] = frames[start + left[processed]]
            evidence.anchor_frames[player, indices, 1] = frames[
                start + right[processed]
            ]
            evidence.latest_refinement_frame[player, indices] = frames[
                start + right[processed]
            ]
            # Native tilt can depend on a GVHMR sample between clip frames of the filter.
            latest = evidence.latest_source_frame[player, branch].copy()
            views = evidence.support_views[player, branch].copy()
            if config.heading == "one_euro":
                evidence.latest_source_frame[player, indices] = np.maximum.accumulate(
                    latest
                )[processed]
                evidence.support_views[player, indices] = np.logical_or.accumulate(
                    views, axis=0
                )[processed]
            else:
                for index, first, last in zip(
                    indices, left[processed], right[processed], strict=True
                ):
                    evidence.latest_source_frame[player, index] = latest[
                        first : last + 1
                    ].max()
                    evidence.support_views[player, index] = views[first : last + 1].any(
                        0
                    )


def _gap_rejection(
    support: MotionSupport,
    player: int,
    start: int,
    stop: int,
    max_frames: int,
    timeline_breaks: NDArray[np.bool_],
) -> GapRejection:
    tracks = support.tracks
    if start == 0 or stop == len(support.timeline.frames):
        return GapRejection.clip_edge
    if stop - start > max_frames:
        return GapRejection.gap_limit
    span = (player, slice(start - 1, stop + 1))
    if tracks.cut_before[start : stop + 1].any():
        return GapRejection.scene_cut
    if tracks.court_break_before[start : stop + 1].any():
        return GapRejection.court_discontinuity
    if timeline_breaks[start - 1 : stop].any():
        return GapRejection.source_discontinuity
    if tracks.exit_risk[span].any():
        return GapRejection.exit_risk
    identity = tracks.global_id[span]
    if (
        identity[0] < 0
        or (identity != identity[0]).any()
        or not tracks.track_present[span].all()
        or tracks.identity_ambiguous[span].any()
        or tracks.fragment_join[span].any()
    ):
        return GapRejection.identity
    segment, camera = tracks.body_segment[span], tracks.body_camera[span]
    if (
        segment[0] < 0
        or camera[0] < 0
        or (segment != segment[0]).any()
        or (camera != camera[0]).any()
    ):
        return GapRejection.body_segment
    if not np.isfinite(support.scale[player]) or support.scale[player] <= 0:
        return GapRejection.body_shape
    if not tracks.track_observed[player, [start - 1, stop]].all():
        return GapRejection.missing_anchor
    return GapRejection.none


def _gp_root(
    root: NDArray[np.float32],
    raw_valid: NDArray[np.bool_],
    times: NDArray[np.float64],
    pairs: NDArray[np.bool_],
    first: int,
    last: int,
    config: GPConfig,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Predict a residual about a linear bridge with noiseless gap endpoints."""
    left, right = first, last
    for _ in range(config.context_frames_per_side):
        if left > 0 and pairs[left - 1] and raw_valid[left - 1]:
            left -= 1
        if right + 1 < len(times) and pairs[right] and raw_valid[right + 1]:
            right += 1
    samples = np.r_[np.arange(left, first + 1), np.arange(last, right + 1)]
    time = times[samples]
    delta = (time[:, None] - time) / config.length_s
    covariance = np.exp(-0.5 * delta**2)
    noise = np.where(
        (samples == first) | (samples == last), 0, config.context_noise_ratio
    )
    covariance[np.diag_indices(len(samples))] += noise
    slope = (root[last].astype(np.float64) - root[first]) / (times[last] - times[first])
    mean = root[first] + (time - times[first])[:, None] * slope
    residual = root[samples] - mean
    residual[(samples == first) | (samples == last)] = 0
    target = times[first + 1 : last]
    cross = np.exp(-0.5 * ((target[:, None] - time) / config.length_s) ** 2)
    return root[first] + (target - times[first])[
        :, None
    ] * slope + cross @ np.linalg.solve(
        covariance,
        residual,
    ), samples


def _fill_field(
    state: MotionState,
    evidence: FieldEvidence,
    field: str,
    support: MotionSupport,
    pairs: NDArray[np.bool_],
    config: RefinementConfig,
    player: int,
    start: int,
    stop: int,
    *,
    mesh_gap_end: int,
) -> None:
    first, last = start - 1, stop
    times, frames = support.timeline.time_s, support.timeline.frames
    targets = np.arange(start, stop)
    fraction = (times[targets] - times[first]) / (times[last] - times[first])
    samples = np.asarray([first, last], np.int64)
    method = Method.slerp
    if field == "root":
        if config.gap == "gaussian_process":
            root, samples = _gp_root(
                state.root_m[player],
                evidence.origin[player] == Origin.observed_supported,
                times,
                pairs[player],
                first,
                last,
                config.gp,
            )
            method = Method.gaussian_process
        else:
            left, right = state.root_m[player, samples].astype(np.float64)
            root = left + fraction[:, None] * (right - left)
            method = Method.linear
        state.root_m[player, targets] = root
    elif field == "heading":
        left_rot, right_rot = state.rotation[player, samples]
        rotation = slerp(
            Rotation.from_matrix(left_rot),
            Rotation.from_matrix(right_rot),
            fraction,
        ).as_matrix()
        stable = (np.linalg.norm(rotation[:, :2, 0], axis=-1) > MIN_AXIS_PROJECTION) & (
            np.linalg.norm(rotation[:, :2, 2], axis=-1) > MIN_AXIS_PROJECTION
        )
        evidence.rejection[player, targets[~stable]] = GapRejection.degenerate_heading
        targets = targets[stable]
        state.rotation[player, targets] = rotation[stable]
    else:
        left_pose, right_pose = state.local_pose[player, samples]
        pose = slerp(
            Rotation.from_rotvec(left_pose.reshape(-1, 3)),
            Rotation.from_rotvec(right_pose.reshape(-1, 3)),
            fraction,
        ).as_rotvec()
        state.local_pose[player, targets] = pose.reshape(len(targets), -1)

    evidence.valid[player, targets] = True
    evidence.origin[player, targets] = Origin.interpolated
    evidence.method[player, targets] = method
    evidence.rejection[player, targets] = GapRejection.none
    evidence.anchor_frames[player, targets] = frames[[first, last]]
    # Eligibility uses the right mesh anchor even when this field recovers earlier.
    latest_refinement = max(
        frames[mesh_gap_end],
        frames[samples[-1]],
        evidence.latest_refinement_frame[player, samples].max(),
    )
    evidence.latest_refinement_frame[player, targets] = latest_refinement
    evidence.latest_source_frame[player, targets] = max(
        latest_refinement,
        evidence.latest_source_frame[player, samples].max(),
    )
    evidence.support_views[player, targets] = evidence.support_views[
        player, samples
    ].any(0)


def _fill_gaps(
    state: MotionState,
    support: MotionSupport,
    pairs: NDArray[np.bool_],
    config: RefinementConfig,
) -> None:
    timeline_breaks = source_breaks(support.timeline)
    maximum = round(config.gap_limit_s * support.timeline.fps)
    for player, mesh_valid in enumerate(state.mesh_valid):
        for start, stop in runs(~mesh_valid):
            rejection = _gap_rejection(
                support, player, start, stop, maximum, timeline_breaks
            )
            for field, evidence in (
                ("root", state.root),
                ("heading", state.heading),
                ("pose", state.pose),
            ):
                for left, right in runs(~evidence.valid[player, start:stop]):
                    f, end = start + left, start + right
                    evidence.missing_frames[player, f:end] = end - f
                    if rejection != GapRejection.none:
                        evidence.rejection[player, f:end] = rejection
                    else:
                        _fill_field(
                            state,
                            evidence,
                            field,
                            support,
                            pairs,
                            config,
                            player,
                            f,
                            end,
                            mesh_gap_end=stop,
                        )


def refine_state(
    saved: SavedState,
    support: MotionSupport,
    config: RefinementConfig,
) -> MotionState:
    """Build an independent motion state using the original clip time and masks."""
    physical_heading = saved.heading_valid & (
        np.linalg.norm(saved.rotation[..., :2, 2], axis=-1) > MIN_AXIS_PROJECTION
    )
    heading = _saved_evidence(
        physical_heading,
        support,
        uses_body=True,
        source_tilt=saved.heading_uses_source_tilt & physical_heading,
    )
    heading.rejection[saved.heading_valid & ~physical_heading] = (
        GapRejection.degenerate_heading
    )
    state = MotionState(
        np.where(saved.root_valid[..., None], saved.root_m, 0),
        np.where(physical_heading[..., None, None], saved.rotation, 0),
        np.where(saved.pose_valid[..., None], saved.local_pose, 0),
        _saved_evidence(saved.root_valid, support),
        heading,
        _saved_evidence(saved.pose_valid, support, uses_body=True),
    )
    pairs = support.tracks.continuous_pairs(support.timeline)
    if config.heading != "saved":
        _smooth_heading(state, support, pairs, config)
    if config.gap != "none":
        _fill_gaps(state, support, pairs, config)
    else:
        for evidence in (state.root, state.heading, state.pose):
            for player, row in enumerate(evidence.valid):
                for start, stop in runs(~row):
                    evidence.missing_frames[player, start:stop] = stop - start
    return state
