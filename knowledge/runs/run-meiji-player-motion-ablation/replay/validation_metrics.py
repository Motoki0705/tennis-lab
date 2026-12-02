"""Annotation-free metrics for the frozen validation replay only."""

from collections import Counter
from dataclasses import replace

import numpy as np

from src.tennis_scene.evaluation.body_placement.stages import (
    face_signed_heading,
    rotation_distance,
    torso_direction,
)
from src.tennis_scene.player_motion_refinement.artificial import (
    _corrupt,
    _window_inputs,
)
from src.tennis_scene.player_motion_refinement.contracts import Origin, source_breaks
from src.tennis_scene.player_motion_refinement.heading import (
    continuous_runs,
    runs,
    wrap,
)
from src.tennis_scene.player_motion_refinement.metrics import distribution
from src.tennis_scene.player_motion_refinement.refine import refine_state


def heading_reference(clip):
    """One adapter to replace with #2871's angles, score mask and join keys."""
    raw = clip.inputs.raw
    tracks = clip.inputs.support.tracks
    xyz, measured = raw.observed_coco17, raw.observed_coco17_valid
    torso = torso_direction(xyz, measured)
    direction, valid = face_signed_heading(xyz, measured, torso)
    angle = np.arctan2(direction[..., 1], direction[..., 0])
    count = raw.inlier_views.sum(axis=2)
    confidence = np.where(raw.inlier_views, raw.confidence, 0).sum(axis=2)
    squared = np.where(raw.inlier_views, raw.reprojection_px**2, 0).sum(axis=2)
    point = (
        measured & (count >= 2) & (confidence >= 0.50 * count) & (squared <= 64 * count)
    )
    face = [0, 3, 4]
    face_views = raw.inlier_views[..., face].all(axis=-1).sum(axis=-1)
    width = np.linalg.norm(xyz[..., [6, 12], :2] - xyz[..., [5, 11], :2], axis=-1)
    side_agreement = np.sum(torso.pelvis_xy * torso.chest_xy, axis=-1)
    strong = (
        valid
        & (width >= 0.12).all(axis=-1)
        & (side_agreement >= np.cos(np.deg2rad(35)))
        & (face_views >= 2)
        & point[..., [0, 3, 4, 5, 6, 11, 12]].all(axis=-1)
        & tracks.track_observed
        & ~tracks.identity_ambiguous
        & ~tracks.fragment_join
    )
    return angle, strong


def physical_heading(motion):
    return np.where(
        motion.state.heading.valid
        & (np.linalg.norm(motion.state.rotation[..., :2, 2], axis=-1) >= 0.10),
        motion.forward_heading_rad,
        np.nan,
    )


def error_deg(heading, reference):
    return np.abs(np.rad2deg(wrap(heading - reference)))


def smooth(angle):
    unwrapped = np.unwrap(angle)
    padded = np.pad(unwrapped, 2, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, 5), axis=1)


def signed_peak(trajectory, time, direction, stride):
    speed = (
        direction
        * (trajectory[stride:] - trajectory[:-stride])
        / (time[stride:] - time[:-stride])
    )
    peak = int(np.argmax(speed))
    return float((time[peak] + time[peak + stride]) / 2), float(speed[peak])


def strong_turns(reference, strong, pairs, time, fps):
    steps = round(0.30 * fps)
    stride = max(1, round(0.05 * fps))
    selected = []
    for p, row in enumerate(strong):
        candidates = []
        for start, stop in continuous_runs(row, pairs[p]):
            raw_angle = reference[p, start:stop]
            if len(raw_angle) <= steps:
                continue
            trajectory = smooth(raw_angle)
            for offset in range(len(raw_angle) - steps):
                part = slice(offset, offset + steps + 1)
                window = trajectory[part]
                total = window[-1] - window[0]
                if abs(total) < np.deg2rad(45):
                    continue
                if abs(total) < 0.8 * np.abs(np.diff(window)).sum():
                    continue
                if np.abs(wrap(np.diff(raw_angle[part]))).max() > np.deg2rad(25):
                    continue
                first, end = start + part.start, start + part.stop
                peak_s, peak_v = signed_peak(
                    window, time[first:end], np.sign(total), stride
                )
                candidates.append((abs(total), first, end, total, peak_s, peak_v))
        occupied = np.zeros(len(time), bool)
        for _, first, end, total, peak_s, peak_v in sorted(
            candidates, key=lambda v: (-v[0], v[1])
        ):
            if occupied[first:end].any():
                continue
            occupied[first:end] = True
            selected.append((p, first, end, total, peak_s, peak_v, stride))
    return selected


def turn_following(motion, heading, turns):
    scores = []
    for p, first, end, total, gt_peak, gt_speed, stride in turns:
        observed = heading[p, first:end]
        record = {
            "player": int(motion.player_ids[p]),
            "start": first,
            "stop": end,
            "reference_amplitude_deg": float(np.rad2deg(total)),
            "reference_peak_s": gt_peak,
        }
        if not np.isfinite(observed).all():
            scores.append({**record, "available": False})
            continue
        trajectory = smooth(observed)
        timestamp = motion.timeline.time_s[first:end]
        peak, velocity = signed_peak(trajectory, timestamp, np.sign(total), stride)
        scores.append(
            {
                **record,
                "available": True,
                "peak_offset_s": peak - gt_peak,
                "amplitude_ratio": float((trajectory[-1] - trajectory[0]) / total),
                "speed_ratio": velocity / gt_speed,
            }
        )
    return scores


def opposite_episodes(heading, reference, strong, pairs, fps, player_ids):
    errors = error_deg(heading, reference)
    usable = strong & np.isfinite(heading)
    candidates = []
    context = round(0.15 * fps)
    for p, player in enumerate(player_ids):
        for a, b in continuous_runs(usable[p], pairs[p]):
            for left, right in runs(errors[p, a:b] >= 135):
                start, stop = a + left, a + right
                before = np.flatnonzero(
                    errors[p, max(a, start - context) : start] <= 40
                )
                after = np.flatnonzero(errors[p, stop : min(b, stop + context)] <= 40)
                l = max(a, start - context) + int(before[-1]) if len(before) else start
                r = stop + int(after[0]) if len(after) else stop - 1
                stable = np.ptp(np.unwrap(reference[p, l : r + 1])) <= np.deg2rad(45)
                step = (
                    error_deg(heading[p, start - 1], heading[p, start])
                    if start > a
                    else 0
                )
                candidates.append(
                    {
                        "player": int(player),
                        "start": start,
                        "stop": stop,
                        "seconds": (stop - start) / fps,
                        "max_error_deg": float(errors[p, start:stop].max()),
                        "max_ref_sweep_deg": float(
                            np.rad2deg(np.ptp(np.unwrap(reference[p, l : r + 1])))
                        ),
                        "acute_entry_deg": float(step),
                        "support_flanks": int(bool(len(before)))
                        + int(bool(len(after))),
                        "sustained_reversal_candidate": bool(
                            stop - start >= 2 and len(before) and stable and step >= 105
                        ),
                    }
                )
    return candidates


def review_d0_jumps(motion, heading, reference, strong, episodes, reference_table):
    rows = []
    tracks = motion.tracks
    for episode in episodes:
        if episode["class"] == "01_wrap_only":
            continue
        p = episode["player_index"]
        if motion.player_ids[p] != episode["player"]:
            raise ValueError("D0 candidate's raw player ID differs from replay")
        a, b = episode["span_for_measurement"]
        span = slice(a, b + 1)
        endpoint = [a, b]
        angles = heading[p, endpoint]
        joined = np.ptp(tracks.body_segment[p, span]) != 0
        geometry_available = strong[p, endpoint]
        error = error_deg(angles, reference[p, endpoint])
        ref_step = error_deg(reference[p, b], reference[p, a])
        supported = bool(geometry_available.all())
        rows.append(
            {
                "player": episode["player"],
                "start": episode["start"],
                "stop": episode["stop"],
                "span_for_measurement": endpoint,
                "raw_change_deg": episode["change_deg"],
                "raw_so3_deg": episode["so3_deg"],
                "configuration_heading_change_deg": finite(
                    error_deg(angles[0], angles[1])
                ),
                "configuration_so3_deg": finite(
                    np.rad2deg(
                        rotation_distance(
                            np.where(
                                np.isfinite(angles[0]),
                                motion.state.rotation[p, a],
                                np.nan,
                            ),
                            np.where(
                                np.isfinite(angles[1]),
                                motion.state.rotation[p, b],
                                np.nan,
                            ),
                        )
                    )
                ),
                "strong_at_endpoints": geometry_available.tolist(),
                "strong_frames_in_measurement_span": int(strong[p, span].sum()),
                "reference_change_deg": finite(ref_step) if supported else None,
                "endpoint_errors_deg": [
                    finite(v) if ok else None
                    for v, ok in zip(error, geometry_available)
                ],
                "geometry_basic_at_endpoints": np.isfinite(
                    reference[p, endpoint]
                ).tolist(),
                "body_segment_changed": bool(joined),
                "identity_ambiguous": bool(tracks.identity_ambiguous[p, span].any()),
                "missing_mesh_in_span": bool((~motion.raw.mesh_valid[p, span]).any()),
                "d0_lr_suspect_at_endpoints": reference_table["lr_suspect"][
                    p, endpoint
                ].tolist(),
                "source_recording_frames": motion.timeline.source_frames[
                    endpoint
                ].tolist(),
            }
        )
    return rows


def finite(value):
    return float(value) if np.isfinite(value) else None


def audit_gaps(motion, d0, raw_gaps):
    tracks = motion.tracks
    raw_mesh = motion.raw.mesh_valid
    boundary = source_breaks(motion.timeline)
    counts = Counter()
    episodes = []
    fields = (motion.state.root, motion.state.heading, motion.state.pose)
    interpolated = np.logical_or.reduce(
        [f.origin == Origin.interpolated for f in fields]
    )
    for raw in raw_gaps:
        p, a, b = (raw[k] for k in ("player_index", "start", "stop"))
        if raw["player"] != motion.player_ids[p] or raw_mesh[p, a:b].any():
            raise ValueError("D0 gap and replay mesh do not agree")
        use = interpolated[p, a:b]
        gained = motion.state.mesh_valid[p, a:b]
        if not use.any():
            continue
        span = slice(max(0, a - 1), b + 1)
        ids = d0["global_id"][p, span]
        seg = tracks.body_segment[p, span]
        camera = tracks.body_camera[p, span]
        checks = {
            "wrong_or_ambiguous_v5_identity": bool(
                (ids < 0).any()
                or np.ptp(ids) != 0
                or d0["ambiguous"][p, span].any()
                or d0["fragment_join"][p, span].any()
            ),
            "exit_geometry_proxy": bool(d0["exit_proxy"][p, span].any()),
            "no_tracking_observation_in_span": not bool(
                tracks.track_observed[p, span].all()
            ),
            "body_segment_or_camera_boundary": bool(
                (seg < 0).any()
                or np.ptp(seg) != 0
                or (camera < 0).any()
                or np.ptp(camera) != 0
            ),
            "cut_court_or_source_boundary": bool(
                tracks.cut_before[a : b + 1].any()
                or tracks.court_break_before[a : b + 1].any()
                or boundary[max(0, a - 1) : b].any()
            ),
            "edge_or_length_limit": a == 0
            or b == raw_mesh.shape[1]
            or b - a > round(motion.config.gap_limit_s * motion.timeline.fps),
        }
        if any(checks.values()):
            counts["any_episode"] += 1
        for name, hit in checks.items():
            counts[name] += int(hit)
        episodes.append(
            {
                "player": int(motion.player_ids[p]),
                "start": a,
                "stop": b,
                "gained_mesh_frames": int(gained.sum()),
                "interpolated_frames": int(use.sum()),
                "prohibited": checks,
                "d0_causes": raw["cause_frames"],
            }
        )
    counts["interpolated_outside_saved_gap_frames"] = int(
        (interpolated & raw_mesh).sum()
    )
    detected = sum(ep["interpolated_frames"] for ep in episodes)
    if detected + counts["interpolated_outside_saved_gap_frames"] != interpolated.sum():
        raise ValueError("D0 gap audit does not account for every interpolated frame")
    return {"counts": dict(counts), "episodes": episodes}


def check_prohibited(clip, window, config):
    saved, context = _window_inputs(clip, window)
    blocked = {}
    for reason, column in (
        ("wrong_id", "global_id"),
        ("exit_or_unobserved", "exit_risk"),
        ("body_segment", "body_segment"),
        ("cut", "cut_before"),
        ("court_break", "court_break_before"),
    ):
        state = _corrupt(saved, "all_missing", slice(7, 10), 1)
        value = getattr(context.tracks, column).copy()
        if value.ndim == 1:
            value[8] = True
        else:
            value[0, 8] = int(value[0, 8]) + 1
        modified = replace(context, tracks=replace(context.tracks, **{column: value}))
        outcome = refine_state(state, modified, config)
        blocked[reason] = int(outcome.mesh_valid[0, 7:10].sum())
    for reason, a, b in (("edge", 0, 3), ("over_limit", 7, 37)):
        outcome = refine_state(
            _corrupt(saved, "all_missing", slice(a, b), 1), context, config
        )
        blocked[reason] = int(outcome.mesh_valid[0, a:b].sum())
    return blocked


def summarize_turns(events):
    valid = [e for e in events if e["available"]]
    return {
        "eligible": len(events),
        "available": len(valid),
        "absolute_peak_offset_s": distribution(
            np.array([abs(e["peak_offset_s"]) for e in valid])
        ),
        "signed_peak_offset_s": distribution(
            np.array([e["peak_offset_s"] for e in valid])
        ),
        "amplitude_ratio": distribution(
            np.array([e["amplitude_ratio"] for e in valid])
        ),
        "abs_amplitude_ratio_error": distribution(
            np.array([abs(e["amplitude_ratio"] - 1) for e in valid])
        ),
        "speed_ratio": distribution(np.array([e["speed_ratio"] for e in valid])),
        "amplitude_below_0_80": sum(e["amplitude_ratio"] < 0.8 for e in valid),
        "amplitude_below_0_90": sum(e["amplitude_ratio"] < 0.9 for e in valid),
    }
