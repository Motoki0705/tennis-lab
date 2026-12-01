"""Validation-only severe heading errors and the twelve D0 jump windows."""

import numpy as np

from src.tennis_scene.player_motion_refinement.heading import (
    continuous_runs,
    forward_angle,
    wrap,
)
from src.tennis_scene.player_motion_refinement.refine import refine_state
from summarize_validation import BOOTSTRAP_SEED, REPLICATES, experiment
from validation_metrics import error_deg, finite, heading_reference

THRESHOLDS_DEG = (90, 135)
SETTLE_SECONDS = 0.20
SAME_HEADING_DEG = 10.0


def heading_for(inputs, config):
    state = refine_state(inputs.saved, inputs.support, config)
    horizontal = np.linalg.norm(state.rotation[..., :2, 2], axis=-1)
    return np.where(
        state.heading.valid & (horizontal >= 0.10),
        forward_angle(state.rotation),
        np.nan,
    )


def shortest_motion_width(movement):
    """Shortest contiguous set of steps covering 90% of absolute yaw motion."""
    if not np.isfinite(movement).all():
        return None
    cumulative = np.r_[0.0, np.cumsum(movement)]
    if cumulative[-1] <= 1e-9:
        return 0
    goal = 0.9 * cumulative[-1]
    starts = np.flatnonzero(cumulative[:-1] <= cumulative[-1] - goal)
    ends = np.searchsorted(cumulative, cumulative[starts] + goal)
    return int(np.min(ends - starts))


def step_stats(heading, links, start, stop):
    changes = np.abs(np.rad2deg(wrap(np.diff(heading[start:stop]))))
    changes[~links[start : stop - 1]] = np.nan
    valid = np.isfinite(changes)
    return {
        "observed_steps": int(valid.sum()),
        "missing_steps": len(changes) - int(valid.sum()),
        "maximum_step_deg": float(changes[valid].max()) if valid.any() else None,
        "motion_width_90_frames": shortest_motion_width(changes),
    }


def count_errors(error, common, pairs, ids, fps, threshold):
    bad = common & (error >= threshold)
    episodes = [
        {"player": int(ids[p]), "start": start, "stop": stop}
        for p, keep in enumerate(bad)
        for start, stop in continuous_runs(keep, pairs[p])
    ]
    frames = sum(episode["stop"] - episode["start"] for episode in episodes)
    if frames != int(bad.sum()):
        raise ValueError("Heading episodes do not account for all frames")
    return {
        "frames": frames,
        "episodes": len(episodes),
        "seconds": frames / fps,
        "intervals": episodes,
    }


def jump_rows(clip, cases, headings, reference, strong):
    inputs = clip.inputs
    timeline, tracks = inputs.support.timeline, inputs.support.tracks
    raw_mesh = inputs.raw.mesh_valid
    # Preserve an ambiguous track's measured steps for diagnosis, flagging them below.
    # A missing mesh, segment change or source time discontinuity breaks the step.
    physical_pairs = (
        raw_mesh[:, 1:]
        & raw_mesh[:, :-1]
        & (tracks.body_segment[:, 1:] == tracks.body_segment[:, :-1])
        & (tracks.body_camera[:, 1:] == tracks.body_camera[:, :-1])
        & (np.diff(timeline.source_frames, axis=0) == 1).all(axis=1)[None, :]
    )
    rows = []
    for case in cases:
        p = int(np.searchsorted(inputs.player_ids, case["player"]))
        if inputs.player_ids[p] != case["player"]:
            raise ValueError("D0 jump identity differs from replay")
        start, stop = case["start"], case["stop"]
        first, last = case["span_for_measurement"]
        if not 0 <= start <= first < last < stop <= len(timeline.frames):
            raise ValueError("Invalid D0 jump window")
        endpoint_support = strong[p, [first, last]]
        if endpoint_support.tolist() != case["strong_at_endpoints"]:
            raise ValueError("D0 jump support differs from turn 1")
        limit = min(
            len(timeline.frames) - 1, stop - 1 + round(SETTLE_SECONDS * timeline.fps)
        )
        next_starts = [
            other["start"]
            for other in cases
            if other["player"] == case["player"] and other["start"] >= stop
        ]
        if next_starts:
            limit = min(limit, min(next_starts) - 1)
        settle = stop - 1
        while settle < limit and physical_pairs[p, settle]:
            settle += 1
        ambiguous = bool(tracks.identity_ambiguous[p, start : settle + 1].any())
        direct = {}
        for name, angles in headings.items():
            angle = np.where(raw_mesh[p], angles[p], np.nan)
            span = step_stats(angle, physical_pairs[p], start, stop)
            expanded = step_stats(angle, physical_pairs[p], start, settle + 1)
            baseline = np.where(raw_mesh[p], headings["E0"][p], np.nan)
            endpoints = [
                finite(error_deg(angle[frame], reference[p, frame])) if use else None
                for frame, use in zip((first, last), endpoint_support, strict=True)
            ]
            direct[name] = {
                **span,
                "expanded_maximum_step_deg": expanded["maximum_step_deg"],
                "expanded_motion_width_90_frames": expanded["motion_width_90_frames"],
                "net_change_deg_at_d0_endpoints": finite(
                    np.rad2deg(wrap(angle[last] - angle[first]))
                ),
                "settled_net_change_deg": finite(
                    np.rad2deg(wrap(angle[settle] - angle[start]))
                ),
                "entry_delta_from_E0_deg": finite(
                    error_deg(angle[start], baseline[start])
                ),
                "settled_delta_from_E0_deg": finite(
                    error_deg(angle[settle], baseline[settle])
                ),
                "endpoint_errors_deg": endpoints,
            }
        base = direct["E0"]
        for entry in direct.values():
            peak = entry["expanded_maximum_step_deg"]
            width = entry["expanded_motion_width_90_frames"]
            agree = (
                entry["entry_delta_from_E0_deg"],
                entry["settled_delta_from_E0_deg"],
            )
            entry["smaller_peak_wider_motion_same_endpoints"] = bool(
                not ambiguous
                and peak is not None
                and base["expanded_maximum_step_deg"] is not None
                and peak < base["expanded_maximum_step_deg"] - 1e-6
                and width is not None
                and base["expanded_motion_width_90_frames"] is not None
                and width > base["expanded_motion_width_90_frames"]
                and all(v is not None and v <= SAME_HEADING_DEG for v in agree)
            )
        rows.append(
            {
                **case,
                "settling_frame": settle,
                "window_identity_ambiguous": ambiguous,
                "recovery": direct,
            }
        )
    return rows


def measure(clip, archive, cases, configs):
    inputs = clip.inputs
    new_ref, new_strong = heading_reference(clip)
    reference, strong, common = (
        archive[key] for key in ("reference_rad", "reference_strong", "heading_common")
    )
    np.testing.assert_allclose(reference, new_ref, atol=1e-12, rtol=0, equal_nan=True)
    np.testing.assert_array_equal(strong, new_strong)
    headings = {name: heading_for(inputs, config) for name, config in configs.items()}
    np.testing.assert_allclose(
        headings["E0"], archive["heading_E0"], atol=1e-12, rtol=0
    )
    for name, key in (
        ("E1", "heading_E1_2Hz_beta0.7"),
        ("E2", "heading_E2_0.15s_1e-06"),
    ):
        if key in archive:
            np.testing.assert_allclose(headings[name], archive[key], atol=1e-12, rtol=0)
    headings.update(E1_default=archive["heading_E1"], E2_default=archive["heading_E2"])
    identical = (
        strong
        & inputs.raw.mesh_valid
        & np.logical_and.reduce([np.isfinite(heading) for heading in headings.values()])
    )
    np.testing.assert_array_equal(common, identical)
    timeline = inputs.support.timeline
    pairs = inputs.support.tracks.continuous_pairs(timeline)
    conditions = {}
    for name, heading in headings.items():
        error = error_deg(heading, reference)
        p50, p95 = np.percentile(error[common], [50, 95])
        conditions[name] = {
            "p50_deg": float(p50),
            "p95_deg": float(p95),
            "thresholds": {
                str(t): count_errors(
                    error, common, pairs, inputs.player_ids, timeline.fps, t
                )
                for t in THRESHOLDS_DEG
            },
        }
    return {
        "common_frames": int(common.sum()),
        "conditions": conditions,
        "jump_windows": jump_rows(clip, cases, headings, reference, strong),
    }


def summary(clips):
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, len(clips), size=(REPLICATES, len(clips))
    )
    cases = [row for clip in clips for row in clip["jump_windows"]]
    if (
        len(cases) != 12
        or sum(sum(case["strong_at_endpoints"]) == 1 for case in cases) != 5
    ):
        raise ValueError("Unexpected D0 jump-window counts")
    conditions = {}
    for name in clips[0]["conditions"]:
        current = [clip["conditions"][name] for clip in clips]
        base = [clip["conditions"]["E0"] for clip in clips]
        conditions[name] = {
            "heading_circular_error_quantiles_deg": {
                key: experiment(
                    [r[key] for r in current], [r[key] for r in base], draws
                )
                for key in ("p50_deg", "p95_deg")
            },
            "thresholds": {
                threshold: {
                    key: experiment(
                        [row["thresholds"][threshold][key] for row in current],
                        [row["thresholds"][threshold][key] for row in base],
                        draws,
                        total=True,
                    )
                    for key in ("frames", "episodes", "seconds")
                }
                for threshold in current[0]["thresholds"]
            },
        }
    return {
        "common_frames": sum(clip["common_frames"] for clip in clips),
        "conditions": conditions,
        "jumps": cases,
    }
