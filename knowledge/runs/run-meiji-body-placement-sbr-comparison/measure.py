"""Measurements and paired windows specific to the frozen placement comparison."""

from __future__ import annotations

import hashlib
from typing import Any, cast

import numpy as np

from src.tennis_scene.evaluation.body_placement.metrics import distribution
from src.tennis_scene.evaluation.body_placement.stages import rotation_distance
from src.utils.geometry.triangulation import PointRejection

Trace = dict[str, np.ndarray]
INPUT_COLUMNS = (
    "player_ids",
    "frame",
    "time_s",
    "camera_ids",
    "source_view",
    "source_rows",
    "observations_px",
    "observation_visibility",
    "observation_confidence",
    "triangulation_inliers",
    "triangulation_reprojection_px",
    "measured_joints_court_m",
    "measured_joints_valid",
    "joint_weights",
    "body_segment_id",
    "sufficient_joints",
    "source_root_body_to_court",
    "source_local_body_pose_rad",
    "initial_yaw_correction_rad",
    "initial_hip_position_court_m",
)
STAGES = ("root", "heading", "mesh")


def input_signature(trace: Trace) -> str:
    digest = hashlib.sha256()
    for key in INPUT_COLUMNS:
        value = np.ascontiguousarray(trace[key])
        digest.update(f"{key} {value.dtype.str} {value.shape}\n".encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def signed_steps(vectors: np.ndarray) -> np.ndarray:
    before, after = vectors[..., :-1, :], vectors[..., 1:, :]
    cross = before[..., 0] * after[..., 1] - before[..., 1] * after[..., 0]
    dot = np.sum(before * after, axis=-1)
    steps = np.rad2deg(np.arctan2(cross, dot))
    return cast(
        np.ndarray,
        np.pad(steps, [(0, 0)] * (steps.ndim - 1) + [(1, 0)], constant_values=np.nan),
    )


def angular_samples(trace: Trace) -> dict[str, np.ndarray]:
    samples = {"step_deg": np.rad2deg(trace["final_step_rad"])}
    for kind, suffix in (("velocity", "rad_s"), ("acceleration", "rad_s2")):
        for component in ("z", "horizontal"):
            name = f"{kind}_{component}_{suffix}"
            samples[name] = trace[f"final_angular_{name}"]
        samples[f"{kind}_z_absolute_{suffix}"] = np.abs(samples[f"{kind}_z_{suffix}"])
        samples[f"{kind}_norm_{suffix}"] = np.linalg.norm(
            trace[f"final_angular_{kind}_court_{suffix}"], axis=-1
        )
    return {name: value[np.isfinite(value)] for name, value in samples.items()}


def abrupt(
    trace: Trace, baseline: Trace, metrics: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    names = ("observed_chest", "observed_pelvis", "geometry_heading")
    reference = np.stack([np.abs(signed_steps(trace[f"{name}_xy"])) for name in names])
    enough = np.isfinite(reference).all(axis=0)
    moves = (reference >= metrics["quiet_deg"]).any(axis=0)
    support_masks = {
        "unsupported": enough & ~moves,
        "observed_change": moves,
        "insufficient_reference": ~enough & ~moves,
    }
    step = np.rad2deg(trace["final_step_rad"])
    base = np.rad2deg(baseline["final_step_rad"])
    eligible = np.isfinite(step)
    common = eligible & np.isfinite(base)
    jumps = step >= metrics["acute_deg"]
    old_jumps = base >= metrics["acute_deg"]
    counts: dict[str, Any] = {
        "valid_pairs": int(eligible.sum()),
        "common_pairs": int(common.sum()),
        "near_pi_pairs": int((step >= metrics["near_pi_deg"]).sum()),
        "categories": {},
    }
    rows = []
    for name, mask in support_masks.items():
        counts["categories"][name] = {
            "all": int((mask & jumps).sum()),
            "common": int((mask & common & jumps).sum()),
            "baseline_common": int((mask & common & old_jumps).sum()),
            "new_common": int((mask & common & jumps & ~old_jumps).sum()),
            "resolved_common": int((mask & common & ~jumps & old_jumps).sum()),
        }
        for player, frame in np.argwhere(mask & (jumps | old_jumps)):
            rows.append(
                {
                    "player": int(trace["player_ids"][player]),
                    "frame": int(frame),
                    "category": name,
                    "step_deg": finite(step[player, frame]),
                    "baseline_step_deg": finite(base[player, frame]),
                    **{
                        f"{ref}_step_deg": finite(reference[i, player, frame])
                        for i, ref in enumerate(names)
                    },
                }
            )
    return counts, rows


def finite(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _runs(mask: np.ndarray) -> zip:
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True)


def coverage_changes(
    trace: Trace,
    baseline: Trace,
    missing: dict[str, np.ndarray],
    baseline_missing: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for name in STAGES + ("solver_failed", "excessive_root_speed", "mesh_reprojection"):
        key = f"{name}_valid"
        if name in STAGES:
            now, before = trace[key], baseline[key]
        else:
            now, before = ~missing[name], ~baseline_missing[name]
        cohorts = {
            "player": (now, before, trace["player_ids"].tolist()),
            "time_any": (
                now.all(axis=0, keepdims=True),
                before.all(axis=0, keepdims=True),
                [None],
            ),
        }
        for scope, (new, old, identities) in cohorts.items():
            for change, values in (
                ("recovered", new & ~old),
                ("newly_missing", old & ~new),
            ):
                for ident, mask in zip(identities, values, strict=True):
                    events.extend(
                        {
                            "scope": scope,
                            "stage_or_reason": name,
                            "change": change,
                            "player": ident,
                            "start": start,
                            "stop": stop,
                            "length": stop - start,
                        }
                        for start, stop in _runs(mask)
                    )
            if scope == "player":
                for change, mask in (
                    ("recovered", (new & ~old).any(axis=0)),
                    ("newly_missing", (~new & old).any(axis=0)),
                ):
                    events.extend(
                        {
                            "scope": "time_paired",
                            "stage_or_reason": name,
                            "change": change,
                            "player": None,
                            "start": start,
                            "stop": stop,
                            "length": stop - start,
                        }
                        for start, stop in _runs(mask)
                    )
    return events


def motion_windows(
    trace: Trace, fps: float, metrics: dict[str, Any]
) -> list[dict[str, Any]]:
    """Take a turn and a swing per clip using only observed input and segment IDs."""
    segment = trace["body_segment_id"]
    ids = trace["player_ids"]
    results = []
    turn = metrics["turn_steps"]
    if segment.shape[1] > turn:
        steps = signed_steps(trace["observed_chest_xy"])[:, 1:]
        sweeps = np.lib.stride_tricks.sliding_window_view(steps, turn, axis=1)
        sweep = np.abs(sweeps.sum(axis=-1))
        usable = (
            (segment[:, :-turn] >= 0)
            & (segment[:, :-turn] == segment[:, turn:])
            & (np.abs(sweeps) < metrics["quiet_deg"]).all(axis=-1)
            & (sweep >= metrics["min_turn_deg"])
        )
        if usable.any():
            player, start = min(
                np.argwhere(usable),
                key=lambda row: (-sweep[tuple(row)], ids[row[0]], row[1]),
            )
            results.append(
                {
                    "id": "turn_fixed_input",
                    "player": int(ids[player]),
                    "start": int(start),
                    "stop": int(start + turn + 1),
                }
            )
    wrist = metrics["wrist_steps"]
    if segment.shape[1] > wrist:
        joints = trace["measured_joints_court_m"]
        relative = joints[:, :, [9, 10]] - joints[:, :, [5, 6]]
        speed = (
            np.linalg.norm(relative[:, wrist:] - relative[:, :-wrist], axis=-1)
            * fps
            / wrist
        )
        usable_arm = np.lib.stride_tricks.sliding_window_view(
            np.isfinite(relative).all(axis=-1), wrist + 1, axis=1
        ).all(axis=-1)
        usable_chest = np.lib.stride_tricks.sliding_window_view(
            np.isfinite(trace["observed_chest_xy"]).all(axis=-1), wrist + 1, axis=1
        ).all(axis=-1)
        usable = (
            usable_arm
            & usable_chest[..., None]
            & (segment[:, :-wrist, None] >= 0)
            & (segment[:, :-wrist, None] == segment[:, wrist:, None])
            & (speed >= metrics["min_wrist_mps"])
        )
        if usable.any():
            player, start, hand = min(
                np.argwhere(usable),
                key=lambda row: (-speed[tuple(row)], ids[row[0]], row[1], row[2]),
            )
            results.append(
                {
                    "id": "swing_fixed_input",
                    "player": int(ids[player]),
                    "start": int(start),
                    "stop": int(start + wrist + 1),
                    "hand": int(hand),
                }
            )
    return results


def motion_window(trace: Trace, fps: float, window: dict[str, Any]) -> dict[str, Any]:
    (player,) = np.flatnonzero(trace["player_ids"] == window["player"])
    start, stop = window["start"], window["stop"]
    span = slice(start, stop)
    if not 0 <= start < stop <= trace["frame"].size:
        raise ValueError(f"Window is outside the pinned timeline: {window}")
    coverage = {
        name: int(trace[f"{name}_valid"][player, span].sum()) for name in STAGES
    }
    report: dict[str, Any] = {
        **window,
        "valid_frames": coverage,
        "root_step_deg": [
            finite(x)
            for x in np.rad2deg(trace["final_step_rad"][player, start + 1 : stop])
        ],
        "measured_chest_sweep_deg": finite(
            signed_steps(trace["observed_chest_xy"][player, span])[1:].sum()
        ),
        "mesh_chest_sweep_deg": None,
    }
    mesh_valid = coverage["mesh"] == stop - start
    if mesh_valid:
        report["mesh_chest_sweep_deg"] = finite(
            signed_steps(trace["fitted_mesh_chest_xy"][player, span])[1:].sum()
        )
    if window["id"].startswith("swing_"):
        shoulders_and_wrists = ("measured_joints_court_m", "fitted_joints_court_m")
        velocities = []
        for key in shoulders_and_wrists:
            joints = trace[key][player, span]
            relative = joints[:, [9, 10]] - joints[:, [5, 6]]
            velocity = (
                np.linalg.norm(relative[-1] - relative[0], axis=-1)
                * fps
                / (stop - start - 1)
            )
            velocities.append(
                np.where(np.isfinite(relative).all(axis=(0, 2)), velocity, np.nan)
            )
        observed, mesh = velocities
        hand = window.get("hand")
        if hand is None and np.isfinite(observed).any():
            hand = int(np.nanargmax(observed))
        report["hand"] = hand
        report["measured_wrist_mps"] = (
            finite(observed[hand]) if hand is not None else None
        )
        report["mesh_wrist_mps"] = (
            finite(mesh[hand]) if hand is not None and mesh_valid else None
        )
    return report


def intervals_by_player(diagnostics: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    return {
        int(player): [row for row in info["intervals"] if "start_frame" in row]
        for player, info in diagnostics["players"].items()
    }


def boundary_measurements(
    trace: Trace,
    base: Trace,
    diagnostics: dict[str, Any],
    baseline_diagnostics: dict[str, Any],
    fps: float,
    metrics: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    ids = trace["player_ids"].tolist()
    intervals = intervals_by_player(diagnostics)
    support = trace["body_segment_boundary"].copy()
    windows = np.zeros_like(support)
    for ident, rows in intervals.items():
        for row in rows:
            for attempt in row["solver"]["attempts"]:
                if "boundary" in attempt:
                    windows[
                        ids.index(ident),
                        np.asarray(attempt["boundary"]["frames"], dtype=int)
                        + row["start_frame"],
                    ] = True
    for ident, rows in intervals_by_player(baseline_diagnostics).items():
        for row in rows:
            for edge in (row["start_frame"], row["end_frame"]):
                if 0 < edge < support.shape[1]:
                    support[ids.index(ident), edge] = True

    radius = metrics["boundary_radius_frames"]

    def within_margin(mask: np.ndarray) -> np.ndarray:
        expanded = np.pad(mask, ((0, 0), (radius, radius)))
        return cast(
            np.ndarray,
            np.lib.stride_tricks.sliding_window_view(
                expanded, 2 * radius + 1, axis=1
            ).any(axis=-1),
        )

    cohorts = {
        "window": within_margin(windows),
        "support_segment": within_margin(support),
    }
    cohorts["interior"] = ~(cohorts["window"] | cohorts["support_segment"])
    result: dict[str, Any] = {}
    samples = {}
    for name, mask in cohorts.items():
        result[name] = {"rows": int(mask.sum())}
        for label, data in (("condition", trace), ("baseline", base)):
            valid = data["root_valid"]
            segment = data["body_segment_id"]
            position = data["root_position_court_m"]
            same = valid[:, :-1] & valid[:, 1:] & (segment[:, :-1] == segment[:, 1:])
            delta = np.where(same[..., None], np.diff(position, axis=1), np.nan)
            move = np.pad(
                np.linalg.norm(delta, axis=-1), ((0, 0), (1, 0)), constant_values=np.nan
            )
            accel = np.pad(
                np.linalg.norm(np.diff(delta, axis=1), axis=-1) * fps**2,
                ((0, 0), (1, 1)),
                constant_values=np.nan,
            )
            speed_code = data["root_reason"] == PointRejection.EXCESSIVE_SPEED
            result[name][label] = {
                "valid_roots": int((mask & valid).sum()),
                "speed_rejections": int((mask & speed_code).sum()),
                "mesh_rejections": int(
                    (mask & data["mesh_rejected_by_reprojection"]).sum()
                ),
            }
            for key, values in (
                ("root_step_m", move),
                ("rotation_step_deg", np.rad2deg(data["final_step_rad"])),
                ("root_accel_m_s2", accel),
                (
                    "angular_accel_rad_s2",
                    np.linalg.norm(
                        data["final_angular_acceleration_court_rad_s2"], axis=-1
                    ),
                ),
                ("mesh_reprojection_px", data["mesh_reprojection_px"]),
            ):
                selected = values[mask & np.isfinite(values)]
                samples[f"boundary_{name}_{label}_{key}"] = selected

        result[name]["new_speed_rejections"] = int(
            (
                mask
                & (trace["root_reason"] == PointRejection.EXCESSIVE_SPEED)
                & (base["root_reason"] != PointRejection.EXCESSIVE_SPEED)
            ).sum()
        )

    for label, data in (("condition", trace), ("baseline", base)):
        recovery = []
        for player, ident in enumerate(ids):
            live = np.flatnonzero(data["root_valid"][player])
            rotations = data["final_root_body_to_court"][player]
            for first, last in zip(live[:-1], live[1:], strict=True):
                gap = last - first - 1
                if 0 < gap <= metrics["max_gap_frames"]:
                    recovery.append(
                        {
                            "player": ident,
                            "start": int(first),
                            "stop": int(last),
                            "gap_frames": int(gap),
                            "root_step_m": float(
                                np.linalg.norm(
                                    data["root_position_court_m"][player, last]
                                    - data["root_position_court_m"][player, first]
                                )
                            ),
                            "rotation_step_deg": float(
                                np.rad2deg(
                                    rotation_distance(rotations[first], rotations[last])
                                )
                            ),
                        }
                    )
        result[f"recovery_{label}"] = recovery

    return result, samples


def summarize_samples(samples: dict[str, np.ndarray]) -> dict[str, Any]:
    return {name: distribution(values) for name, values in samples.items()}
