"""Extract orientation review candidates from unlabelled placement traces."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from study import dump, read_json

from src.tennis_scene.evaluation.body_placement.metrics import distribution
from src.tennis_scene.evaluation.body_placement.stages import rotation_distance

JUMP_DEG = 45.0
LOCAL_DEG = 50.0
QUIET_DEG = 18.0
BOUNDARY_MAX_GAP = 12
RENDERER_TOLERANCE_RAD = 1e-4
TURN_STEPS = 12
TURN_MIN_DEG = 35.0
NEAR_PI_DEG = 175.0


def signed_step(vectors: np.ndarray) -> np.ndarray:
    before, after = vectors[:-1], vectors[1:]
    cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
    dot = np.sum(before * after, axis=-1)
    return np.r_[np.nan, np.rad2deg(np.arctan2(cross, dot))]


def principal_yaw(rotations: np.ndarray) -> np.ndarray:
    horizontal = np.linalg.norm(rotations[..., :2, 0], axis=-1)
    return np.where(
        horizontal > 1e-6,
        np.arctan2(rotations[..., 1, 0], rotations[..., 0, 0]),
        np.nan,
    )


def wrapped_step(values: np.ndarray) -> np.ndarray:
    return np.r_[np.nan, np.rad2deg(np.angle(np.exp(1j * np.diff(values))))]


def finite(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def frame_evidence(a: dict[str, np.ndarray], p: int) -> dict[str, np.ndarray]:
    ev = {
        label: np.rad2deg(a[field][p])
        for label, field in (
            ("source_deg", "source_step_rad"),
            ("fit_deg", "fit_step_rad"),
            ("final_deg", "final_step_rad"),
            ("export_deg", "export_step_rad"),
            ("local_max_deg", "source_local_pose_max_step_rad"),
        )
    }
    dt = 1 / float(a["fps"])
    for component in ("z", "horizontal"):
        ev[f"source_{component}_deg"] = np.rad2deg(
            a[f"source_angular_velocity_{component}_rad_s"][p] * dt
        )
    for name in (
        "observed_pelvis",
        "observed_chest",
        "geometry_heading",
        "source_mesh_chest",
        "fitted_mesh_chest",
    ):
        ev[f"{name}_deg"] = signed_step(a[f"{name}_xy"][p])
    ev["initial_yaw_deg"] = wrapped_step(a["initial_yaw_correction_rad"][p])
    ev["fitted_yaw_deg"] = wrapped_step(a["yaw_correction_rad"][p])
    ev["source_yaw_repr_deg"] = np.r_[
        np.nan, np.rad2deg(np.diff(principal_yaw(a["source_root_body_to_court"][p])))
    ]
    ev["published_yaw_repr_deg"] = np.r_[
        np.nan, np.rad2deg(np.diff(a["published_yaw_rad"][p]))
    ]
    return ev


def abrupt_rows(
    a: dict[str, np.ndarray], p: int, ev: dict[str, np.ndarray]
) -> list[dict[str, Any]]:
    t = len(a["frame"])
    source, fit, final, exported = (
        ev[name] for name in ("source_deg", "fit_deg", "final_deg", "export_deg")
    )
    observed, observed_hips = ev["observed_chest_deg"], ev["observed_pelvis_deg"]
    geometry, source_chest, fitted_chest = (
        ev["geometry_heading_deg"],
        ev["source_mesh_chest_deg"],
        ev["fitted_mesh_chest_deg"],
    )
    local_spike = (ev["local_max_deg"] >= LOCAL_DEG) & (
        np.abs(source_chest) >= JUMP_DEG
    )
    wrapped = ((np.abs(ev["source_yaw_repr_deg"]) > 180) & (source < JUMP_DEG)) | (
        (np.abs(ev["published_yaw_repr_deg"]) > 180) & (final < JUMP_DEG)
    )
    rendered_disagreement = (
        (a["renderer_contract_delta_rad"][p] > RENDERER_TOLERANCE_RAD)
        | (a["export_contract_delta_rad"][p] > RENDERER_TOLERANCE_RAD)
        | (a["export_mesh_valid"][p] != a["saved_mesh_valid"][p])
    )
    measured_jump = (np.abs(observed) >= JUMP_DEG) | (np.abs(observed_hips) >= JUMP_DEG)
    ambiguous = a["id_ambiguous"][p] | a["frame_ambiguous"][p]
    ambiguous = ambiguous | np.r_[False, ambiguous[:-1]]
    # A stable face-signed direction despite opposing measured shoulders/hips
    # is evidence of a label conflict. Ambiguous tracking is kept as evidence.
    measured_conflict = measured_jump & ((np.abs(geometry) < QUIET_DEG) | ambiguous)
    boundary_angles = np.full(t, np.nan)
    gap_frames = np.zeros(t, np.int64)
    rotation = a["final_root_body_to_court"][p]
    accepted = np.flatnonzero(a["root_valid"][p])
    older, newer = accepted[:-1], accepted[1:]
    ids = a["body_segment_id"][p]
    gaps = newer - older
    cut = ((gaps > 1) | (ids[newer] != ids[older])) & (gaps <= BOUNDARY_MAX_GAP)
    before, after = older[cut], newer[cut]
    boundary_angles[after] = np.rad2deg(
        rotation_distance(rotation[after], rotation[before])
    )
    gap_frames[after] = after - before
    boundary = boundary_angles >= JUMP_DEG
    acute_fit = (fit >= JUMP_DEG) | (np.abs(fitted_chest) >= JUMP_DEG)
    candidates = np.flatnonzero(
        acute_fit
        | (source >= JUMP_DEG)
        | (exported >= JUMP_DEG)
        | local_spike
        | wrapped
        | boundary
        | rendered_disagreement
    )
    rows = []
    for frame in candidates:
        if boundary[frame]:
            stage = "segment_boundary"
        elif measured_conflict[frame]:
            stage = "triangulation_labels_or_tracking"
        elif source[frame] >= JUMP_DEG:
            stage = "gvhmr_root"
        elif local_spike[frame]:
            stage = "local_pose_or_twist"
        elif fit[frame] >= JUMP_DEG and source[frame] < JUMP_DEG:
            stage = "placement"
        elif rendered_disagreement[frame]:
            stage = "export_or_renderer"
        elif (
            wrapped[frame] and not acute_fit[frame] and not exported[frame] >= JUMP_DEG
        ):
            stage = "representation_wrap"
        else:
            stage = "indeterminate"
        cancelled = source[frame] >= JUMP_DEG and fit[frame] < JUMP_DEG
        inherited = (
            stage == "gvhmr_root"
            and fit[frame] >= JUMP_DEG
            and abs(geometry[frame]) < QUIET_DEG
            and abs(observed[frame]) < QUIET_DEG
            and abs(observed_hips[frame]) < QUIET_DEG
        )
        rows.append(
            {
                "clip_id": str(a["clip_id"]),
                "player_id": int(a["player_ids"][p]),
                "frame": int(frame),
                "stage": stage,
                "saved_mesh_valid": bool(a["saved_mesh_valid"][p, frame]),
                "root_reason": int(a["root_reason"][p, frame]),
                "tracking_ambiguous": bool(ambiguous[frame]),
                "measured_conflict": bool(measured_conflict[frame]),
                "rendered_disagreement": bool(rendered_disagreement[frame]),
                "source_jump_cancelled_below_threshold": bool(cancelled),
                "source_jump_inherited_with_quiet_measured_torso": bool(inherited),
                **{name: finite(values[frame]) for name, values in ev.items()},
                "gap_frames": int(gap_frames[frame]),
                "boundary_delta_deg": finite(boundary_angles[frame]),
            }
        )
    return rows


def turn_score(
    a: dict[str, np.ndarray], p: int, ev: dict[str, np.ndarray]
) -> np.ndarray:
    obs = np.lib.stride_tricks.sliding_window_view(ev["observed_chest_deg"], TURN_STEPS)
    mesh = np.lib.stride_tricks.sliding_window_view(
        ev["fitted_mesh_chest_deg"], TURN_STEPS
    )
    motion = np.lib.stride_tricks.sliding_window_view(ev["final_deg"], TURN_STEPS)
    valid = np.lib.stride_tricks.sliding_window_view(
        a["saved_mesh_valid"][p], TURN_STEPS
    ).all(axis=1)
    obsum, meshsum = obs.sum(axis=1), mesh.sum(axis=1)
    plausible = (
        valid
        & (np.abs(obs).max(axis=1) <= QUIET_DEG)
        & (np.abs(mesh).max(axis=1) <= QUIET_DEG)
        & (motion.max(axis=1) <= QUIET_DEG)
        & (np.abs(obsum) >= TURN_MIN_DEG)
        & (np.sign(obsum) == np.sign(meshsum))
        & (np.abs(obsum - meshsum) <= 22)
    )
    return np.where(plausible, np.abs(obsum), -np.inf)


def wrist_score(a: dict[str, np.ndarray], p: int) -> np.ndarray:
    """Net 3D wrist displacement relative to the same shoulder, over six steps."""
    joints = a["measured_joints_court_m"][p]
    arm = joints[:, [9, 10]] - joints[:, [5, 6]]
    horizon = 6
    delta = np.linalg.norm(arm[horizon:] - arm[:-horizon], axis=-1)
    stable = np.lib.stride_tricks.sliding_window_view(
        a["saved_mesh_valid"][p], horizon + 1
    ).all(axis=1)
    usable = np.lib.stride_tricks.sliding_window_view(
        np.isfinite(arm).all(axis=-1), horizon + 1, axis=0
    ).all(axis=-1)
    speed = delta * float(a["fps"]) / horizon
    return np.where(usable & stable[:, None], speed, -np.inf).max(axis=-1)


def assess(args: argparse.Namespace) -> None:
    manifest = read_json(args.manifest, args.manifest_sha256)
    released = read_json(
        args.benchmark / "manifest.json", manifest["benchmark_manifest_sha256"]
    )
    args.output.mkdir(parents=True, exist_ok=False)
    events, normal = [], []
    turns, swings = [], []
    profiles = []
    eligible = set(released["splits"]["train"]["clip_ids"]) - set(
        manifest["split"]["diagnostic"]
    )
    for clip_id in manifest["clips"]:
        trace_file = args.traces / Path(clip_id).name / "stages.npz"
        with np.load(trace_file, allow_pickle=False) as values:
            fields = set(values.files) - {
                "source_local_body_pose_rad",
                "observations_px",
                "observation_visibility",
                "observation_confidence",
                "triangulation_inliers",
                "triangulation_reprojection_px",
            }
            a = {key: values[key] for key in fields}
        if (
            str(a["clip_id"]) != clip_id
            or str(a["benchmark_manifest_sha256"])
            != manifest["benchmark_manifest_sha256"]
        ):
            raise ValueError(f"Trace identity differs at {clip_id}")
        for p, player_id in enumerate(a["player_ids"]):
            ev = frame_evidence(a, p)
            choices = abrupt_rows(a, p, ev)
            events.extend(choices)
            profiles.append(
                {
                    "source_near_pi": int((ev["source_deg"] >= NEAR_PI_DEG).sum()),
                    "fit_near_pi": int((ev["fit_deg"] >= NEAR_PI_DEG).sum()),
                    "final_near_pi": int((ev["final_deg"] >= NEAR_PI_DEG).sum()),
                    "geometry_reference_rows": int(
                        a["geometry_heading_valid"][p].sum()
                    ),
                }
            )
            if clip_id not in eligible:
                continue
            base = {"clip_id": clip_id, "player_id": int(player_id)}
            turn = turn_score(a, p, ev)
            if np.isfinite(turn).any():
                index = int(np.argmax(turn))
                turns.append(
                    {
                        **base,
                        "frame": index + TURN_STEPS // 2,
                        "torso_heading_sweep_deg": float(turn[index]),
                    }
                )
            swing = wrist_score(a, p)
            if np.isfinite(swing).any():
                index = int(np.argmax(swing))
                swings.append(
                    {
                        **base,
                        "frame": index + 3,
                        "wrist_relative_speed_mps": float(swing[index]),
                    }
                )
            good = a["saved_mesh_valid"][p] & (
                np.nan_to_num(ev["final_deg"], nan=np.inf) < QUIET_DEG
            )
            avoid = np.zeros_like(good)
            for row in choices:
                at = row["frame"]
                avoid[max(0, at - 30) : at + 31] = True
            centre = (
                np.flatnonzero(
                    np.lib.stride_tricks.sliding_window_view(good & ~avoid, 61).all(
                        axis=1
                    )
                )
                + 30
            )
            normal.extend({**base, "frame": int(t)} for t in centre)
    if not events or not normal or not turns or not swings:
        raise ValueError("No review event, quiet control, turn or swing candidates")
    with (args.output / "orientation_candidates.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(events[0]))
        writer.writeheader()
        writer.writerows(events)

    inherited = [
        r
        for r in events
        if r["source_jump_inherited_with_quiet_measured_torso"]
        and r["clip_id"] in eligible
    ]
    physical = [
        r
        for r in events
        if (r["fit_deg"] or 0) >= JUMP_DEG and r["clip_id"] in eligible
    ]
    if not physical:
        raise ValueError("No same-segment acute fit candidate in the diagnostic pool")
    abrupt = max(
        inherited or physical, key=lambda r: (r["fit_deg"], r["saved_mesh_valid"])
    )
    turn = max(turns, key=lambda r: r["torso_heading_sweep_deg"])
    swing = max(swings, key=lambda r: r["wrist_relative_speed_mps"])
    rng = np.random.default_rng(manifest["split"]["diagnostic_sampling_seed"])
    normal_choices = [normal[i] for i in rng.choice(len(normal), 6, replace=False)]
    # Keep the known long failure separate from the orientation discovery pool.
    outage = {"clip_id": "video_000/clip_016", "player_id": None, "frame": 1007}
    dump(
        args.output / "review_windows.json",
        {
            "interpretation": "Unlabelled review candidates, not false-flip counts or heading accuracy.",
            "thresholds": {
                "acute_step_deg": JUMP_DEG,
                "local_pose_step_deg": LOCAL_DEG,
                "quiet_deg": QUIET_DEG,
                "max_boundary_gap_frames": BOUNDARY_MAX_GAP,
                "near_pi_deg": NEAR_PI_DEG,
                "turn_steps": TURN_STEPS,
                "sustained_torso_sweep_deg": TURN_MIN_DEG,
                "renderer_tolerance_rad": RENDERER_TOLERANCE_RAD,
            },
            "candidate_rows_by_stage": dict(Counter(row["stage"] for row in events)),
            "candidate_rows_with_acute_fit": sum(
                (row["fit_deg"] or 0) >= JUMP_DEG for row in events
            ),
            "profiles": {key: sum(row[key] for row in profiles) for key in profiles[0]},
            "gvhmr_jump_suppressed_rows": sum(
                row["source_jump_cancelled_below_threshold"] for row in events
            ),
            "gvhmr_jump_inherited_quiet_measured_rows": sum(
                row["source_jump_inherited_with_quiet_measured_torso"] for row in events
            ),
            "fit_step_on_candidate_rows_deg": distribution(
                np.array(
                    [row["fit_deg"] for row in events if row["fit_deg"] is not None]
                )
            ),
            "windows": {
                "abrupt_candidate": abrupt,
                "sustained_turn_candidate": turn,
                "possible_swing": swing,
                "sampled_normal": normal_choices[0],
                "missingness_boundary": outage,
            },
            "sampled_normal_controls": normal_choices,
        },
    )
    print("Orientation review rows:", len(events), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    assess(parser.parse_args())
