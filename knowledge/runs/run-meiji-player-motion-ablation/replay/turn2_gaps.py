"""Score validation gap bodies on the original placement inlier sites."""

import json
from collections import Counter

import numpy as np

from compare_validation import sha256
from src.tennis_scene.motion_alignment.temporal import PlacementRejection
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.storage.codec import restore_type, unpack_value
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.tennis_scene.player_motion_refinement.component import refine_player_motion
from summarize_validation import BOOTSTRAP_SEED, REPLICATES

TORSO = [5, 6, 11, 12]
LIMBS = [7, 8, 9, 10, 13, 14, 15, 16]
JOINTS = {
    5: "left_shoulder",
    6: "right_shoulder",
    7: "left_elbow",
    8: "right_elbow",
    9: "left_wrist",
    10: "right_wrist",
    11: "left_hip",
    12: "right_hip",
    13: "left_knee",
    14: "right_knee",
    15: "left_ankle",
    16: "right_ankle",
}
METRICS = (
    "torso_gate_max_px",
    "fixed_p95_px",
    "torso_fixed_p95_px",
    "limb_fixed_p95_px",
)


def read_saved_body(root, condition, clip):
    """Read only the published joints and validity arrays from the matched store."""
    store = (root / condition["store"]).resolve()
    index = json.loads((store / "scene.json").read_text())
    ref = condition["artifact"]
    if (
        index["source"] != clip.source
        or index["artifacts"]["refined_player_motion"] != ref
    ):
        raise ValueError("Refined archive has a different source or active descriptor")
    descriptor = read_component_descriptor(
        store,
        ref,
        node="refined_player_motion",
        source_sha256=index["source_sha256"],
    )
    if (
        descriptor["status"] != "complete"
        or descriptor["execution_key"] != ref["execution_key"]
    ):
        raise ValueError("Refined archive incomplete or superseded")
    data, arrays = descriptor["payload"], descriptor["arrays"]
    path = (store / ref["path"]).parent
    state = data["state"]
    np.testing.assert_array_equal(
        unpack_value(data["player_ids"], path, arrays), clip.inputs.player_ids
    )
    return (
        unpack_value(data["joints_court"], path, arrays),
        np.logical_and.reduce(
            [
                unpack_value(state[k]["valid"], path, arrays)
                for k in ("root", "heading", "pose")
            ]
        ),
        ref["sha256"],
    )


def read_stage(path, entry, clip, receipt, replay_commit, benchmark_sha):
    digest = sha256(path)
    if digest != receipt["trace_sha256"]:
        raise ValueError(f"Unmatched #2823 stage trace: {path}")
    inputs, timeline = clip.inputs, clip.inputs.support.timeline
    with np.load(path, allow_pickle=False) as data:
        for key, expected in (
            ("schema_version", 1),
            ("fps", timeline.fps),
            ("clip_id", timeline.clip_id),
            ("scene_index_sha256", entry["index"]["sha256"]),
            ("benchmark_manifest_sha256", benchmark_sha),
            ("replay_code_commit", replay_commit),
            ("frame", timeline.frames),
            ("time_s", timeline.time_s),
            ("player_ids", inputs.player_ids),
            ("camera_ids", timeline.camera_ids),
            ("body_segment_id", inputs.support.tracks.body_segment),
            ("saved_mesh_valid", inputs.raw.mesh_valid),
            ("saved_root_reason", inputs.raw.root_rejection),
            ("triangulation_inliers", inputs.raw.inlier_views),
        ):
            np.testing.assert_array_equal(
                data[key], expected, err_msg=f"{timeline.clip_id}: {key}"
            )
        points = inputs.raw.inlier_views
        np.testing.assert_array_equal(
            data["observations_px"][points], clip.observed_uv_px[points]
        )
        return {
            key: data[key]
            for key in (
                "fit_valid_before_gates",
                "fitted_joints_court_m",
                "root_reason",
                "mesh_reprojection_px",
                "mesh_rejected_by_reprojection",
            )
        }, digest


def project(joints, pixels, inliers, cameras):
    """Same point mask and projection as placement, with inf for failed depth."""
    errors = np.full(inliers.shape, np.nan)
    for view, camera in enumerate(cameras):
        projected, front = camera.project(joints)
        residual = np.linalg.norm(projected - pixels[view], axis=-1)
        errors[view] = np.where(
            inliers[view], np.where(front, residual, np.inf), np.nan
        )
    return errors


def percentile(errors, q):
    used = errors[~np.isnan(errors)]
    return (
        float(np.percentile(used, q)) if used.size and np.isfinite(used).all() else None
    )


def score(errors, gate):
    torso = errors[:, TORSO]
    gate_error = float(np.max(np.where(np.isnan(torso), 0, torso), initial=0))
    return {
        "torso_gate_max_px": gate_error if np.isfinite(gate_error) else None,
        "passes_gate": bool(gate_error <= gate),
        "torso_points": int((~np.isnan(torso)).sum()),
        "scored_points": int((~np.isnan(errors)).sum()),
        "nonpositive_depth_points": int(np.isinf(errors).sum()),
        "fixed_p95_px": percentile(errors, 95),
        "torso_fixed_p95_px": percentile(torso, 95),
        "limb_fixed_p95_px": percentile(errors[:, LIMBS], 95),
        "points_px": [
            [float(x) if np.isfinite(x) else None for x in v] for v in errors
        ],
    }


def rejection_name(code):
    try:
        return PlacementRejection(code).name.lower()
    except ValueError:
        return f"root_reason_{code}"


def measure(
    clip,
    entry,
    cli_dir,
    cli,
    episodes,
    trace_path,
    trace_receipt,
    replay_commit,
    benchmark_sha,
    geometry,
    e5_config,
):
    trace, trace_sha = read_stage(
        trace_path, entry, clip, trace_receipt, replay_commit, benchmark_sha
    )
    inputs, raw = clip.inputs, clip.inputs.raw
    gate = (
        raw.mesh_gate_px * restore_type(clip.source, ClipSource).pixel_threshold_scale
    )
    e4, mesh4, e4_sha = read_saved_body(cli_dir, cli["conditions"]["E4"], clip)
    e5_default, mesh5_default, e5_sha = read_saved_body(
        cli_dir, cli["conditions"]["E5"], clip
    )
    e5 = refine_player_motion(inputs, geometry, e5_config)
    np.testing.assert_array_equal(mesh4, mesh5_default)
    np.testing.assert_array_equal(mesh4, e5.state.mesh_valid)
    np.testing.assert_array_equal(e4[raw.mesh_valid], e5.joints_court[raw.mesh_valid])
    np.testing.assert_array_equal(e4[raw.mesh_valid], e5_default[raw.mesh_valid])
    if not clip.observed_uv_valid[raw.inlier_views].all():
        raise ValueError("An original inlier lacks an observed pixel site")
    gain = mesh4 & ~raw.mesh_valid
    filled = np.zeros_like(gain)
    rows, neighbours, discrepancies = [], [], []

    def project_at(joints, p, f):
        return project(
            joints, clip.observed_uv_px[p, f], raw.inlier_views[p, f], clip.cameras
        )

    def trace_score(p, f):
        candidate = trace["fitted_joints_court_m"][p, f]
        if not np.isfinite(candidate).all():
            raise ValueError("Stage trace has invalid joints on a fitted row")
        result = score(project_at(candidate, p, f), gate)
        recomputed = result["torso_gate_max_px"]
        stage_px = float(trace["mesh_reprojection_px"][p, f])
        # The stage stores the gate scalar as float32.
        np.testing.assert_allclose(
            np.finfo(np.float32).max if recomputed is None else recomputed,
            stage_px,
            rtol=2e-6,
            atol=1e-5,
        )
        if recomputed is not None:
            discrepancies.append(abs(recomputed - stage_px))
        return result

    for episode in episodes:
        p, start, stop = (episode[k] for k in ("player", "start", "stop"))
        p = int(np.searchsorted(inputs.player_ids, p))
        player = int(inputs.player_ids[p])
        if player != episode["player"] or not 0 < start < stop < mesh4.shape[1]:
            raise ValueError("Invalid recovered D0 episode")
        group = f"{entry['clip_id']}:{player}:{start}-{stop}"
        for frame in range(start, stop):
            if not gain[p, frame]:
                raise ValueError("Listed recovered frame is missing from refined mesh")
            filled[p, frame] = True
            # Keep the alternate world-space hold separate from the replay fit.
            tail = stop if stop - frame < frame - (start - 1) else start - 1
            if not raw.mesh_valid[p, tail]:
                raise ValueError("Nearest accepted endpoint does not exist")
            fitted = bool(trace["fit_valid_before_gates"][p, frame])
            reason = int(trace["root_reason"][p, frame])
            row = {
                "clip_id": entry["clip_id"],
                "player": player,
                "frame": frame,
                "episode": group,
                "start": start,
                "stop": stop,
                "gate_px": gate,
                "saved_root_reason": int(raw.root_rejection[p, frame]),
                "replay_root_reason": reason,
                "replay_reason": None if fitted else rejection_name(reason),
                "saved_gate_px": float(raw.mesh_reprojection_px[p, frame]),
                "replay_rejected_by_reprojection": bool(
                    trace["mesh_rejected_by_reprojection"][p, frame]
                ),
                "held_endpoint": tail if not fitted else None,
                "scores": {
                    "E4": score(project_at(e4[p, frame], p, frame), gate),
                    "E5": score(project_at(e5.joints_court[p, frame], p, frame), gate),
                    "E5_default": score(
                        project_at(e5_default[p, frame], p, frame), gate
                    ),
                    "triangulated": score(
                        np.where(
                            raw.inlier_views[p, frame],
                            raw.reprojection_px[p, frame],
                            np.nan,
                        ),
                        gate,
                    ),
                },
            }
            if fitted:
                row["scores"]["candidate"] = trace_score(p, frame)
            else:
                row["scores"]["nearest_hold"] = score(
                    project_at(e4[p, tail], p, frame), gate
                )
            rows.append(row)
        for side, frames in (
            ("before", range(max(0, start - 3), start)),
            ("after", range(stop, min(mesh4.shape[1], stop + 3))),
        ):
            for frame in frames:
                if raw.mesh_valid[p, frame]:
                    neighbours.append(
                        {
                            "clip_id": entry["clip_id"],
                            "player": player,
                            "frame": frame,
                            "episode": group,
                            "side": side,
                            "scores": {
                                "accepted": score(
                                    project_at(e4[p, frame], p, frame), gate
                                )
                            },
                        }
                    )
    np.testing.assert_array_equal(filled, gain)
    return {
        "rows": rows,
        "neighbours": neighbours,
        "trace_sha256": trace_sha,
        "refinement_descriptor_sha256": {"E4": e4_sha, "E5_default": e5_sha},
        "max_trace_gate_difference_px": max(discrepancies, default=None),
    }


def paired(rows, method, baseline, metric):
    clusters = {}
    method_values, baseline_values = [], []
    for row in rows:
        a = row["scores"].get(method, {}).get(metric)
        b = row["scores"].get(baseline, {}).get(metric)
        if a is not None and b is not None:
            clusters.setdefault(row["episode"], []).append(a - b)
            method_values.append(a)
            baseline_values.append(b)
    if not clusters:
        return None
    groups = [np.asarray(v) for v in clusters.values()]
    samples = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, len(groups), size=(REPLICATES, len(groups))
    )
    bootstrap = [
        np.median(np.concatenate([groups[i] for i in draw])) for draw in samples
    ]
    changes = np.concatenate(groups)
    return {
        "frames": len(changes),
        "episodes": len(groups),
        "method_median_px": float(np.median(method_values)),
        "baseline_median_px": float(np.median(baseline_values)),
        "paired_delta_median_px": float(np.median(changes)),
        "paired_delta_ci95_px": np.percentile(bootstrap, [2.5, 97.5]).tolist(),
        "frames_improved": int((changes < 0).sum()),
    }


def summaries(rows, method):
    selected = [r["scores"][method] for r in rows if method in r["scores"]]
    return {
        "frames": len(selected),
        "gate_pass_frames": sum(value["passes_gate"] for value in selected),
        "no_torso_support_frames": sum(not value["torso_points"] for value in selected),
        "nonpositive_depth_points": sum(
            value["nonpositive_depth_points"] for value in selected
        ),
        **{
            key: {
                "p50": percentile(np.asarray([v[key] for v in selected], float), 50),
                "p95": percentile(np.asarray([v[key] for v in selected], float), 95),
            }
            for key in METRICS
        },
    }


def by_joint(rows, method):
    if not rows:
        return {name: {"points": 0, "p95_px": None} for name in JOINTS.values()}
    sites = np.asarray([r["scores"][method]["points_px"] for r in rows], float)
    return {
        joint: {
            "points": int(np.isfinite(sites[..., index]).sum()),
            "p95_px": percentile(sites[..., index], 95),
        }
        for index, joint in JOINTS.items()
    }


def summary(clips):
    frames = [row for clip in clips for row in clip["rows"]]
    neighbours = [row for clip in clips for row in clip["neighbours"]]
    comparable = [row for row in frames if "candidate" in row["scores"]]
    absent = [row for row in frames if "nearest_hold" in row["scores"]]
    if len(frames) != 86 or len({r["episode"] for r in frames}) != 24:
        raise ValueError("Expected the same 86 recovered frames and 24 gaps as turn 1")
    if len({(r["clip_id"], r["player"], r["frame"]) for r in frames}) != len(frames):
        raise ValueError("Duplicate recovered frame")
    methods = ("E4", "E5", "E5_default")
    return {
        "original_frames": len(frames),
        "comparable_replay_frames": len(comparable),
        "missing_replay_candidates": dict(
            Counter(row["replay_reason"] for row in absent)
        ),
        "replay_rejected_at_gate": sum(
            row["replay_rejected_by_reprojection"] for row in comparable
        ),
        "all_fill_frames": {name: summaries(frames, name) for name in methods},
        "rejected_candidate": {
            name: {
                metric: paired(comparable, name, "candidate", metric)
                for metric in METRICS
            }
            for name in methods
        },
        "nearest_end_hold_when_fit_unavailable": {
            name: {
                metric: paired(absent, name, "nearest_hold", metric)
                for metric in METRICS
            }
            for name in methods
        },
        "accepted_neighbours": {
            side: summaries(
                [row for row in neighbours if row["side"] == side], "accepted"
            )
            for side in ("before", "after")
        },
        "accepted_neighbours_unique_frames": len(
            {(r["clip_id"], r["player"], r["frame"]) for r in neighbours}
        ),
        "pooled_joint_residuals_on_replay_pairs": {
            name: by_joint(comparable, name)
            for name in ("candidate", *methods, "triangulated")
        },
        "max_trace_gate_check_difference_px": max(
            (
                clip["max_trace_gate_difference_px"]
                for clip in clips
                if clip["max_trace_gate_difference_px"] is not None
            ),
            default=None,
        ),
    }
