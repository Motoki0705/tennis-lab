"""D0 over saved Meiji v5 results. Run from the repository root."""

import argparse
import csv
import resource
import subprocess
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from episodes import (
    ARTIFICIAL_GAPS,
    JUMP_CAUSES,
    artificial_windows,
    cutoff_frames,
    jump_episodes,
    mesh_episodes,
    stats_by_cause,
)
from geometry import (
    LR_PAIRS,
    angle_difference,
    final_heading,
    reference_heading,
    swap_evidence,
)
from inputs import (
    BENCHMARK,
    CAMERAS,
    clip_artifact,
    freeze,
    json_bytes,
    read_cameras,
    read_json,
    read_scene,
    sha256,
    upstream,
    write_manifest,
)
from observations import (
    GAP_CAUSES,
    attribute_mesh_loss,
    body_timeline,
    detector_evidence,
    nearby_3d,
    stage_timeline,
    torso_anchor,
)

from src.tennis_scene.ball_event_schema import EVENT_CLASSES_V4, EVENT_STATUS


def clip_table(
    root: Path, clip: dict[str, Any], stores: Path
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    scene = read_scene(root, clip)
    ids = scene["player_track_ids"]
    frozen = clip_artifact(root, clip, "multiview_scene_inputs")
    placement = clip_artifact(root, clip, "body_placement")
    body = clip_artifact(root, clip, "gvhmr")
    if placement.doc["dependencies"] != {
        "recovered": clip["components"]["gvhmr"],
        "tracked": clip["components"]["multiview_scene_inputs"],
    }:
        raise ValueError("The frozen placement lineage disagrees with scene references")
    candidates, tracks, detector_files = upstream(clip, frozen, stores)
    people, placed = frozen.payload["people"], placement.payload["players"]
    raw = frozen.arrays(people["raw"], "uv_px", "confidence", "observed")
    grouped = frozen.arrays(people["grouped"], "visibility", "identities")
    skeleton = frozen.arrays(
        people["skeleton"],
        "positions",
        "valid",
        "reasons",
        "inliers",
        "reprojection_px",
    )
    source_rows = frozen.array(people["source_rows"]).transpose(0, 2, 1)
    pose_uv = raw["uv_px"].transpose(2, 1, 0, 3, 4)
    confidence = raw["confidence"].transpose(2, 1, 0, 3)
    inliers, residual = (
        skeleton[k].transpose(0, 2, 1, 3) for k in ("inliers", "reprojection_px")
    )
    observed = grouped["visibility"].transpose(0, 2, 1, 3)
    xyz, measured = skeleton["positions"], skeleton["valid"]
    saved = placement.arrays(
        placed,
        "position",
        "yaw",
        "root_valid",
        "heading_valid",
        "smpl_valid",
        "body_pose",
        "global_orient",
        "betas",
        "root_reasons",
        "mesh_reprojection_px",
    )
    # Preserve placement-vs-publication differences in the mesh mask for stage 6.
    for left, right in (
        ("position", "player_position"),
        ("yaw", "player_yaw"),
        ("root_valid", "player_valid"),
        ("heading_valid", "player_heading_valid"),
        ("betas", "smpl_betas"),
        ("root_reasons", "player_rejection_code"),
    ):
        if not np.array_equal(saved[left], scene[right]):
            raise ValueError(
                f"Placement/publication values disagree: {left} on {clip['clip_id']}"
            )
    mesh = scene["player_smpl_valid"]
    if (
        np.any(mesh & ~saved["smpl_valid"])
        or not np.array_equal(saved["body_pose"][mesh], scene["smpl_body_pose"][mesh])
        or not np.array_equal(
            saved["global_orient"][mesh], scene["smpl_global_orient"][mesh]
        )
        or not np.array_equal(measured, scene["player_kp_3d_vis"])
        or not np.array_equal(xyz[measured], scene["player_kp_3d"][measured])
        or not np.array_equal(grouped["identities"], ids)
        or not np.array_equal(source_rows >= 0, raw["observed"].transpose(2, 1, 0))
        or not np.array_equal(scene["player_observed"], observed.any(axis=(2, 3)))
    ):
        raise ValueError(
            f"Imported and published observation axes disagree on {clip['clip_id']}"
        )

    min_joints = placed["diagnostics"]["config"]["min_joints"]
    mesh_gate = placement.doc["identity"]["settings"]["reprojection_px"]
    shot_mask = (scene["ball_event_kind"] == EVENT_CLASSES_V4.index("shot")) & (
        scene["ball_event_status"] == EVENT_STATUS.index("certain")
    )
    tracks_dense, ca = stage_timeline(ids, source_rows, candidates, tracks)
    if not np.array_equal(
        tracks_dense["id_ambiguous"], frozen.array(people["id_ambiguous"])
    ) or not np.array_equal(
        tracks_dense["frame_ambiguous"], frozen.array(people["frame_ambiguous"])
    ):
        raise ValueError("Frozen ambiguity masks differ from the track pin")
    recovered = body_timeline(ids, mesh.shape[1], body, placed["diagnostics"])
    expected, anchor = torso_anchor(tracks_dense["torso_measured_m"], clip["fps"])
    cameras = read_cameras(frozen)
    size = np.array([scene["width"].item(), scene["height"].item()])
    projections = [v.project(expected) for v in cameras]
    projected = np.stack([v[0] for v in projections], axis=2)
    in_front = np.stack([v[1] for v in projections], axis=2)
    in_image = in_front & ((projected >= 0) & (projected < size)).all(-1)
    edge_distance = np.minimum(projected, size - projected)
    edge_risk = in_front & ((edge_distance < 0.05 * size).any(-1))
    detection = detector_evidence(
        source_rows,
        pose_uv,
        confidence,
        detector_files,
        candidates,
        projected,
        in_front,
        tuple(size.tolist()),
    )
    near = nearby_3d(
        ~tracks_dense["track_observed"],
        expected,
        ca,
        min_joints,
        detection["near_best_detector_row"],
    )
    geom = reference_heading(
        xyz,
        measured,
        inliers,
        confidence,
        residual,
        tracks_dense["frame_ambiguous"] | tracks_dense["id_ambiguous"],
    )
    joint_projections = [v.project(xyz) for v in cameras]
    projected_joints = np.stack([v[0] for v in joint_projections], axis=2)
    front_joints = np.stack([v[1] for v in joint_projections], axis=2)
    tested, suspect, neither_inlier = swap_evidence(
        projected_joints,
        front_joints,
        pose_uv,
        confidence,
        measured[:, :, None, :],
        inliers,
    )

    frame = np.arange(mesh.shape[1], dtype=np.int64)
    source_starts = np.array([v["source_frame_start"] for v in clip["cameras"]])
    table = {
        "player_id": np.broadcast_to(ids[:, None], mesh.shape),
        "frame": np.broadcast_to(frame, mesh.shape),
        "source_frames": np.broadcast_to(
            frame[:, None] + source_starts, (*mesh.shape, len(cameras))
        ),
        "clip_t_s": np.broadcast_to(frame / clip["fps"], mesh.shape),
        "global_t_s": np.broadcast_to(
            clip["global_seconds"][0] + frame / clip["fps"], mesh.shape
        ),
        "global_id": scene["player_frame_global_id_index"],
        "identity_status": np.broadcast_to(
            scene["player_identity_status"][:, None], mesh.shape
        ),
        "side": np.broadcast_to(np.asarray(people["sides"])[:, None], mesh.shape),
        "pose_uv_px": np.where(source_rows[..., None, None] >= 0, pose_uv, np.nan),
        "pose_confidence": np.where(source_rows[..., None] >= 0, confidence, np.nan),
        "pose_visibility": observed,
        "source_rows": source_rows,
        "observed_views": observed.any(-1).sum(-1),
        "triangulated_support_views": inliers.any(-1).sum(-1),
        "observed": scene["player_observed"],
        "track_interpolated_joints": frozen.array(people["interpolated_joints"]),
        "observed_xyz_court_m": np.where(measured[..., None], xyz, np.nan),
        "num_measured_joints": measured.sum(-1),
        "observed_joint_mask": measured,
        "observed_joint_rejection": skeleton["reasons"],
        "joint_inlier_mask": inliers,
        "reprojection_inlier_px": np.where(inliers, residual, np.nan),
        "fixed_point_reprojection_px": np.where(
            measured[:, :, None, :] & observed & front_joints,
            np.linalg.norm(projected_joints - pose_uv, axis=-1),
            np.nan,
        ),
        "root_position_m": np.where(
            scene["player_valid"][..., None], scene["player_position"], np.nan
        ),
        "root_valid": scene["player_valid"],
        "heading_valid": scene["player_heading_valid"],
        "mesh_valid": mesh,
        "placed_mesh_valid": saved["smpl_valid"],
        "root_rejection": saved["root_reasons"],
        "mesh_reprojection_px": np.where(
            saved["root_valid"], saved["mesh_reprojection_px"], np.nan
        ),
        "smpl_body_pose_valid": mesh,
        "torso_anchor_kind": anchor,
        "expected_torso_court_m": expected,
        "torso_in_image": in_image,
        "torso_image_edge": edge_risk,
        "exit_proxy": (anchor > 0)
        & ~tracks_dense["track_observed"]
        & (
            (in_image.sum(-1) < 2)
            | (
                (edge_risk.sum(-1) >= 2)
                & ((detection["near_detector_count"] > 0).sum(-1) < 2)
            )
        ),
        "swap_tested": tested,
        "swap_suspect": suspect,
        "swap_neither_inlier": neither_inlier,
        **tracks_dense,
        **recovered,
        **geom,
        **near,
        **final_heading(scene),
        **{k: v for k, v in detection.items() if k != "detector_gate"},
    }
    table["gap_cause"] = attribute_mesh_loss(table, min_joints)
    verify = {
        "min_joints_placement": min_joints,
        "placement_mesh_gate_px": mesh_gate,
        "detector_score_gates_by_camera": detection["detector_gate"].tolist(),
        "court_calibration_mode": frozen.payload["alignment"]["geometry"]["document"][
            "camera_fits"
        ][0]["calibration"],
        "native_body_pose_widths": sorted(
            {
                body.doc["arrays"][seg["parameters"]["body_pose"]["array"]]["shape"][1]
                for person in body.payload["bodies"]
                for seg in person["segments"]
            }
        ),
        "body_parameters_and_trace": {
            "final_rotation": "archive_render_decode_where_mesh_valid",
            "R_source": None,
            "psi": None,
            "missing_reason": "not persisted in SceneResult or placed_bodies; use #2742 stage trace",
        },
        "shot_frames": [
            [int(f), int(side)]
            for f, side in zip(
                scene["ball_event_frame"][shot_mask],
                scene["ball_event_side"][shot_mask],
                strict=True,
            )
        ],
    }
    return table, verify


def quantiles(values: np.ndarray) -> dict[str, Any]:
    values = values[np.isfinite(values)]
    return {
        "n": int(len(values)),
        "p05_p50_p95": np.percentile(values, [5, 50, 95]).tolist()
        if len(values)
        else None,
    }


def geometry_counts(table: dict[str, np.ndarray]) -> dict[str, Any]:
    geom, physical = table["reference_rad"], table["forward_rad"]
    signed = np.isfinite(geom)
    comparison = np.abs(np.rad2deg(angle_difference(physical, geom)))
    shifted_storage = np.rad2deg(
        angle_difference(table["left_axis_yaw_rad"] - np.pi / 2, physical)
    )
    tested, suspect = table["swap_tested"], table["swap_suspect"]
    outside = table["swap_neither_inlier"]
    return {
        "player_frames": int(geom.size),
        "observed_frames": int(table["observed"].sum()),
        "mesh_valid_frames": int(table["mesh_valid"].sum()),
        "physical_forward_frames": int(np.isfinite(physical).sum()),
        "axis_frames": int(table["axis_valid"].sum()),
        "face_signed_frames": int(signed.sum()),
        "strong_signed_frames": int(table["reference_strong"].sum()),
        "ear_frames": int(table["face_ear"].sum()),
        "eye_frames": int(table["face_eye"].sum()),
        "face_conflict_frames": int(table["face_conflict"].sum()),
        "torso_opposed_lr_frames": int(table["torso_label_conflict"].sum()),
        "torso_axis_disagreement_frames": int(table["torso_axis_disagreement"].sum()),
        "face_sign_against_labels_frames": int(table["face_sign_against_labels"].sum()),
        "circular_error_deg_all_signed": quantiles(comparison),
        "circular_error_deg_strong": quantiles(comparison[table["reference_strong"]]),
        "circular_error_deg_strong_at_least_135": int(
            (table["reference_strong"] & (comparison >= 135)).sum()
        ),
        "abs_error_from_fixed_minus_90deg_deg": quantiles(np.abs(shifted_storage)),
        "angle_from_archived_yaw_to_forward_deg": quantiles(
            np.rad2deg(angle_difference(physical, table["left_axis_yaw_rad"]))
        ),
        "triangulated_fixed_point_reprojection_px": quantiles(
            table["fixed_point_reprojection_px"]
        ),
        "placement_torso_reprojection_max_px": quantiles(table["mesh_reprojection_px"]),
        "swap_pairs_order": [list(x) for x in LR_PAIRS],
        "swap_tests_by_view_and_pair": tested.sum(
            axis=tuple(range(tested.ndim - 2))
        ).tolist(),
        "swap_suspects_by_view_and_pair": suspect.sum(
            axis=tuple(range(suspect.ndim - 2))
        ).tolist(),
        "out_of_pair_inliers_swap_tests": int((tested & outside).sum()),
        "out_of_pair_inliers_swap_suspects": int((suspect & outside).sum()),
    }


def flat_table(table: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    players, frames = table["mesh_valid"].shape
    return {k: v.reshape(players * frames, *v.shape[2:]) for k, v in table.items()}


def normal_windows(
    table: dict[str, np.ndarray], shots: list[list[int]], fps: float, ids: np.ndarray
) -> list[dict[str, Any]]:
    """Provide stationary, lateral and shot windows to accompany failure examples."""
    available = table["mesh_valid"] & table["reference_strong"] & ~table["id_ambiguous"]
    radius = round(0.15 * fps)
    center = np.arange(radius, available.shape[1] - radius)
    results: list[dict[str, Any]] = []
    for p, identity in enumerate(ids):
        xy = table["torso_measured_m"][p, :, :2]
        heading = table["reference_rad"][p]
        good = np.convolve(
            available[p].astype(int), np.ones(2 * radius + 1), mode="valid"
        ) >= 0.80 * (2 * radius + 1)
        displacement = xy[center + radius] - xy[center - radius]
        speed = np.linalg.norm(displacement, axis=-1) * fps / (2 * radius)
        direction = np.arctan2(displacement[:, 1], displacement[:, 0])
        angle = np.abs(np.rad2deg(angle_difference(direction, heading[center])))
        heading_change = np.abs(
            np.rad2deg(
                angle_difference(heading[center + radius], heading[center - radius])
            )
        )
        forward = table["forward_rad"][p]
        ends = np.stack((center - radius, center + radius), axis=-1)
        endpoint_error = np.abs(
            np.rad2deg(angle_difference(forward[ends], heading[ends]))
        )
        reference_step = np.abs(np.rad2deg(angle_difference(heading[1:], heading[:-1])))
        large_steps = np.convolve(
            (reference_step > 30).astype(int), np.ones(2 * radius), mode="valid"
        )
        for kind, eligible, merit in (
            ("stationary", good & (speed <= 0.15) & (heading_change <= 10), -speed),
            (
                "lateral",
                good
                & (speed >= 0.80)
                & (angle >= 65)
                & (angle <= 115)
                & (heading_change <= 35),
                speed,
            ),
            (
                "geometry_turn",
                good
                & (heading_change >= 50)
                & (endpoint_error <= 40).all(-1)
                & (large_steps == 0),
                heading_change,
            ),
        ):
            options = np.flatnonzero(eligible)
            if len(options):
                f = int(center[options[np.argmax(merit[options])]])
                results.append(
                    {
                        "kind": kind,
                        "player": int(identity),
                        "player_index": p,
                        "centre": f,
                        "merit": float(np.max(merit[options])),
                        "window": [f - radius, f + radius + 1],
                    }
                )
        for f, side in shots:
            if (
                radius <= f < len(heading) - radius
                and available[p, f]
                and (side == 0 or side == table["side"][p, f])
            ):
                # The ball-event side is annotated. Wrist speed only ranks the
                # illustrative player on that side and makes no hitter label.
                wrists = table["observed_xyz_court_m"][p, [f - 2, f + 2], 9:11, :]
                speeds = np.linalg.norm(wrists[1] - wrists[0], axis=-1) * fps / 4
                if np.isfinite(speeds).any():
                    results.append(
                        {
                            "kind": "shot",
                            "player": int(identity),
                            "player_index": p,
                            "centre": f,
                            "merit": float(np.nanmax(speeds)),
                            "window": [f - radius, f + radius + 1],
                        }
                    )
    return results


def select_windows(
    clips: list[dict[str, Any]], tables: dict[str, dict[str, np.ndarray]]
) -> list[dict[str, Any]]:
    kinds = (
        "mesh_gap_reappearance",
        "reversal_or_unresolved",
        "geometry_turn",
        "clip_or_body_boundary",
        "stationary",
        "lateral",
        "shot",
        "storage_wrap",
    )
    samples: list[dict[str, Any]] = []
    for kind in kinds:
        options = [row for row in clips if row["kind"] == kind]
        selected_clips = {row["clip_id"] for row in samples}
        if len(selected_clips) >= 6:
            options = [row for row in options if row["clip_id"] in selected_clips]
        if not options:
            continue
        window = min(
            options,
            key=lambda row: (
                -row["merit"],
                row["clip_id"],
                row["centre"],
                row["player"],
            ),
        ).copy()
        p, f = window["player_index"], window["centre"]
        table = tables[window["clip_id"]]
        width = table["frame"].shape[1]
        span = [int(v) for v in window["window"] if 0 <= v < width]
        evidence_frames = sorted(set([f, *span, max(0, f - 2), min(width - 1, f + 2)]))
        window["evidence"] = [
            {
                "clip_frame": t,
                "source_frames": dict(
                    zip(CAMERAS, table["source_frames"][p, t].tolist(), strict=True)
                ),
                "source_detector_rows": table["source_rows"][p, t].tolist(),
                "near_detector_rows": table["near_best_detector_row"][p, t].tolist(),
                "clip_t_s": float(table["clip_t_s"][p, t]),
                "global_t_s": float(table["global_t_s"][p, t]),
                "mesh_valid": bool(table["mesh_valid"][p, t]),
                "observed_views": int(table["observed_views"][p, t]),
                "body_source_camera": int(table["body_source_camera"][p, t]),
                "body_segment": int(table["body_segment"][p, t]),
                "global_id_index": int(table["global_id"][p, t]),
                "forward_deg": finite_number(np.rad2deg(table["forward_rad"][p, t])),
                "reference_deg": finite_number(
                    np.rad2deg(table["reference_rad"][p, t])
                ),
                "strong_reference": bool(table["reference_strong"][p, t]),
                "max_torso_residual_px": finite_number(
                    table["mesh_reprojection_px"][p, t]
                ),
                "num_measured_joints": int(table["num_measured_joints"][p, t]),
                "root_rejection": int(table["root_rejection"][p, t]),
                "placement_mesh_valid": bool(table["placed_mesh_valid"][p, t]),
                "gap_cause": GAP_CAUSES[table["gap_cause"][p, t]],
            }
            for t in evidence_frames
        ]
        samples.append(window)
    return samples


def finite_number(value: Any) -> float | None:
    return float(value) if np.isfinite(value) else None


def group_windows(
    clip_id: str,
    clip_table: dict[str, np.ndarray],
    fps: float,
    gaps: list[dict[str, Any]],
    jumps: list[dict[str, Any]],
    shots: list[list[int]],
    ids: np.ndarray,
) -> list[dict[str, Any]]:
    frames = clip_table["mesh_valid"].shape[1]
    windows = normal_windows(clip_table, shots, fps, ids)
    for gap in gaps:
        a, b = gap["start"], gap["stop"]
        if gap["internal"]:
            centre = (a + b - 1) // 2
            # Short eligible disappearance is most relevant. Prefer loss with
            # fewer 3D views among windows of equal eligibility and length.
            windows.append(
                {
                    "kind": "mesh_gap_reappearance",
                    "player": gap["player"],
                    "player_index": gap["player_index"],
                    "centre": centre,
                    "window": [a - 1, b],
                    "merit": (1000 if gap["eligible_020"] else 0)
                    + min(gap["n"], 12)
                    - 0.001 * gap["n"],
                    "gap": gap,
                }
            )
        elif gap["n"] > 0:
            centre = b if a == 0 and b < frames else max(a - 1, 0)
            windows.append(
                {
                    "kind": "clip_or_body_boundary",
                    "player": gap["player"],
                    "player_index": gap["player_index"],
                    "centre": centre,
                    "window": [a, min(b, frames - 1)],
                    "merit": min(gap["n"], 90),
                    "gap": gap,
                }
            )
    for jump in jumps:
        category = jump["class"]
        kind = {
            JUMP_CAUSES[0]: "storage_wrap",
            JUMP_CAUSES[1]: "reversal_or_unresolved",
            JUMP_CAUSES[2]: "clip_or_body_boundary",
            JUMP_CAUSES[3]: "geometry_turn",
            JUMP_CAUSES[4]: "reversal_or_unresolved",
        }[category]
        magnitude = abs(
            jump["change_deg"]
            if "change_deg" in jump
            else (jump["adjacent_motion_deg"] or 0)
        )
        merit = magnitude + (1000 if category == JUMP_CAUSES[1] else 0)
        if category == JUMP_CAUSES[0]:
            merit = (1000 if jump["storage_wrap"] else 0) - magnitude
        windows.append(
            {
                "kind": kind,
                "player": jump["player"],
                "player_index": jump["player_index"],
                "centre": jump["centre"],
                "window": [jump["start"], jump["stop"] - 1],
                "merit": merit,
                "jump": jump,
            }
        )
    return [{**row, "clip_id": clip_id} for row in windows]


def clip_summary(
    clip: dict[str, Any], table: dict[str, np.ndarray], verify: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    fps, clip_id = clip["fps"], clip["clip_id"]
    ids = table["player_id"][:, 0]
    gaps, jumps = mesh_episodes(table, fps, ids), jump_episodes(table, fps, ids)
    artificial = artificial_windows(table, ids)
    n20, n50 = cutoff_frames(fps)
    row = {
        "clip_id": clip_id,
        "fps": fps,
        "frames": table["mesh_valid"].shape[1],
        "mesh_gap_count": len(gaps),
        "mesh_gap_lengths_by_frames": dict(Counter(g["n"] for g in gaps)),
        "mesh_gap_frames": sum(g["n"] for g in gaps),
        "mesh_gap_seconds": sum(g["seconds"] for g in gaps),
        "cause": stats_by_cause(table, fps),
        "nmax_020_050": [n20, n50],
        "effective_seconds_020_050": [n20 / fps, n50 / fps],
        "internal_gaps": sum(g["internal"] for g in gaps),
        "v5_endpoint_same": sum(g["v5_same_endpoint_id"] for g in gaps),
        "v5_track_identity_status": table["identity_status"][:, 0].tolist(),
        "plausible_by_length_only": {
            k: sum(g["internal"] and g["n"] <= n for g in gaps)
            for k, n in (("020", n20), ("050", n50))
        },
        "eligible_gap_counts": {
            k: sum(g[f"eligible_{k}"] for g in gaps) for k in ("020", "050")
        },
        "eligible_gap_frames": {
            k: sum(g["n"] for g in gaps if g[f"eligible_{k}"]) for k in ("020", "050")
        },
        "near_low_score_gap_frames": int(
            (
                ~table["mesh_valid"]
                & (table["near_retained_score_below_050"] > 0).any(-1)
            ).sum()
        ),
        "placement_loss_detail": {
            "root_rejection_codes": dict(
                Counter(
                    table["root_rejection"][
                        (table["gap_cause"] == 5) & ~table["root_valid"]
                    ].tolist()
                )
            ),
            "heading_invalid_given_root": int(
                (
                    (table["gap_cause"] == 5)
                    & table["root_valid"]
                    & ~table["heading_valid"]
                ).sum()
            ),
            "mesh_reprojection_above_gate_with_heading": int(
                (
                    (table["gap_cause"] == 5)
                    & table["heading_valid"]
                    & (table["mesh_reprojection_px"] > verify["placement_mesh_gate_px"])
                ).sum()
            ),
        },
        "exit_proxy_frames": int((~table["mesh_valid"] & table["exit_proxy"]).sum()),
        "jump_cause": {
            k: {
                "n": sum(r["class"] == k for r in jumps),
                "seconds": sum(r["seconds"] for r in jumps if r["class"] == k),
            }
            for k in JUMP_CAUSES
        },
        "geometry": geometry_counts(table),
        "artificial_windows": len(artificial),
        "artificial_heading_windows": sum(a["strong_heading_case"] for a in artificial),
        "verification": verify,
        "gaps": gaps,
        "jumps": jumps,
        "injection_windows": artificial,
    }
    if row["mesh_gap_frames"] != np.count_nonzero(~table["mesh_valid"]):
        raise ValueError("Gap episodes do not cover the observed loss mask")
    return row, group_windows(
        clip_id, table, fps, gaps, jumps, verify["shot_frames"], ids
    )


def write_csv_summary(output: Path, summaries: list[dict[str, Any]]) -> None:
    with (output / "per-clip.csv").open("w", newline="") as handle:
        out = csv.writer(handle, lineterminator="\n")
        causes = [*GAP_CAUSES[1:], *JUMP_CAUSES]
        out.writerow(
            [
                "clip",
                "frames",
                "player_frames",
                "mesh_gap_episodes",
                "mesh_gap_frames",
                "mesh_gap_s",
                "internal_episodes",
                "v5_same_endpoint_id",
                "eligible_020_episodes",
                "eligible_020_frames",
                "eligible_050_episodes",
                "eligible_050_frames",
                "reference_signed",
                "reference_strong",
                *[f"{name}_{unit}" for name in causes for unit in ("episodes", "s")],
            ]
        )
        for clip in summaries:
            counts = [
                (clip["cause"][name]["episodes"], clip["cause"][name]["seconds"])
                for name in GAP_CAUSES[1:]
            ]
            counts.extend(
                (clip["jump_cause"][name]["n"], clip["jump_cause"][name]["seconds"])
                for name in JUMP_CAUSES
            )
            out.writerow(
                [
                    clip["clip_id"],
                    clip["frames"],
                    clip["geometry"]["player_frames"],
                    clip["mesh_gap_count"],
                    clip["mesh_gap_frames"],
                    clip["mesh_gap_seconds"],
                    clip["internal_gaps"],
                    clip["v5_endpoint_same"],
                    clip["eligible_gap_counts"]["020"],
                    clip["eligible_gap_frames"]["020"],
                    clip["eligible_gap_counts"]["050"],
                    clip["eligible_gap_frames"]["050"],
                    clip["geometry"]["face_signed_frames"],
                    clip["geometry"]["strong_signed_frames"],
                    *[v for pair in counts for v in pair],
                ]
            )


def run(root: Path, output: Path, stores: Path, only_clip: str | None) -> None:
    manifest = freeze(root)
    validation = [v for v in manifest["clips"] if v["split"] == "val"]
    if only_clip:
        validation = [v for v in validation if v["clip_id"] == only_clip]
        if len(validation) != 1:
            raise ValueError(f"Requested clip is outside validation: {only_clip}")
    link_ref = manifest["identity"]["player_identity_links"]
    links = read_json(root / link_ref["path"], link_ref["sha256"])
    output.mkdir(parents=True, exist_ok=False)
    tables, summaries, all_windows = {}, [], []
    for clip in validation:
        start = perf_counter()
        table, verify = clip_table(root, clip, stores)
        entries = [
            entry for entry in links["links"] if entry["clip_id"] == clip["clip_id"]
        ]
        if [e["player_track_id"] for e in entries] != table["player_id"][:, 0].tolist():
            raise ValueError("v5 identity links do not match the scene track IDs")
        for p, entry in enumerate(entries):
            if entry["status"] == "accepted":
                expected = links["registry_ids"].index(entry["global_player_id"])
                if not np.all(table["global_id"][p] == expected):
                    raise ValueError("v5 accepted identity differs from per-frame IDs")
        summary, windows = clip_summary(clip, table, verify)
        summary["seconds_d0"] = perf_counter() - start
        print(
            f"{clip['clip_id']}: {summary['seconds_d0']:.3f}s, {summary['mesh_gap_count']} mesh gaps",
            flush=True,
        )
        all_windows.extend(windows)
        summaries.append(summary)
        tables[clip["clip_id"]] = table
    selected = select_windows(all_windows, tables)
    (output / "windows.json").write_bytes(json_bytes(selected))
    frame_tables = {key: flat_table(table) for key, table in tables.items()}
    flat = {
        key: np.concatenate([t[key] for t in frame_tables.values()])
        for key in next(iter(frame_tables.values()))
    }
    np.savez_compressed(
        output / "player-frames.npz",
        **flat,
        clip_id=np.concatenate(
            [np.full(len(t["frame"]), k) for k, t in frame_tables.items()]
        ),
    )
    manifest["validation_review_windows_sha256"] = sha256(output / "windows.json")
    manifest["validation_diagnostic_clips"] = [v["clip_id"] for v in validation]
    manifest["artificial_gap_frames"] = ARTIFICIAL_GAPS
    write_manifest(manifest, output / "evaluation-manifest.json")
    write_csv_summary(output, summaries)
    # Store large frame/episode arrays locally and summarize them in the versioned record.
    details = {
        p["clip_id"]: {k: p.pop(k) for k in ("gaps", "jumps", "injection_windows")}
        for p in summaries
    }
    (output / "episodes.json").write_bytes(json_bytes(details))
    metrics = {
        "source_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "diagnostic_source_sha256": {
            name: sha256(Path(__file__).parent / name)
            for name in (
                "diagnose.py",
                "episodes.py",
                "geometry.py",
                "inputs.py",
                "observations.py",
            )
        },
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "clip_count": len(summaries),
        "elapsed_per_clip_quantiles_s": quantiles(
            np.array([p["seconds_d0"] for p in summaries])
        ),
        "evaluation_manifest_sha256": sha256(output / "evaluation-manifest.json"),
        "artifacts_sha256": {
            name: sha256(output / name)
            for name in (
                "windows.json",
                "episodes.json",
                "per-clip.csv",
                "player-frames.npz",
            )
        },
        "geometry_total": geometry_counts(flat),
        "clips": summaries,
    }
    (output / "metrics.json").write_bytes(json_bytes(metrics))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--benchmark", type=Path, default=BENCHMARK)
    args.add_argument(
        "--upstream-stores",
        type=Path,
        default=Path("data").resolve().parent / ".worktree-outputs",
    )
    args.add_argument("--output", type=Path, required=True)
    args.add_argument("--only-clip", help="Optional validation clip for a timing pilot")
    cli = args.parse_args()
    run(cli.benchmark, cli.output, cli.upstream_stores, cli.only_clip)
