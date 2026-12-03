"""Validation-only E012 orientation diagnosis using the frozen E002 bundles."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from src.tennis_scene.evaluation.body_placement.__main__ import (
    VALIDATION_REFERENCE,
    Bundle,
    _reference_evidence,
    _scope,
    _validation_pins,
)
from src.tennis_scene.evaluation.body_placement.heading import (
    HeadingReason,
    _front_from_pair,
    heading_reference_columns,
    physical_heading_rad,
)
from src.tennis_scene.evaluation.body_placement.publication import (
    PlacedBody,
    PublicationDifference,
)
from src.tennis_scene.evaluation.body_placement.scoring import (
    BOOTSTRAP_SEED,
    REPLICATES,
    HeadingReference,
    wrap,
)
from src.tennis_scene.evaluation.body_placement.stages import renderer_rotation
from src.tennis_scene.evaluation.body_placement.v6 import (
    _body_axes,
    _published_arrays,
    open_released_clip,
    read_benchmark,
)
from src.tennis_scene.meiji_v6.inputs import FileChecks, regular_file, sha256_file
from src.tennis_scene.motion_alignment.mesh_placement import interpolate_rotations

EVAL = "9bdf7f649946b5942475cb6eb52db7cb39ac7c28"
E002_HASHES = {
    "reference/receipt.json": "0fc43ab5cf86765b2711bd2fe5caaf63d925fe28f28e06a7f4cd974d82e66fb5",
    "baseline/receipt.json": "a66579c82324f28b0364f7ec5a7b4e76ded99ef8525a944afee71a77a0229e4c",
    "report.json": "2d191c4a93a565ee8f4a17e5759f51ad9664f90f935fced8784a9b1376499a2f",
}
E006_SHA = "0e52155e56e027df993ca3d4756176542f15f6cf402e7dc63bc6330b6a9ba158"
E008_SHA = "1639f5ecc2b96d2e2bc5b6f53143cf1fe9eb6c0bcd0e79417b468dc8abe4cdf2"
REGRESSOR_SHA = "bacdaf756629493994cc869f4c27d179f5e4a5d06b8797ee3dcb94571522079f"
TORSO = [5, 6, 11, 12]
FACE = [0, 3, 4]
SWAP_PAIRS = ("shoulders", "hips", "eyes", "ears")
JOINT_NAMES = {
    0: "nose",
    1: "leye",
    2: "reye",
    3: "lear",
    4: "rear",
    5: "lshoulder",
    6: "rshoulder",
    11: "lhip",
    12: "rhip",
}
H008 = {
    "clip_002": [(1, 416, 429)],
    "clip_012": [(1, 217, 237), (1, 322, 338)],
    "clip_063": [(3, 309, 321)],
}
E010_ROWS = {
    "clip_002": [(1, 431)],
    "clip_012": [(3, 780), (3, 784)],
    "clip_023": [(4, 1572)],
}
CONTROL_ANCHORS = {"clip_002": (1, 423), "clip_023": (4, 1568)}


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def csv_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        if rows:
            writer = csv.DictWriter(file, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def number(value):
    return float(value) if np.isfinite(value) else None


def error_deg(a, b):
    return np.abs(np.rad2deg(wrap(a - b)))


def sha_check(path, expected, hashes):
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"SHA-256 differs for {path}: {actual} != {expected}")
    hashes[str(path)] = actual


def baseline_mesh_axis(vertices, rotation, roots, regressor, mask):
    """Match E006's transform-before-regression arithmetic on the four torso joints."""
    contributing = np.flatnonzero(regressor.any(axis=0))
    players, frames = np.nonzero(mask)
    joints = np.empty((len(players), 4, 3), np.float32)
    for start in range(0, len(players), 32):
        batch = slice(start, start + 32)
        rows = players[batch], frames[batch]
        world = vertices[rows][:, contributing] @ rotation[rows].swapaxes(-2, -1)
        world += roots[rows][:, None]
        joints[batch] = np.einsum("jv,bvc->bjc", regressor[:, contributing], world)
    rightward = joints[:, [1, 3], :2] - joints[:, [0, 2], :2]
    widths = np.linalg.norm(rightward.astype(np.float64), axis=-1)
    normals = np.divide(
        rightward[..., [1, 0]] * (-1.0, 1.0),
        widths[..., None],
        out=np.full_like(rightward, np.nan, dtype=np.float64),
        where=widths[..., None] > 1e-8,
    )
    angles = np.arctan2(normals[..., 1], normals[..., 0])
    doubled = np.exp(2j * angles).sum(axis=-1)
    axis = np.where(np.abs(doubled) > 1e-8, np.angle(doubled) / 2, np.nan)
    output = np.full(mask.shape, np.nan)
    output[mask] = axis
    return output


def source_rotations(source, segments):
    rotations = np.full((*segments.shape, 3, 3), np.nan)
    for player, body in enumerate(source.placement.recovered.bodies):
        camera = source.placement.cameras[
            source.timeline.camera_ids.index(body.camera_id)
        ]
        for seg_id, segment in enumerate(body.segments):
            frames = np.flatnonzero(segments[player] == seg_id)
            incam = interpolate_rotations(
                segment.parameters.global_orient, segment.source_frames, frames
            )
            rotations[player, frames] = (
                camera.rotation.T @ Rotation.from_rotvec(incam).as_matrix()
            )
    return rotations


def heading_step(values, segments):
    output = np.full(values.shape, np.nan)
    same = (segments[:, 1:] == segments[:, :-1]) & (segments[:, 1:] >= 0)
    output[:, 1:] = np.where(same, error_deg(values[:, 1:], values[:, :-1]), np.nan)
    return output


def angle_from_vector(xy):
    return np.arctan2(xy[..., 1], xy[..., 0])


def facing(delta_deg):
    if delta_deg is None:
        return "unknown"
    if delta_deg <= 60:
        return "front"
    if delta_deg >= 120:
        return "back"
    return "side"


def interval_groups(mask, evaluable, segments):
    """Bridge one unavailable row with matching segment IDs on all three rows."""
    for player, flags in enumerate(mask):
        hits = np.flatnonzero(flags)
        if not len(hits):
            continue
        distance = np.diff(hits)
        ids = segments[player, hits]
        bridged = (distance == 2) & ~evaluable[player, hits[:-1] + 1]
        bridged &= segments[player, hits[:-1] + 1] == ids[:-1]
        boundaries = (
            np.flatnonzero((ids[1:] != ids[:-1]) | ((distance != 1) & ~bridged)) + 1
        )
        for members in np.split(hits, boundaries):
            yield player, members


def format_group(clip_id, p, members, keys, values, name):
    a, b = int(members[0]), int(members[-1])
    window = (p, members)
    body_segment = int(keys["body_segment_id"][p, a])
    segment_frames = np.flatnonzero(keys["body_segment_id"][p] == body_segment)
    strong = values["strong"][window]
    err = values["heading_error_deg"][window]
    source_to_camera = values["gvhmr_to_rep_camera_deg"][window]
    nearest_mid = int(members[np.argmin(abs(members - (a + b) / 2))])
    return {
        "id": name,
        "clip": clip_id,
        "player": int(keys["raw_player_id"][p, a]),
        "segment": body_segment,
        "start": a,
        "middle": nearest_mid,
        "end": b,
        "frames": len(members),
        "bridge_frames": " ".join(map(str, np.setdiff1d(np.arange(a, b + 1), members))),
        "strong": int(strong.sum()),
        "strong_ge135": int((strong & (err >= 135)).sum()),
        "weak_ge90": int((~strong & (err >= 90)).sum()),
        "direct_ge135": int((err >= 135).sum()),
        "error_min_deg": number(err.min()),
        "error_max_deg": number(err.max()),
        "axis_offset_min_deg": number(values["axis_offset_deg"][window].min()),
        "axis_offset_max_deg": number(values["axis_offset_deg"][window].max()),
        "axis_error_median_deg": number(
            np.median(values["mesh_axis_error_deg"][window])
        ),
        "segment_start": int(segment_frames[0]),
        "segment_end": int(segment_frames[-1]),
        "nearest_segment_edge_frames": min(
            a - int(segment_frames[0]), int(segment_frames[-1]) - b
        ),
        "representative_camera": values["rep_camera"][p, a],
        "gvhmr_rep_facing": dict(
            Counter(facing(number(deg)) for deg in source_to_camera)
        ),
        "members": members.tolist(),
    }


def close_control(values, keys, anchor):
    person, near = anchor
    player = int(np.flatnonzero(keys["raw_player_id"][:, 0] == person)[0])
    segments = keys["body_segment_id"]
    valid = values["strong"] & (values["heading_error_deg"] < 10)
    valid[player] &= segments[player] == segments[player, near]
    segments_runs = [
        m
        for p, m in interval_groups(valid, np.ones_like(valid), segments)
        if p == player and len(m) >= 13
    ]
    run = min(segments_runs, key=lambda m: abs(m - near).min())
    midpoint = np.clip(near, int(run[0]) + 6, int(run[-1]) - 6)
    return player, np.arange(midpoint - 6, midpoint + 7)


def load_evidence(args):
    hashes = {}
    for file, digest in E002_HASHES.items():
        sha_check(args.e002 / file, digest, hashes)
    sha_check(args.e006, E006_SHA, hashes)
    sha_check(args.e008, E008_SHA, hashes)
    sha_check(args.regressor, REGRESSOR_SHA, hashes)
    score = read_json(args.e002 / "report.json")
    assert score["split"] == "val" and score["evaluation_commit"] == EVAL
    assert score["evaluation_source_dirty"] is False
    clips = read_benchmark(args.benchmark, args.manifest, "val")
    assert len(clips) == 11
    hashes[str(args.benchmark / "manifest.json")] = score["benchmark_sha256"]
    hashes[str(args.manifest)] = score["evaluation_sha256"]
    sha_check(
        VALIDATION_REFERENCE,
        "a17461009b424909c44503290be2ab3a3380e3225d336f600d1339c82e121d01",
        hashes,
    )
    pins = _validation_pins(clips)
    bundles = []
    for name, kind in (("baseline", "replay"), ("reference", "reference")):
        bundle = Bundle.read(args.e002 / name, kind, _scope("val", None))
        bundle.verify_clips(clips)
        assert bundle.receipt_sha256 == score[name]["receipt_sha256"]
        assert bundle.receipt["commit"] == EVAL
        assert (
            bundle.receipt["source_dirty"] is False
            and bundle.receipt["placement_overrides"] == {}
        )
        hashes.update(
            {str(bundle.root / r["file"]): r["sha256"] for r in bundle.receipt["clips"]}
        )
        bundles.append(bundle)
    regressor = (
        torch.load(args.regressor, map_location="cpu", weights_only=True)
        .float()
        .numpy()[TORSO]
    )
    assert regressor.shape == (4, 6890) and np.allclose(regressor.sum(-1), 1, atol=1e-4)
    return clips, pins, *bundles, score, regressor, hashes


def reference_trace(source):
    people = source.inputs.people
    skeleton, grouped = people.skeleton, people.grouped
    return {
        "camera_ids": np.asarray(source.timeline.camera_ids),
        "measured_joints_court_m": np.where(
            skeleton.valid[..., None], skeleton.positions, np.nan
        ),
        "measured_joints_valid": skeleton.valid,
        "triangulation_inliers": skeleton.inliers.swapaxes(1, 2)
        & skeleton.valid[..., None, :],
        "triangulation_reprojection_px": skeleton.reprojection_px.swapaxes(1, 2),
        "observations_px": grouped.uv_px.swapaxes(1, 2),
        "observation_visibility": grouped.visibility.swapaxes(1, 2),
        "observation_confidence": grouped.confidence.swapaxes(1, 2),
        "frame_ambiguous": people.frame_ambiguous,
        "id_ambiguous": people.id_ambiguous,
    }


def collect_clip(
    source, trace, baseline, reference, pinned, benchmark, checks, regressor
):
    keys, camera_ids, samples = _body_axes(source)
    np.testing.assert_array_equal(keys, baseline["keys"])
    np.testing.assert_array_equal(keys, reference.keys)
    ref_proof = _reference_evidence(reference, source.timeline.clip_id, pinned)
    columns = heading_reference_columns(trace, source.placement.cameras)
    np.testing.assert_array_equal(
        columns["heading_score_mask"], reference.heading_score_mask
    )
    np.testing.assert_array_equal(
        columns["reference_heading_rad"], reference.reference_heading_rad
    )
    assert ref_proof.keys() == {"heading_score_mask", "reference_heading_rad"}
    public = _published_arrays(
        benchmark,
        source.benchmark,
        checks,
        "smpl_vertices_local",
        "player_yaw",
        "smpl_global_orient",
        "player_smpl_valid",
        "player_track_ids",
        "player_valid",
        "player_heading_valid",
        "player_rejection_code",
        "player_position",
    )
    mesh, geometry, heading = (
        baseline["mesh_valid"],
        reference.reference_heading_rad,
        baseline["heading_rad"],
    )
    np.testing.assert_array_equal(
        public["player_track_ids"], keys["raw_player_id"][:, 0]
    )
    public_rot = renderer_rotation(
        public["player_yaw"], public["smpl_global_orient"], public["player_smpl_valid"]
    )
    published = PlacedBody(
        public["player_valid"],
        public["player_heading_valid"],
        public["player_smpl_valid"],
        public["player_rejection_code"],
        public["player_position"],
        public["player_yaw"],
        physical_heading_rad(public_rot, public["player_smpl_valid"]),
    )
    parity = PublicationDifference.compare(PlacedBody.from_arrays(baseline), published)
    parity.require_equivalence(source.timeline.clip_id)
    replay_rotation = renderer_rotation(
        baseline["yaw_rad"], public["smpl_global_orient"], mesh
    )
    replay_heading = physical_heading_rad(replay_rotation, mesh)
    available = mesh & np.isfinite(heading) & np.isfinite(geometry)
    assert (keys["body_segment_id"][available] >= 0).all()
    replay_delta = error_deg(replay_heading[available], heading[available]).max(
        initial=0
    )
    assert replay_delta < 5e-5
    axis = baseline_mesh_axis(
        public.pop("smpl_vertices_local"),
        replay_rotation,
        baseline["root_position_m"],
        regressor,
        available,
    )
    axial = (axis - geometry + np.pi / 2) % np.pi - np.pi / 2
    axis_offset = error_deg(heading, geometry + axial)
    evaluable = available & np.isfinite(axis_offset)
    direct_error = np.where(available, error_deg(heading, geometry), np.nan)
    flags = evaluable & (axis_offset >= 135)
    direct_flags = available & (direct_error >= 135)
    segments = keys["body_segment_id"]

    xyz, valid = trace["measured_joints_court_m"], trace["measured_joints_valid"]
    hip, _ = _front_from_pair(xyz, valid, (11, 12), 0.12)
    shoulder, _ = _front_from_pair(xyz, valid, (5, 6), 0.12)
    face = xyz[..., 0, :2] - xyz[..., 3:5, :2].mean(axis=-2)
    face_heading = np.where(
        np.linalg.norm(face, axis=-1) > 1e-8, angle_from_vector(face), np.nan
    )
    face_shared = trace["triangulation_inliers"][..., FACE].all(axis=-1)
    source_heading = physical_heading_rad(
        source_rotations(source, segments), segments >= 0
    )
    centers = np.asarray([c.center[:2] for c in source.placement.cameras])
    root = np.where(
        baseline["root_valid"][..., None], baseline["root_position_m"], np.nan
    )
    camera_angles = angle_from_vector(centers - root[..., None, :2])
    rep_angle = np.take_along_axis(camera_angles, camera_ids[..., None], axis=-1)[
        ..., 0
    ]
    rep_angle[segments < 0] = np.nan
    values = {
        "strong": reference.heading_score_mask,
        "strong_before_swap": columns["reference_heading_strong"],
        "ref_reason": columns["reference_heading_reason"],
        "reference_support_views": columns["reference_heading_support_views"],
        "torso_label_conflict": columns["reference_torso_label_conflict"],
        "mesh": mesh,
        "root_valid": baseline["root_valid"],
        "root_reason": baseline["root_reason"],
        "axis_flag": flags,
        "direct_flag": direct_flags,
        "mesh_deg": np.rad2deg(np.where(mesh, heading, np.nan)),
        "ref_deg": np.rad2deg(geometry),
        "heading_error_deg": direct_error,
        "axis_offset_deg": axis_offset,
        "mesh_axis_error_deg": np.abs(np.rad2deg(axial)),
        "raw_face_cue_deg": np.rad2deg(face_heading),
        "raw_face_cue_norm_m": np.linalg.norm(face, axis=-1),
        "face_cue_common_inlier_views": face_shared.sum(axis=-1),
        "shoulder_label_deg": np.rad2deg(angle_from_vector(shoulder)),
        "hip_label_deg": np.rad2deg(angle_from_vector(hip)),
        "shoulder_label_to_face_deg": error_deg(
            angle_from_vector(shoulder), face_heading
        ),
        "hip_label_to_face_deg": error_deg(angle_from_vector(hip), face_heading),
        "shoulder_label_to_ref_deg": error_deg(angle_from_vector(shoulder), geometry),
        "hip_label_to_ref_deg": error_deg(angle_from_vector(hip), geometry),
        "swap_tested_pairs": columns["reference_lr_swap_tested"].sum(axis=(-1, -2)),
        "swap_suspect_pairs": columns["reference_lr_swap_suspect"].sum(axis=(-1, -2)),
        "rep_camera": np.where(camera_ids >= 0, trace["camera_ids"][camera_ids], ""),
        "gvhmr_exact_knot": (samples[..., 0] >= 0)
        & (samples[..., 0] == samples[..., 1]),
        "gvhmr_deg": np.rad2deg(source_heading),
        "gvhmr_to_rep_camera_deg": error_deg(source_heading, rep_angle),
        "gvhmr_to_ref_deg": error_deg(source_heading, geometry),
        "mesh_to_gvhmr_deg": error_deg(np.where(mesh, heading, np.nan), source_heading),
        "gvhmr_step_deg": heading_step(source_heading, segments),
        "mesh_step_deg": heading_step(np.where(mesh, heading, np.nan), segments),
        "ref_step_deg": heading_step(geometry, segments),
        "frame_ambiguous": trace["frame_ambiguous"],
        "id_ambiguous": trace["id_ambiguous"],
    }
    return (
        keys,
        values,
        axes(evaluable, available, root, heading, geometry, camera_angles, face_shared),
        columns,
        parity.report(),
        float(replay_delta),
    )


def axes(evaluable, available, root, heading, geometry, camera_angles, face_shared):
    return {
        "evaluable": evaluable,
        "available": available,
        "root": root,
        "heading": heading,
        "geometry": geometry,
        "camera_angles": camera_angles,
        "face_shared": face_shared,
    }


def compare_scores(clip, values, world, previous):
    strong = values["strong"]
    scored = strong & world["available"]
    weak90 = ~strong & world["available"] & (values["heading_error_deg"] >= 90)
    errors = values["heading_error_deg"][scored]
    base = previous["baseline"]
    assert (
        int(scored.sum())
        == previous["support"]["heading_baseline_available"]
        == previous["support"]["heading_common"]
    )
    assert int(strong.sum()) == previous["support"]["heading_eligible"]
    assert (errors >= 135).sum() == base["severe_135_frames"]
    np.testing.assert_allclose(
        np.percentile(errors, 95), base["heading_p95_deg"], rtol=0, atol=1e-10
    )
    result = {
        "clip": clip,
        "scored": len(errors),
        "strong_eligible": int(strong.sum()),
        "weak_finite_mesh": int((~strong & world["available"]).sum()),
        "weak_ge90": int(weak90.sum()),
        "axis_unavailable_among_finite_mesh": int(
            (world["available"] & ~world["evaluable"]).sum()
        ),
        "severe_baseline": int((errors >= 135).sum()),
        "p95_baseline_deg": float(np.percentile(errors, 95)),
    }
    for key, flags in (
        ("axis", values["axis_flag"]),
        ("direct", values["direct_flag"]),
    ):
        there = flags[scored]
        flipped = np.where(there, 180.0 - errors, errors)
        np.testing.assert_allclose(
            flipped,
            error_deg(
                world["heading"][scored] + np.where(there, np.pi, 0),
                world["geometry"][scored],
            ),
            rtol=0,
            atol=1e-10,
        )
        result.update(
            {
                f"{key}_flagged": int(flags.sum()),
                f"{key}_strong_flagged": int(there.sum()),
                f"{key}_severe_overlap": int((there & (errors >= 135)).sum()),
                f"{key}_weak_ge90_overlap": int((flags & weak90).sum()),
                f"{key}_flipped_severe": int((flipped >= 135).sum()),
                f"{key}_new_severe": int(((flipped >= 135) & (errors < 135)).sum()),
                f"{key}_flipped_p95_deg": float(np.percentile(flipped, 95)),
            }
        )
    return result


def export_rows(clip, keys, values, world, source, trace, columns, window_memberships):
    frame_rows, view_rows = [], []
    for (p, f), membership in sorted(window_memberships.items()):
        row = {
            "clip": clip,
            "player": int(keys["raw_player_id"][p, f]),
            "frame": f,
            "segment": int(keys["body_segment_id"][p, f]),
            "interval_roles": " ".join(membership),
        }
        for field, array in values.items():
            value = array[p, f].item()
            row[field] = number(value) if isinstance(value, float) else value
        row["reference_reason_name"] = HeadingReason(row["ref_reason"]).name
        row["gvhmr_rep_facing"] = facing(row["gvhmr_to_rep_camera_deg"])
        row["face_inlier_cameras"] = " ".join(
            trace["camera_ids"][world["face_shared"][p, f]]
        )
        frame_rows.append(row)
        for view, cid in enumerate(source.timeline.camera_ids):
            entry = {
                k: row[k]
                for k in ("clip", "player", "frame", "segment", "interval_roles")
            }
            entry["camera"] = cid
            entry["source_frame"] = int(source.timeline.source_frames[f, view])
            entry["source_row"] = int(source.inputs.people.source_rows[p, view, f])
            entry["mesh_facing"] = (
                facing(
                    number(
                        error_deg(
                            world["heading"][p, f], world["camera_angles"][p, f, view]
                        )
                    )
                )
                if row["mesh"]
                else "unknown"
            )
            entry["reference_facing"] = facing(
                number(
                    error_deg(
                        world["geometry"][p, f], world["camera_angles"][p, f, view]
                    )
                )
            )
            entry["face_inlier_all"] = bool(world["face_shared"][p, f, view])
            for j, pair in enumerate(SWAP_PAIRS):
                entry[f"swap_{pair}_tested"] = bool(
                    columns["reference_lr_swap_tested"][p, f, view, j]
                )
                entry[f"swap_{pair}_suspect"] = bool(
                    columns["reference_lr_swap_suspect"][p, f, view, j]
                )
            visible = trace["observation_visibility"][p, f, view]
            uv = trace["observations_px"][p, f, view]
            for j, name in JOINT_NAMES.items():
                entry[f"{name}_x"] = number(uv[j, 0]) if visible[j] else None
                entry[f"{name}_y"] = number(uv[j, 1]) if visible[j] else None
                entry[f"{name}_dx_from_nose"] = (
                    number(uv[j, 0] - uv[0, 0]) if visible[j] and visible[0] else None
                )
                entry[f"{name}_confidence"] = (
                    number(trace["observation_confidence"][p, f, view, j])
                    if visible[j]
                    else None
                )
                entry[f"{name}_triangulation_inlier"] = bool(
                    trace["triangulation_inliers"][p, f, view, j]
                )
            view_rows.append(entry)
    return frame_rows, view_rows


def clip_media(source, benchmark, checks, hashes):
    clip = source.benchmark
    info = clip.evaluation["clip_json"]
    clip_json = regular_file(benchmark, info["path"])
    with checks.open(clip_json, info["sha256"]) as file:
        doc = json.load(file)
    hashes[str(clip_json)] = info["sha256"]
    assert doc["clip_id"] == clip.clip_id and doc["camera_ids"] == list(
        source.timeline.camera_ids
    )
    assert (
        doc["num_frames"] == len(source.timeline.frames)
        and doc["fps"] == source.timeline.fps
    )
    result = []
    for view, (pin, saved) in enumerate(
        zip(clip.evaluation["cameras"], doc["cameras"], strict=True)
    ):
        cid = source.timeline.camera_ids[view]
        video = source.placement.source.video(cid)
        path = regular_file(benchmark, pin["path"])
        assert cid == pin["camera_id"] == saved["camera_id"]
        assert path == clip_json.parent / saved["video"]
        assert pin["sha256"] == video.sha256
        assert (video.width, video.height) == (doc["width"], doc["height"])
        assert video.num_frames == pin["num_frames"] == doc["num_frames"]
        for field in ("source_fps", "source_frame_start", "source_frame_end"):
            assert pin[field] == saved[field]
        assert pin["source_frame_start"] == source.timeline.source_frames[0, view]
        assert pin["source_frame_end"] == source.timeline.source_frames[-1, view]
        # The renderer verifies the exact bytes before opening the video decoder.
        hashes[str(path)] = pin["sha256"]
        result.append(
            {
                "id": cid,
                "path": str(path),
                "sha256": pin["sha256"],
                "raw_recording_path": saved["source_path"],
                "frames": video.num_frames,
                "fps": video.fps,
                "width": video.width,
                "height": video.height,
                "source_frame_start": pin["source_frame_start"],
                "source_frame_end": pin["source_frame_end"],
                "letterbox": saved["letterbox"],
            }
        )
    return result


def plan_frames(case, p, source, trace, values, world):
    cases = []
    for position, native in (
        ("start", case["start"]),
        ("middle", case["middle"]),
        ("end", case["end"]),
    ):
        root = world["root"][p, native]
        heading, reference = world["heading"][p, native], world["geometry"][p, native]
        assert (
            np.isfinite(root).all() and np.isfinite(heading) and np.isfinite(reference)
        )
        directions = np.array(
            [[np.cos(h), np.sin(h), 0.0] for h in (heading, reference)]
        )
        arrow = np.vstack((root, root + 0.72 * directions))
        anchors = np.vstack((root + (0.0, 0.0, -0.95), root + (0.0, 0.0, 0.95)))
        cameras = []
        for v, camera in enumerate(source.placement.cameras):
            pixels, front = camera.project(np.vstack((arrow, anchors)))
            uv = trace["observations_px"][p, native, v]
            visibility = trace["observation_visibility"][p, native, v]
            inliers = trace["triangulation_inliers"][p, native, v]
            joints = {
                str(j): uv[j].astype(float).tolist()
                for j in JOINT_NAMES
                if visibility[j]
            }
            assert all(np.isfinite(xy).all() for xy in joints.values())
            projected = [
                point.tolist() if ok else None
                for point, ok in zip(pixels, front, strict=True)
            ]
            cameras.append(
                {
                    "id": camera.camera_id,
                    "source_frame": int(source.timeline.source_frames[native, v]),
                    "mesh_facing": facing(
                        number(error_deg(heading, world["camera_angles"][p, native, v]))
                    ),
                    "reference_facing": facing(
                        number(
                            error_deg(reference, world["camera_angles"][p, native, v])
                        )
                    ),
                    "uv": joints,
                    "inlier_joints": [j for j in JOINT_NAMES if inliers[j]],
                    "projected": projected,
                }
            )
        cases.append(
            {
                "position": position,
                "frame": native,
                "strong": bool(values["strong"][p, native]),
                "heading_error_deg": number(values["heading_error_deg"][p, native]),
                "views": cameras,
            }
        )
    return cases


def recovery_rows(recovered, clip, keys, values, groups):
    rows = []
    for row in recovered:
        if row["clip"] != clip:
            continue
        person, f = int(row["person_id"]), int(row["frame"])
        p = int(np.flatnonzero(keys["raw_player_id"][:, 0] == person)[0])
        seg = keys["body_segment_id"][p, f]
        assert not values["mesh"][p, f]
        # Match the raw local ID and recorded segment, including absent segments (-1).
        assert int(row["saved_segment_id"]) == seg
        in_span = [
            g["id"]
            for g in groups
            if g["player"] == person
            and g["segment"] == seg
            and g["start"] <= f <= g["end"]
        ]
        near = [
            g["id"]
            for g in groups
            if g["player"] == person
            and g["segment"] == seg
            and min(abs(f - i) for i in g["members"]) <= 5
        ]
        rows.append(
            {
                "clip": clip,
                "player": person,
                "frame": f,
                "segment": int(seg),
                "source": row["source"],
                "flagged": bool(values["axis_flag"][p, f]),
                "interval_span": " ".join(in_span),
                "within_5_same_segment": " ".join(near),
                "ref_is_strong": row["reference_is_strong"],
                "candidate_reference_error_deg": row["reference_error_deg"],
            }
        )
    return rows


def include(membership, frame_count, player, start, end, label):
    for frame in range(max(0, start), min(frame_count, end + 1)):
        membership.setdefault((player, frame), []).append(label)


def add_context(membership, frame_count, player, group):
    start, end, members = group["start"], group["end"], set(group["members"])
    for frame in range(start - 3, end + 4):
        if frame in members:
            role = "member"
        elif frame < start:
            role = "before"
        elif frame > end:
            role = "after"
        else:
            role = "gap"
        include(membership, frame_count, player, frame, frame, group["id"] + ":" + role)


def bootstrap_hypothetical(scores):
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, len(scores), (REPLICATES, len(scores))
    )
    metrics = {}
    for kind in ("axis", "direct"):
        result = {}
        for metric, base_field, flip_field, aggregate in (
            ("severe_ge135", "severe_baseline", f"{kind}_flipped_severe", np.sum),
            (
                "clip_mean_p95_deg",
                "p95_baseline_deg",
                f"{kind}_flipped_p95_deg",
                np.mean,
            ),
        ):
            base = np.asarray([row[base_field] for row in scores])
            flipped = np.asarray([row[flip_field] for row in scores])
            delta = flipped - base
            result[metric] = {
                "delta": float(aggregate(delta)),
                "paired_delta_ci95": np.percentile(
                    aggregate(delta[draws], axis=1), [2.5, 97.5]
                ).tolist(),
                "improved_clips": int((delta < 0).sum()),
                "worsened_clips": int((delta > 0).sum()),
            }
        metrics[kind] = result
    return metrics


def run(args):
    clips, pins, baseline, reference, e002_score, regressor, hashes = load_evidence(
        args
    )
    reports = {row["clip_id"]: row for row in e002_score["clips"]}
    old = csv_rows(args.e006)
    old_by_clip = {
        c.clip_id: [r for r in old if r["clip_id"] == c.clip_id] for c in clips
    }
    recovered = csv_rows(args.e008)
    assert (
        len(recovered) == 90
        and len({(r["clip"], r["person_id"], r["frame"]) for r in recovered}) == 90
    )
    args.out.mkdir(exist_ok=False, parents=True)
    checks = FileChecks()
    all_groups, direct_groups, frames, views, scores, recoveries = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    plan = {"media": {}, "cases": []}
    parity = {}
    for i, clip in enumerate(clips):
        short = Path(clip.clip_id).name
        if args.pilot and short != args.pilot:
            continue
        source = open_released_clip(args.benchmark, clip, checks)
        for pin in (
            clip.release["scene"],
            clip.release["tracking"],
            clip.release["exports"]["scene/scene"],
        ):
            hashes[str(args.benchmark / pin["path"])] = pin["sha256"]
        ref = HeadingReference(**reference.arrays(i, checks))
        trace = reference_trace(source)
        keys, values, world, columns, difference, decode_delta = collect_clip(
            source,
            trace,
            baseline.arrays(i, checks),
            ref,
            pins[clip.clip_id],
            args.benchmark,
            checks,
            regressor,
        )
        parity[short] = {**difference, "E012_mesh_heading_decode_max_deg": decode_delta}
        current_scores = compare_scores(short, values, world, reports[clip.clip_id])
        scores.append(current_scores)
        previous = old_by_clip[clip.clip_id]
        assert len(previous) == current_scores["scored"]
        by_player = {int(x): p for p, x in enumerate(keys["raw_player_id"][:, 0])}
        e006_keys = {
            (by_player[int(row["raw_player_id"])], int(row["frame"]))
            for row in previous
        }
        assert e006_keys == set(
            zip(*np.nonzero(values["strong"] & world["available"]), strict=True)
        )
        offsets = []
        for row in previous:
            p, f = by_player[int(row["raw_player_id"])], int(row["frame"])
            offsets.append(
                values["axis_offset_deg"][p, f]
                - float(row["physical_to_reference_aligned_axis_deg"])
            )
            assert all(
                int(row[f"{camera}_source_frame"])
                == source.timeline.source_frames[f, v]
                for v, camera in enumerate(source.timeline.camera_ids)
            )
        current_scores["e006_max_axis_offset_difference_deg"] = float(
            np.abs(offsets).max(initial=0)
        )
        assert current_scores["e006_max_axis_offset_difference_deg"] < 1e-9

        membership = {}

        axis_this_clip = []
        for p, members in interval_groups(
            values["axis_flag"], world["evaluable"], keys["body_segment_id"]
        ):
            case = format_group(
                short, p, members, keys, values, f"R{len(all_groups) + 1:02d}"
            )
            all_groups.append(case)
            axis_this_clip.append(case)
            plan["cases"].append(
                {
                    **case,
                    "kind": "reversal",
                    "samples": plan_frames(case, p, source, trace, values, world),
                }
            )
            add_context(membership, keys.shape[1], p, case)
        for p, members in interval_groups(
            values["direct_flag"], world["available"], keys["body_segment_id"]
        ):
            case = format_group(
                short, p, members, keys, values, f"D{len(direct_groups) + 1:02d}"
            )
            touched = [
                g["id"]
                for g in axis_this_clip
                if g["player"] == case["player"]
                and set(g["members"]).intersection(case["members"])
            ]
            case["axis_intervals"] = " ".join(touched)
            direct_groups.append(case)
            add_context(membership, keys.shape[1], p, case)
            if not values["axis_flag"][p, members].all():
                plan["cases"].append(
                    {
                        **case,
                        "kind": "direct",
                        "samples": plan_frames(case, p, source, trace, values, world),
                    }
                )
        if short in CONTROL_ANCHORS:
            p, members = close_control(values, keys, CONTROL_ANCHORS[short])
            case = format_group(
                short,
                p,
                members,
                keys,
                values,
                f"C{list(CONTROL_ANCHORS).index(short) + 1:02d}",
            )
            plan["cases"].append(
                {
                    **case,
                    "kind": "control",
                    "samples": plan_frames(case, p, source, trace, values, world),
                }
            )
            add_context(membership, keys.shape[1], p, case)
        for person, a, b in H008.get(short, []):
            include(membership, keys.shape[1], by_player[person], a, b, "H008")
        for person, f in E010_ROWS.get(short, []):
            include(
                membership,
                keys.shape[1],
                by_player[person],
                f - 3,
                f + 3,
                "E010_context",
            )
        if any(c["clip"] == short for c in plan["cases"]):
            plan["media"][short] = clip_media(source, args.benchmark, checks, hashes)
        frame, view = export_rows(
            short, keys, values, world, source, trace, columns, membership
        )
        frames.extend(frame)
        views.extend(view)
        recoveries.extend(recovery_rows(recovered, short, keys, values, axis_this_clip))
        print(short, json.dumps(current_scores), flush=True)

    if not args.pilot:
        assert len(scores) == 11 and len(recoveries) == 90
        assert sum(r["severe_baseline"] for r in scores) == 22
        np.testing.assert_allclose(
            np.mean([r["p95_baseline_deg"] for r in scores]),
            e002_score["metrics"]["heading_p95_deg"]["baseline"],
            rtol=0,
            atol=1e-10,
        )
    assert sum(g["frames"] for g in all_groups) == sum(
        s["axis_flagged"] for s in scores
    )
    assert sum(g["frames"] for g in direct_groups) == sum(
        s["direct_flagged"] for s in scores
    )
    assert sum(g["strong_ge135"] for g in all_groups) == sum(
        s["axis_severe_overlap"] for s in scores
    )
    assert sum(g["weak_ge90"] for g in all_groups) == sum(
        s["axis_weak_ge90_overlap"] for s in scores
    )
    assert not any(row["flagged"] for row in recoveries)
    write_csv(args.out / "intervals.csv", all_groups)
    write_csv(args.out / "direct-intervals.csv", direct_groups)
    write_csv(args.out / "frames.csv", frames)
    write_csv(args.out / "views.csv", views)
    write_csv(args.out / "scores.csv", scores)
    write_csv(args.out / "recovered-overlap.csv", recoveries)
    write_json(args.out / "baseline-equivalence.json", parity)
    write_json(args.out / "render-plan.json", plan)
    write_json(args.out / "input-sha256.json", hashes)
    sums = {
        field: sum(row[field] for row in scores)
        for field in scores[0]
        if field not in {"clip", "e006_max_axis_offset_difference_deg"}
        and "p95" not in field
    }
    means = {
        field: float(np.mean([row[field] for row in scores]))
        for field in scores[0]
        if "p95" in field
    }
    write_json(
        args.out / "summary.json",
        {
            "split": "val",
            "clips": len(scores),
            "sums": sums,
            "clip_means": means,
            "axis_intervals": len(all_groups),
            "direct_intervals": len(direct_groups),
            "e006_max_axis_offset_difference_deg": max(
                r["e006_max_axis_offset_difference_deg"] for r in scores
            ),
            "hypothetical_flip_bootstrap": bootstrap_hypothetical(scores),
            "e008_recovered": len(recoveries),
            "e008_flagged": sum(r["flagged"] for r in recoveries),
            "e008_interval_span": sum(bool(r["interval_span"]) for r in recoveries),
            "e008_within_5_same_segment": sum(
                bool(r["within_5_same_segment"]) for r in recoveries
            ),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("benchmark", "manifest", "e002", "e006", "e008", "regressor", "out"):
        parser.add_argument(
            f"--{name}", type=lambda p: Path(p).resolve(), required=True
        )
    parser.add_argument("--pilot", choices=("clip_002",))
    run(parser.parse_args())
