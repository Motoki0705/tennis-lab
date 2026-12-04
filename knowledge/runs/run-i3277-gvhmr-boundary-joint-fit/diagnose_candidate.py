"""Read the frozen validation bundles and reproduce gate diagnostics for held rows."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.tennis_scene.evaluation.body_placement.__main__ import Bundle, _scope
from src.tennis_scene.evaluation.body_placement.heading import heading_difference_rad, physical_heading_rad
from src.tennis_scene.evaluation.body_placement.replay import cpu_geometry, geometry_asset_paths, replay_placement
from src.tennis_scene.evaluation.body_placement.v6 import open_released_clip, read_benchmark
from src.tennis_scene.meiji_v6.inputs import FileChecks
from src.tennis_scene.pipeline.components.body.reconstruction import placement_weights
from src.tennis_scene.evaluation.body_placement.stages import renderer_rotation
from src.utils.io import write_json_atomic


def eligible_sources(clip, config, keys):
    """Identify legal candidates from the saved axes, independently of placement."""
    grouped = clip.people.grouped
    eligible = {}
    for player, body in enumerate(clip.recovered.bodies):
        edges = [
            (segment_id, int(frame))
            for segment_id, segment in enumerate(body.segments)
            for frame in segment.source_frames[[0, -1]]
        ]
        target = (grouped.raw_indices[player] >= 0).any(axis=0)
        target &= (placement_weights(clip.people.skeleton, grouped, player, config) > 0).sum(-1) >= config.min_joints
        target &= keys["body_segment_id"][player] < 0
        for frame in np.flatnonzero(target):
            candidates = [(number, source) for number, source in edges if abs(frame - source) == 1]
            if len(candidates) == 1:
                eligible[int(body.person_id), int(frame)] = candidates[0]
    return eligible


def gate_diagnostics(clip, assets, config, eligible, candidate):
    if not eligible:
        return {}
    with cpu_geometry(clip, assets) as geometry:
        placed = replay_placement(clip, geometry, config=config)
    for field, official in (
        (placed.root_valid, "root_valid"),
        (placed.heading_valid, "heading_valid"),
        (placed.smpl_valid, "mesh_valid"),
        (placed.root_reasons, "root_reason"),
        (placed.position, "root_position_m"),
        (placed.yaw, "yaw_rad"),
        (physical_heading_rad(
            renderer_rotation(placed.yaw, placed.global_orient, placed.smpl_valid),
            placed.smpl_valid,
        ), "heading_rad"),
    ):
        np.testing.assert_array_equal(field, candidate[official], err_msg=official)
    held = {
        (int(person_id), row["frame"]): row
        for person_id, record in placed.diagnostics["players"].items()
        for row in record.get("gvhmr_boundary_holds", [])
    }
    assert {key: (v["segment_id"], v["source_frame"]) for key, v in held.items()} == eligible
    for (person_id, frame), record in held.items():
        # Explicit player IDs are required because validation IDs need not be dense.
        player = np.flatnonzero(clip.people.grouped.identities == person_id).item()
        body = clip.recovered.bodies[player]
        segment = body.segments[record["segment_id"]]
        source_row = np.flatnonzero(segment.source_frames == record["source_frame"]).item()
        np.testing.assert_array_equal(record["source_betas"], segment.parameters.betas[source_row])
        assert record["mesh_valid"] == bool(candidate["mesh_valid"][player, frame])
        if record["mesh_valid"]:
            np.testing.assert_array_equal(
                placed.body_pose[player, frame], segment.parameters.body_pose[source_row]
            )
    return held


def root_jump(candidate, player, frame, neighbor, fps):
    valid = candidate["root_valid"]
    if not (0 <= neighbor < valid.shape[1] and valid[player, [frame, neighbor]].all()):
        return None
    roots = candidate["root_position_m"][player, [frame, neighbor]].astype(np.float64)
    distance = float(np.linalg.norm(roots[0] - roots[1]))
    return {"frame": neighbor, "m": distance, "m_s": distance * fps}


def frame_details(clip, player, frame, candidate, reference):
    angle = candidate["heading_rad"][player, frame]
    truth = reference["reference_heading_rad"][player, frame]
    error = float(np.rad2deg(abs(heading_difference_rad(np.asarray(angle), np.asarray(truth))))) if np.isfinite([angle, truth]).all() else None
    torso = candidate["fixed_residual_px"][player, frame][:, [5, 6, 11, 12]]
    return {
        "physical_heading_deg": float(np.rad2deg(angle)) if np.isfinite(angle) else None,
        "reference_heading_deg": float(np.rad2deg(truth)) if np.isfinite(truth) else None,
        "heading_score_mask": bool(reference["heading_score_mask"][player, frame]),
        "absolute_heading_error_deg": error,
        "assembled_torso_reprojection_px": {
            camera: float(np.nanmax(torso[k])) if np.isfinite(torso[k]).any() else None
            for k, camera in enumerate(clip.source.camera_ids)
        },
        "previous_root_jump": root_jump(candidate, player, frame, frame - 1, clip.source.fps),
        "next_root_jump": root_jump(candidate, player, frame, frame + 1, clip.source.fps),
    }


def run(args):
    started = perf_counter()
    torch.set_num_threads(2)
    assets = geometry_asset_paths(args.body_models)
    checks = FileChecks()
    rows = read_benchmark(args.benchmark, args.evaluation_manifest, "val")
    scope = _scope("val", None)
    bundles = {
        name: Bundle.read(args.output_dir / name, kind, scope)
        for name, kind in (
            ("reference", "reference"), ("baseline", "replay"),
            ("candidate", "replay"), ("disabled", "replay"),
        )
    }
    for bundle in bundles.values():
        bundle.verify_clips(rows)
        assert bundle.receipt["source_dirty"] is False
    config = bundles["candidate"].receipt["placement_overrides"]
    assert config == {"gvhmr_boundary_hold": True}
    recovered = []
    lost = []
    attempted = []
    clip_details = []
    for i, row in enumerate(rows):
        print(f"diagnostics {row.clip_id}", flush=True)
        cid = Path(row.clip_id).name
        left = bundles["baseline"].arrays(i, checks)
        right = bundles["candidate"].arrays(i, checks)
        disabled = bundles["disabled"].arrays(i, checks)
        reference = bundles["reference"].arrays(i, checks)
        assert left.keys() == disabled.keys()
        for field in left:
            np.testing.assert_array_equal(left[field], disabled[field], err_msg=f"{row.clip_id}.{field}")
        np.testing.assert_array_equal(left["keys"], right["keys"])
        np.testing.assert_array_equal(reference["keys"], right["keys"])
        released = open_released_clip(args.benchmark, row, checks)
        clip = released.placement
        placement_config = clip.config(config)
        eligible = eligible_sources(clip, clip.resolved_config(placement_config), left["keys"])
        held = gate_diagnostics(clip, assets, placement_config, eligible, right)
        saved_diagnosis = json.loads((args.e001 / f"{cid}.json").read_bytes())
        old_causes = {(item["player"], item["frame"]): item["cause"] for item in saved_diagnosis["missing"]}
        gained = right["mesh_valid"] & ~left["mesh_valid"]
        dropped = left["mesh_valid"] & ~right["mesh_valid"]
        for player, frame in zip(*np.nonzero(gained), strict=True):
            person_id = int(left["keys"]["raw_player_id"][player, frame])
            key = (person_id, int(frame))
            recovered.append({
                "clip": cid, "person_id": person_id, "frame": int(frame),
                "baseline_cause": old_causes[key],
                "held": held.get(key),
                "is_clip_edge": int(frame) in (0, clip.source.num_frames - 1),
                **frame_details(clip, player, int(frame), right, reference),
            })
        for player, frame in zip(*np.nonzero(dropped), strict=True):
            lost.append({
                "clip": cid, "person_id": int(left["keys"]["raw_player_id"][player, frame]),
                "frame": int(frame), "candidate_root_reason": int(right["root_reason"][player, frame]),
                "candidate_heading_valid": bool(right["heading_valid"][player, frame]),
            })
        for (person_id, frame), record in held.items():
            attempted.append({
                "clip": cid, "person_id": person_id, **record,
                "baseline_cause": old_causes[person_id, frame],
                "is_clip_edge": frame in (0, clip.source.num_frames - 1),
            })
        shared_roots = left["root_valid"] & right["root_valid"]
        shared_headings = np.isfinite(left["heading_rad"]) & np.isfinite(right["heading_rad"])
        root_shift = np.linalg.norm(right["root_position_m"][shared_roots] - left["root_position_m"][shared_roots], axis=-1)
        heading_shift = np.abs(np.rad2deg(heading_difference_rad(right["heading_rad"][shared_headings], left["heading_rad"][shared_headings])))
        clip_details.append({
            "clip": cid, "fps": clip.source.fps, "mesh_gate_px": clip.mesh_gate_px,
            "attempted": len(eligible), "gained": int(gained.sum()), "lost": int(dropped.sum()),
            "max_common_root_change_m": float(root_shift.max(initial=0)),
            "max_common_physical_heading_change_deg": float(heading_shift.max(initial=0)),
            "input_sha256": row.input_sha256,
            "gvhmr_descriptor_sha256": clip.store.references["gvhmr"]["sha256"],
        })
    write_json_atomic(args.output_dir / "frame-quality.json", {
        "split": "val", "overrides": config, "clips": clip_details,
        "disabled_arrays_equal": True, "attempted": attempted, "recovered": recovered, "lost": lost,
        "recovered_by_e001_cause": dict(Counter(row["baseline_cause"] for row in recovered)),
        "seconds": perf_counter() - started,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--evaluation-manifest", type=Path, required=True)
    parser.add_argument("--body-models", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--e001", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
