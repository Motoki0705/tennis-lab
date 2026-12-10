"""Compare the inventory, storage contracts and annotations of reconstructed clips."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from itertools import takewhile
from pathlib import Path
from typing import Any, BinaryIO
from zipfile import ZipFile

import numpy as np
import yaml
from numpy.lib import format as array_format
from scipy.optimize import linear_sum_assignment

from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match
from src.tennis_scene.archive import load_scene_result
from src.tennis_scene.ball_events.annotation import read_event_annotation
from src.tennis_scene.ball_positions import load_ball_positions
from src.tennis_scene.match_manifest import MatchInventory, read_match_inventory
from src.tennis_scene.match_pipeline.publication import _publication_files
from src.tennis_scene.pipeline.storage.scene_index import resolve_indexed_scene
from src.tennis_scene.pipeline.video_court.diagnostics import DriftReference, clip_report, load_video_drift
from src.tennis_scene.pipeline.video_court.policy import apply_drift_policy
from src.tennis_scene.pipeline.video_court.store import VideoCourtStore
from src.tennis_scene.player_identity.sidecars import read_match_identity_sidecars

REFERENCE_MANIFEST = "d2814e8bcf0b7918a311b9922df2e884783fad0b1f136127a6615d3ebe948e2d"
DIGEST_IN_PATH = re.compile(r"(?<![a-f0-9])[a-f0-9]{64}(?=\.|/|$)")
CLIP_IN_PATH = re.compile(r"(?:^|/)(clip_[0-9]{3})(?=\.|/|$)")
SCHEMA_FIELDS = {"schema", "schema_version", "version", "output_schema", "output_version"}


def normalized(name: str) -> str:
    return DIGEST_IN_PATH.sub("<sha256>", name)


def scoped_paths(inventory: MatchInventory, clips: set[str]) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = defaultdict(list)
    for name in sorted(set(inventory.checksums) | {"SHA256SUMS"}):
        found = CLIP_IN_PATH.search(name)
        if found is None or found[1] in clips:
            groups[normalized(name)].append(inventory.layout.root / name)
    return dict(groups)


def document_keys(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {"root_type": type(value).__name__}
    return {
        "keys": sorted(value),
        "versions": {key: value[key] for key in sorted(SCHEMA_FIELDS & value.keys())},
    }


def yaml_keys(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {"root_type": type(value).__name__}
    return {
        **document_keys(value),
        "children": {key: yaml_keys(child) for key, child in sorted(value.items()) if isinstance(child, dict)},
    }


def array_header(stream: BinaryIO) -> dict[str, Any]:
    version = array_format.read_magic(stream)
    if version == (1, 0):
        shape, _, dtype = array_format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, _, dtype = array_format.read_array_header_2_0(stream)
    else:
        raise ValueError(f"Unsupported array header version {version}")
    return {"dtype": dtype.str, "shape": list(shape)}


def format_contract(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        value = json.loads(path.read_bytes())
        contract = document_keys(value)
        if isinstance(value, dict):
            children = {
                key: document_keys(value[key])
                for key in ("arrays", "artifacts", "exports", "metadata", "payload", "point_outcome")
                if isinstance(value.get(key), dict)
            }
            if children:
                contract["children"] = children
        return contract
    if suffix in {".yaml", ".yml"}:
        return yaml_keys(yaml.safe_load(path.read_bytes()))
    if suffix == ".npy":
        with path.open("rb") as stream:
            return array_header(stream)
    if suffix == ".npz":
        with ZipFile(path) as archive:
            arrays = {}
            for member in sorted(archive.namelist()):
                if not member.endswith(".npy"):
                    raise ValueError("Scene archive contains a member without an array header")
                with archive.open(member) as stream:
                    arrays[member.removesuffix(".npy")] = array_header(stream)
            return {"arrays": arrays}
    return {"extension": suffix}


def compare_formats(reference: MatchInventory, generated: MatchInventory, clips: set[str]) -> dict[str, Any]:
    expected, actual = scoped_paths(reference, clips), scoped_paths(generated, clips)
    missing, extra, differing = [], [], []
    for name in sorted(expected.keys() | actual.keys()):
        reference_paths, generated_paths = expected.get(name, []), actual.get(name, [])
        if len(reference_paths) > len(generated_paths):
            missing.append({"path_pattern": name, "count": len(reference_paths) - len(generated_paths)})
        if len(generated_paths) > len(reference_paths):
            extra.append({"path_pattern": name, "count": len(generated_paths) - len(reference_paths)})
        if not reference_paths or not generated_paths:
            continue
        reference_contracts = sorted((format_contract(path) for path in reference_paths), key=json.dumps)
        generated_contracts = sorted((format_contract(path) for path in generated_paths), key=json.dumps)
        if reference_contracts != generated_contracts:
            differing.append({"path_pattern": name, "reference": reference_contracts, "generated": generated_contracts})
    expected_dirs = {parent.as_posix() for name in expected for parent in Path(name).parents} - {"."}
    actual_dirs = {parent.as_posix() for name in actual for parent in Path(name).parents} - {"."}
    return {
        "only_reference_directories": sorted(expected_dirs - actual_dirs),
        "only_generated_directories": sorted(actual_dirs - expected_dirs),
        "missing_file_patterns": missing,
        "extra_file_patterns": extra,
        "changed_contracts": differing,
    }


def event_comparison(reference, generated) -> dict[str, Any]:
    gate = round(reference.fps * 0.25)

    def matches_by(field):
        matches = []
        labels = {getattr(event, field) for event in (*reference.events, *generated.events)}
        for label in sorted(labels):
            expected = np.array([event.frame for event in reference.events if getattr(event, field) == label], dtype=int)
            actual = np.array([event.frame for event in generated.events if getattr(event, field) == label], dtype=int)
            difference = actual[None, :] - expected[:, None]
            cost = np.abs(difference)
            cost[cost > gate] = (max(cost.shape) + 1) * (gate + 1)
            rows, columns = linear_sum_assignment(cost)
            matches.extend(
                {
                    field: label, "reference_frame": int(expected[row]),
                    "generated_frame": int(actual[column]), "difference_frames": int(difference[row, column]),
                }
                for row, column in zip(rows, columns, strict=True)
                if abs(difference[row, column]) <= gate
            )
        return matches

    matches = matches_by("subtype")
    kind_matches = matches_by("kind")
    old, new = reference.point_outcome, generated.point_outcome
    old_extra, new_extra = old.model_extra, new.model_extra
    serve_columns = ("serve_number", "replay_index", "result", "fault_cause")
    service = lambda point: [[attempt.get(key) for key in serve_columns] for attempt in point.serve_attempts]
    return {
        "reference_events": len(reference.events), "generated_events": len(generated.events),
        "frame_tolerance": gate, "matched": len(matches), "matches": matches, "kind_matched": len(kind_matches),
        "kind_matches": kind_matches, "reference_outcome": old.terminal_cause, "generated_outcome": new.terminal_cause,
        "outcome_match": old.terminal_cause == new.terminal_cause,
        "reference_cause_detail": old_extra.get("cause_detail"),
        "generated_cause_detail": new_extra.get("cause_detail"),
        "cause_detail_match": old_extra.get("cause_detail") == new_extra.get("cause_detail"),
        "service_match": service(old) == service(new), "reference_serve": service(old), "generated_serve": service(new),
        "reference_winner_side": old_extra["winner_side"], "generated_winner_side": new_extra["winner_side"],
        "winner_side_match": old_extra["winner_side"] == new_extra["winner_side"],
        "winner_consistency": new_extra["winner_consistency"],
    }


def position_comparison(reference, generated) -> dict[str, Any]:
    if (reference.camera_ids, reference.uv_px.shape) != (generated.camera_ids, generated.uv_px.shape):
        raise ValueError("Ball position camera or frame grid changed")
    results = {}
    for i, camera in enumerate(reference.camera_ids):
        valid_ref, valid_new = reference.usable[i], generated.usable[i]
        overlap = valid_ref & valid_new
        distances = np.linalg.norm(generated.uv_px[i, overlap] - reference.uv_px[i, overlap], axis=1)
        results[camera] = {
            "reference_reported": int(reference.position_present[i].sum()),
            "generated_reported": int(generated.position_present[i].sum()),
            "reference_usable": int(valid_ref.sum()),
            "generated_usable": int(valid_new.sum()),
            "joint_usable": int(overlap.sum()),
            "median_difference_px": float(np.median(distances)) if distances.size else None,
            "p95_difference_px": float(np.percentile(distances, 95)) if distances.size else None,
            "distance_over_10px": int((distances > 10).sum()),
            "distance_over_10px_pct": float(100 * (distances > 10).mean()) if distances.size else None,
        }
    return results


def reconstruction_counts(scene) -> dict[str, int]:
    fields = ("ball_3d_valid", "player_observed", "player_valid", "player_smpl_valid", "player_kp_3d_vis")
    return {name: int(np.count_nonzero(getattr(scene, name))) for name in fields}


def court_diagnostics(inventory: MatchInventory, clips: tuple[str, ...]) -> dict[str, Any]:
    layout = inventory.layout
    pointer = inventory.read_json(layout.shared_scene_dir / "court.json")
    common = VideoCourtStore(layout.court_store).load(pointer["court"])
    court = load_video_drift(common, DriftReference(layout.court_drift_store, pointer["drift"]))
    diagnostics = {}
    for clip in clips:
        diagnostics[clip] = {}
        for camera, doc in court.cameras.items():
            report = apply_drift_policy(clip_report(court, camera, clip), "warn", common_status=doc["status"])
            measured = [frame["max_displacement_px"] for frame in report["frames"] if frame["max_displacement_px"] is not None]
            diagnostics[clip][camera] = {
                "status": report["status"],
                "measurement_status": report["measurement_status"],
                "reason": report["reason"],
                "observed_frames": len(measured),
                "max_measured_displacement_px": max(measured, default=None),
                "supported_lines": doc["diagnostics"]["quality"]["supported_lines"],
            }
    return diagnostics


def quality(reference: MatchInventory, generated: MatchInventory, progress: dict[str, Any]) -> dict[str, Any]:
    release = read_annotated_match(generated.layout.root, verify_exports=True)
    sidecars = read_match_identity_sidecars(generated)
    reports = {}
    clip_ids = tuple(generated.clips)
    reference_court = court_diagnostics(reference, clip_ids)
    generated_court = court_diagnostics(generated, clip_ids)
    for row in release.clips:
        clip = row.clip
        clip_id, name = clip.clip_id, clip.clip_name
        ref_clip = reference.clip_manifest(clip_id)
        geometry = lambda item: (item.num_frames, item.fps, item.width, item.height, item.camera_ids)
        if geometry(clip) != geometry(ref_clip):
            raise ValueError(f"Clip frame or camera grid disagrees: {clip_id}")
        ref_root, ref_index = reference.scene_index(clip_id)
        gen_root, gen_index = generated.scene_index(clip_id)
        ref_scene = load_scene_result(resolve_indexed_scene(ref_index, ref_root))
        gen_scene = load_scene_result(resolve_indexed_scene(gen_index, gen_root))
        sidecars.validate_scene(clip_id, gen_scene)
        ref_events = read_event_annotation(reference.layout.ball_events_json(name))
        gen_events = read_event_annotation(generated.layout.ball_events_json(name))
        ref_ball = load_ball_positions(reference.layout.ball_positions_json(name), ref_clip, media_sha256=ref_events.media_sha256)
        gen_ball = load_ball_positions(generated.layout.ball_positions_json(name), clip, media_sha256=gen_events.media_sha256)
        positions = position_comparison(ref_ball.observations, gen_ball.observations)
        for camera, statistics in positions.items():
            for tag, item in (("reference", ref_ball.document), ("generated", gen_ball.document)):
                frames = item.cameras[camera].frames
                statistics[f"{tag}_states"] = dict(Counter(frame.state for frame in frames))
                no_active = lambda frame: frame.state == "no_active_ball"
                statistics[f"{tag}_leading_no_active_ball"] = sum(1 for _ in takewhile(no_active, frames))
                statistics[f"{tag}_trailing_no_active_ball"] = sum(1 for _ in takewhile(no_active, reversed(frames)))
        receipt = progress["stages"][f"ai_annotation/{name}"]
        if receipt["status"] != "complete":
            raise ValueError(f"Missing completed annotation stage for {name}")
        codex = {"seconds": receipt["seconds"], "details": receipt["details"]}
        reports[name] = {
            "events": event_comparison(ref_events, gen_events),
            "ball_positions": positions,
            "reconstruction": {
                "reference": reconstruction_counts(ref_scene),
                "generated": reconstruction_counts(gen_scene),
                "reference_court": reference_court[clip_id],
                "generated_court": generated_court[clip_id],
            },
            "codex": codex,
        }
    return reports


def check_inventory(inventory: MatchInventory) -> dict[str, int]:
    physical = {
        inventory.layout.relative(file)
        for file in inventory.layout.root.rglob("*")
        if file.is_file()
    }
    if physical != set(inventory.checksums) | {"SHA256SUMS"}:
        raise ValueError("The physical file set differs from the match inventory")
    retained = {inventory.layout.relative(path) for path in _publication_files(inventory.layout)}
    locks = sum(Path(path).name.endswith(".lock") for path in physical)
    unreachable = len(physical - retained)
    if locks or unreachable:
        raise ValueError(f"Published match has {locks} locks and {unreachable} unreferenced files")
    return {"physical_files": len(physical), "locks": locks, "unreferenced_files": unreachable}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("generated", type=Path)
    parser.add_argument("--progress", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    reference = read_match_inventory(args.reference.resolve(), manifest_sha256=REFERENCE_MANIFEST)
    generated = read_match_inventory(args.generated.resolve())
    inventory_checks = check_inventory(generated)
    clips = {generated.layout.clip_name(clip_id) for clip_id in generated.clips}
    differences = compare_formats(reference, generated, clips)
    result = {
        "reference_manifest_sha256": reference.manifest_sha256,
        "generated_manifest_sha256": generated.manifest_sha256,
        "format": differences,
        "inventory": inventory_checks,
    }
    args.report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    result["quality"] = quality(reference, generated, json.loads(args.progress.read_bytes()))
    args.report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "compared_clips": sorted(clips),
        "format_difference_counts": {name: len(items) for name, items in differences.items()},
        "inventory": inventory_checks,
        "report": args.report.name,
    }), flush=True)


if __name__ == "__main__":
    main()
