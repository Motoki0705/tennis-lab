"""Reproduce the match-only preparation and compare its fixed input contracts."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from src.tasks.event_vlm.frozen_meiji import frozen_clip_id

from src.tasks.ball_refiner_3d.post_training.dataset import (
    Clip,
    PreparedDataset,
    sha256_file,
    verify_file,
)
from src.tasks.ball_refiner_3d.post_training.labels import Annotations
from src.tasks.ball_refiner_3d.post_training.motion import BodySkeleton, extract_motion
from src.tasks.ball_refiner_3d.scripts.post_train import main as post_train
from src.tasks.event_vlm.__main__ import main as event_vlm
from src.tasks.event_vlm.sft.release import read_meiji_recording_hashes
from src.tasks.event_vlm.upstream import PREPARED_SHA256, TRAINING_SOURCE_SHA256
from src.tennis_scene.archive import load_scene_result
from src.tennis_scene.match_manifest import read_match_inventory
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import read_jsonl, write_json_atomic

LATEST_SCENES_SHA = "24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955"
RELEASE_SHA = "6676ad3a2b895449a1b8f2e04b1531caec91eafe3d0b101063b5c0c13629c285"
WINDOWS_SHA = "f9c21df846b75b19de68eae8af2684dddd37dfc100e19889618f87ecdd133bea"
PREDICTION_SHA = "2ff8014a52db5b40cb1b0b161326dcbe9a017138b72b8bb5e31dc914f4bef083"
MOTION_SAMPLES = ("match_001/clip_000", "match_001/clip_027", "match_001/clip_043")
VLM_SAMPLES = MOTION_SAMPLES[:2]
ARRAY_NAMES = ("ball_m", "ball_valid", "players", "root_valid", "smpl_valid")


def _equal_array(left: np.ndarray, right: np.ndarray) -> bool:
    return left.dtype == right.dtype and left.shape == right.shape and left.tobytes() == right.tobytes()


def _annotations(labels: Annotations) -> dict[str, Any]:
    events = json.dumps(
        {"events": [asdict(event) for event in labels.events], "unknown_frames": labels.unknown_frames},
        sort_keys=True,
    ).encode()
    return {
        "events_and_unknown_sha256": sha256(events).hexdigest(),
        "coverage_sha256": sha256(labels.coverage.tobytes()).hexdigest(),
        "events": len(labels.events),
    }


def compare_latest_clip(
    selected: Clip, latest: Path, exports: dict[str, Any], skeleton: BodySkeleton
) -> dict[str, Any]:
    archive, sidecar = (exports[f"scene/{role}"] for role in ("scene", "metadata"))
    verify_file(latest / archive["path"], archive["sha256"])
    verify_file(latest / sidecar["path"], sidecar["sha256"])
    scene = load_scene_result(latest / archive["path"])
    latest_motion = extract_motion(scene, skeleton)
    arrays = {}
    for key in ARRAY_NAMES:
        current, original = getattr(selected.motion, key), getattr(latest_motion, key)
        current_sha = sha256(current.tobytes()).hexdigest()
        latest_sha = sha256(original.tobytes()).hexdigest()
        arrays[key] = {
            "equal": (current.dtype, current.shape, current_sha)
            == (original.dtype, original.shape, latest_sha),
            "current_sha256": current_sha,
            "latest_sha256": latest_sha,
        }
    current_labels = _annotations(selected.labels)
    latest_labels = _annotations(Annotations.from_scene(scene))
    return {
        "latest_arrays": arrays,
        "latest_fps_equal": selected.fps == scene.fps,
        "latest_track_ids_equal": selected.motion.track_ids == latest_motion.track_ids,
        "latest_labels_equal": current_labels == latest_labels,
        "current_labels": current_labels,
        "latest_labels": latest_labels,
    }


def _compare_prepared(
    current: PreparedDataset, frozen: PreparedDataset, latest: Path, smplx: Path, weights: Path
) -> dict[str, Any]:
    release = read_pinned_json(latest / "manifest.json", LATEST_SCENES_SHA)
    latest_clips = {row["clip_id"]: row for row in release["clips"]}
    old_tree = latest.resolve().parent.parent
    frozen_files = [frozen.root / "inputs.json"] + [
        frozen.root / "clips" / row["path"] for row in frozen.inputs["clips"].values()
    ]
    checkpoints = sorted(weights.glob("*/best.pt"))
    if not checkpoints:
        raise ValueError("The fixed training runs contain no saved checkpoints")
    outside = all(not path.resolve(strict=True).is_relative_to(old_tree) for path in [*frozen_files, *checkpoints])

    splits = current.inputs["splits"]
    split_equal = {
        role: [frozen_clip_id(clip_id) for clip_id in ids] == frozen.inputs["splits"][role]
        for role, ids in splits.items()
    }
    skeleton = BodySkeleton.load(smplx)
    counts: Counter[str] = Counter()
    per_clip = {}
    references = {}
    sample = {}
    for clip_id in current.inputs["clips"]:
        old_id = frozen_clip_id(clip_id)
        selected, original = current.clip(clip_id), frozen.clip(old_id)
        for key in ARRAY_NAMES:
            counts[key] += _equal_array(getattr(selected.motion, key), getattr(original.motion, key))
        counts["track_ids"] += selected.motion.track_ids == original.motion.track_ids
        counts["fps"] += selected.fps == original.fps
        old_labels, new_labels = _annotations(original.labels), _annotations(selected.labels)
        counts["coverage"] += old_labels["coverage_sha256"] == new_labels["coverage_sha256"]
        counts["events"] += old_labels["events_and_unknown_sha256"] == new_labels["events_and_unknown_sha256"]
        per_clip[clip_id] = {"current": new_labels, "archived": old_labels}
        if selected.reference is not None or original.reference is not None:
            selected_ref = None if selected.reference is None else _annotations(selected.reference)
            original_ref = None if original.reference is None else _annotations(original.reference)
            references[clip_id] = {"current": selected_ref, "archived": original_ref, "equal": selected_ref == original_ref}
        if clip_id in MOTION_SAMPLES:
            exports = latest_clips[old_id]["exports"]
            sample[clip_id] = {
                **compare_latest_clip(selected, latest, exports, skeleton),
                "archived_player_different_elements": int(np.count_nonzero(selected.motion.players != original.motion.players)),
            }
    return {
        "prepared_sha256": current.sha256,
        "training_prepared_sha256": frozen.sha256,
        "latest_scene_manifest_sha256": LATEST_SCENES_SHA,
        "split_counts": {role: len(ids) for role, ids in splits.items()},
        "split_membership_equal_to_training": split_equal,
        "clips_equal_to_training": {key: counts[key] for key in (*ARRAY_NAMES, "track_ids", "fps", "coverage", "events")},
        "frozen_files_outside_old_scene_tree": outside,
        "frozen_prepared_file_count": len(frozen_files),
        "frozen_checkpoint_sha256": {path.parent.name: sha256_file(path) for path in checkpoints},
        "reference_labels": references,
        "training_labels": per_clip,
        "motion_samples": sample,
    }


def _clip_rows(rows: list[dict[str, Any]], clip_id: str) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        if row["clip_id"] != clip_id:
            continue
        fields = {key: value for key, value in row.items() if key not in {"clip_id", "camera_views"}}
        if "candidate_id" in fields:
            fields["candidate_id"] = fields["candidate_id"].removeprefix(f"{clip_id}/")
        result.append(fields)
    return result


def _compare_vlm(windows: Path, pilot: Path) -> dict[str, Any]:
    frozen = read_pinned_json(windows / "manifest.json", WINDOWS_SHA)
    new = json.loads((pilot / "manifest.json").read_bytes())
    old_candidates, new_candidates = (read_jsonl(root / "candidates.jsonl") for root in (windows, pilot))
    old_matches, new_matches = (json.loads((root / "matches.json").read_bytes()) for root in (windows, pilot))
    rows = {}
    for clip_id in VLM_SAMPLES:
        old_id = frozen_clip_id(clip_id)
        before = _clip_rows(old_candidates, old_id)
        after = _clip_rows(new_candidates, clip_id)
        before_prediction = frozen["clips"][old_id]["predictions"]["sha256"]
        after_prediction = new["clips"][clip_id]["predictions"]["sha256"]
        rows[clip_id] = {
            "candidate_counts": [len(before), len(after)],
            "candidate_rows_equal": before == after,
            "prediction_sha256": [before_prediction, after_prediction],
            "matching_results_equal": {
                key: _clip_rows(old_matches[key], old_id) == _clip_rows(new_matches[key], clip_id)
                for key in ("predictions", "false_negatives")
            },
        }
    return {
        "fixed_windows_sha256": WINDOWS_SHA,
        "fixed_replay_sha256": PREDICTION_SHA,
        "generated_manifest_sha256": sha256_file(pilot / "manifest.json"),
        "clips": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("match", "smplx", "frozen-prepared", "weights", "latest-scenes", "fixed-windows", "fixed-sft", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=False)
    inventory = read_match_inventory(args.match)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    new_prepared = output / "prepared"
    old_prepared = PreparedDataset.load(args.frozen_prepared, PREPARED_SHA256, TRAINING_SOURCE_SHA256)
    verify_file(args.smplx, old_prepared.inputs["smplx_sha256"])
    post_train([
        "prepare", "--match-directory", str(inventory.layout.root),
        "--manifest-sha256", inventory.manifest_sha256,
        "--checksums-sha256", inventory.checksums_sha256,
        "--smplx", str(args.smplx.absolute()), "--output", str(new_prepared),
    ])
    current = PreparedDataset.load(
        new_prepared, sha256_file(new_prepared / "inputs.json"), inventory.manifest_sha256,
    )
    report = {
        "implementation_head": commit,
        "match_manifest_sha256": inventory.manifest_sha256,
        "match_checksums_sha256": inventory.checksums_sha256,
        "training_preparation": _compare_prepared(current, old_prepared, args.latest_scenes, args.smplx, args.weights),
    }
    write_json_atomic(output / "evidence.json", report)

    pilot = output / "event-pilot"
    generate_args = [
        "generate", "--match", str(inventory.layout.root), "--prediction-manifest",
        str(args.fixed_windows.absolute() / "upstream/manifest.json"),
        "--prediction-sha256", PREDICTION_SHA, "--output", str(pilot),
    ]
    for clip_id in VLM_SAMPLES:
        generate_args.extend(("--clip-id", clip_id))
    event_vlm(generate_args)
    report["event_pilot"] = _compare_vlm(args.fixed_windows, pilot)
    write_json_atomic(output / "evidence.json", report)

    sft_manifest = args.fixed_sft / "manifest.json"
    published = read_pinned_json(sft_manifest, RELEASE_SHA)
    recordings = read_meiji_recording_hashes(inventory.layout.root, published["meiji_recordings"])
    rebuilt = output / "sft-manifest.json"
    write_json_atomic(rebuilt, {**published, "meiji_recordings": recordings})
    report["sft_raw_input"] = {
        "recordings": len(recordings),
        "all_recording_hashes_equal": recordings == published["meiji_recordings"],
        "published_manifest_sha256": RELEASE_SHA,
        "manifest_with_match_raw_sha256": sha256_file(rebuilt),
        "manifest_bytes_equal": rebuilt.read_bytes() == sft_manifest.read_bytes(),
    }
    report["written_bytes"] = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    write_json_atomic(output / "evidence.json", report)
    print("Match preparation, candidate pilot and fixed SFT hashes recorded", flush=True)


if __name__ == "__main__":
    main()
