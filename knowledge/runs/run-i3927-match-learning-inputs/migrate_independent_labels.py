"""Re-key six pinned scoring labels and verify the resulting match inventory."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.ball_refiner_3d.post_training.labels import Annotations
from src.tennis_scene.evaluation.match import read_match_splits
from src.tennis_scene.match_layout import match_lock
from src.tennis_scene.match_manifest import MatchInventory, read_match_inventory
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import sync_directory

PINS_SHA256 = "1ca990884968ae0a6221fee3a6e14cb63116d07938f8dcd79618e84557c73eea"
DESTINATION = "independent_ball_events"
LEGACY_DETAILS = re.compile(r"video_\d{3,}|multiview-v\d+|meiji|明治|(?:^|[\s\"])/(?!/)|[a-z]:\\", re.I)


def _label_files(
    inventory: MatchInventory, benchmark: Path, references: Path, pins_path: Path,
) -> tuple[dict[str, bytes], dict[str, Any]]:
    pins = read_pinned_json(pins_path, PINS_SHA256)
    source = read_pinned_json(benchmark / "manifest.json", pins["manifest_sha256"])
    rows = {row["clip_id"]: row for row in source["clips"]}
    layout = inventory.layout
    splits, split_sha = read_match_splits(layout)
    if split_sha != inventory.reference(layout.evaluation_splits_json)["sha256"]:
        raise ValueError("Evaluation splits do not match the inventory")
    recorded_labels = Path(__file__).parent / "evidence" / "scoring-labels.json"
    scoring_ids = set(json.loads(recorded_labels.read_bytes())["labels"])
    if len(scoring_ids) != 6 or not scoring_ids.issubset(layout.clip_id(name) for name in splits.test):
        raise ValueError("All six independent labels must belong to the pinned test split")

    files = {}
    evidence = {}
    for clip_id in sorted(scoring_ids):
        name = layout.clip_name(clip_id)
        original_id = f"video_000/{name}"
        original_hash = pins["label_sha256"][original_id]
        original = read_pinned_json(references / original_id / "labels.json", original_hash)
        clip = inventory.clip_manifest(clip_id)
        media = {
            camera: inventory.reference(clip.media_path(camera))["sha256"]
            for camera in clip.camera_ids
        }
        row = rows[original_id]
        if (
            (row["frames"], row["fps"]) != (clip.num_frames, clip.fps)
            or {camera["camera_id"]: camera["sha256"] for camera in row["cameras"]} != media
            or (original["clip_id"], original["frames"], original["fps"])
            != (original_id, clip.num_frames, clip.fps)
            or (original["role"], original["labeler"], original["used_ball_annotation_as_locator"])
            != ("scoring", "gpt-6.2-sol", False)
        ):
            raise ValueError(f"Scoring label provenance or frame grid differs for {clip_id}")
        converted = {key: value for key, value in original.items() if key != "benchmark"}
        converted.update(
            clip_id=clip_id, schema="tennis_scene.independent_ball_event_labels.v1",
            source="ai", media_sha256=media,
        )
        old_labels = Annotations.from_document(original)
        new_labels = Annotations.from_document(converted)
        if (
            old_labels.events != new_labels.events
            or old_labels.unknown_frames != new_labels.unknown_frames
            or not np.array_equal(old_labels.coverage, new_labels.coverage)
        ):
            raise ValueError(f"Scoring labels differ for {clip_id}")
        body = json.dumps(converted, ensure_ascii=False, sort_keys=True, allow_nan=False)
        if LEGACY_DETAILS.search(body):
            raise ValueError(f"Old identifiers or environment details in the scoring label for {clip_id}")
        files[f"{name}.json"] = body.encode()
        evidence[clip_id] = {
            "source_label_sha256": original_hash,
            "match_label_sha256": sha256(body.encode()).hexdigest(),
            "events": len(new_labels.events),
            "scored_frames": int(new_labels.coverage.sum()),
        }
    return files, evidence


def _protected_hashes(inventory: MatchInventory) -> dict[str, str]:
    return {
        relative: inventory.verify_file(inventory.layout.root / relative)
        for relative in inventory.checksums
        if relative.startswith(("evaluation/", "ai_annotation/", "human_annotation/"))
        and not relative.startswith(f"evaluation/{DESTINATION}/")
    }


def _manifest_command(action: str, match: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [sys.executable, "-m", "src.tennis_scene.match_manifest", action, str(match)],
        check=True, text=True, stdout=subprocess.PIPE,
    )
    result: dict[str, Any] = json.loads(completed.stdout)
    print(json.dumps({action: result}), flush=True)
    return result


def _publish(inventory: MatchInventory, files: dict[str, bytes]) -> dict[str, Any]:
    layout = inventory.layout
    destination = layout.evaluation_dir / DESTINATION
    layout.relative(destination)
    protected_before = _protected_hashes(inventory)
    with match_lock(layout):
        if (
            sha256_file(layout.manifest_json) != inventory.manifest_sha256
            or sha256_file(layout.checksums) != inventory.checksums_sha256
        ):
            raise ValueError("The match inventory changed during the label conversion")
        if destination.exists():
            entries = tuple(destination.iterdir())
            if any(path.is_symlink() or not path.is_file() for path in entries) or {
                path.name: path.read_bytes() for path in entries
            } != files:
                raise FileExistsError("The existing scoring label directory differs from the conversion")
        else:
            with TemporaryDirectory(dir=layout.evaluation_dir) as temporary:
                staged = Path(temporary) / DESTINATION
                staged.mkdir(mode=0o700)
                for filename, data in files.items():
                    (staged / filename).write_bytes(data)
                staged.rename(destination)
                sync_directory(layout.evaluation_dir)
    print("Scoring labels ready; running match_manifest generate and verify", flush=True)
    if _manifest_command("generate", layout.root) != _manifest_command("verify", layout.root):
        raise ValueError("Generated and verified match inventories disagree")
    current = read_match_inventory(layout.root, manifest_sha256=inventory.manifest_sha256)
    new_records = {
        layout.relative(destination / name): sha256(data).hexdigest()
        for name, data in files.items()
    }
    if (
        current.checksums != dict(inventory.checksums) | new_records
        or protected_before != _protected_hashes(current)
    ):
        raise ValueError("An existing match file changed or a scoring label differs")
    return {
        "file_count": len(current.checksums),
        "match_manifest_sha256": current.manifest_sha256,
        "previous_checksums_sha256": inventory.checksums_sha256,
        "checksums_sha256": current.checksums_sha256,
        "existing_evaluation_sha256": {
            path: digest for path, digest in protected_before.items()
            if path.startswith("evaluation/")
        },
        "preserved_annotation_files": sum("_annotation/" in path for path in protected_before),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", required=True, type=Path)
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--references", required=True, type=Path)
    parser.add_argument("--pins", required=True, type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    inventory = read_match_inventory(args.match)
    files, evidence = _label_files(inventory, args.benchmark, args.references, args.pins)
    result: dict[str, Any] = {"labels": evidence, "label_bytes": sum(map(len, files.values()))}
    if args.apply:
        result["match_inventory"] = _publish(inventory, files)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
