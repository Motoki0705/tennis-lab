"""Check external reference versions and the frozen detector's training sources."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import yaml
from audit_inputs import LEGACY_MEIJI_SPLIT, pinned_json
from replay_evidence import CHECKPOINT_SHA256

from src.utils.io import write_json_atomic
from src.utils.paths import PROJECT_ROOT

FT_E13_HEAD = "abf3dfd659913a8084b8d4390c21db10fd52b541"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--archived-training-metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs, input_pin = pinned_json(args.input_manifest.resolve(strict=True))
    runs = PROJECT_ROOT / "knowledge/runs"
    archive, archive_pin = pinned_json(runs / "run-i2637-ball-image-difficulty/provenance.json")
    original = {row["file"]: row["sha256"] for row in archive["original"]["members"]}
    rev1 = {row["clip"]: row["revised_sha256"] for row in archive["cli_revision"]["runs"]}
    for clip_id, row in inputs["clips"].items():
        name = clip_id.split("/")[1]
        reference = row["external_2d_reference"]
        expected_original = original[f"{name}_ball_positions.json"]
        if (reference["original_sha256"] != expected_original
                or reference["sha256"] != rev1.get(name, expected_original)):
            raise ValueError(f"Reference differs from the archived original/rev1 evidence: {clip_id}")

    mix = runs / "run-i935-mixed-ft-val-recall-s42-r16-20260929"
    cache_plan, cache_pin = pinned_json(mix / "cache_plan.json")
    training_path = next(path for path in cache_plan["input_sha256"] if path.endswith("/ball-mix-v1/metadata.json"))
    training, training_pin = pinned_json(args.archived_training_metadata.resolve(strict=True),
                                        cache_plan["input_sha256"][training_path])
    selection, selection_pin = pinned_json(mix / "selection.json")
    if selection["checkpoint"]["sha256"] != CHECKPOINT_SHA256 or selection["test_used_for_selection"]:
        raise ValueError("The i935 checkpoint or checkpoint selection lineage differs.")
    mix_run, run_pin = pinned_json(mix / "run.json")
    resources, resources_pin = pinned_json(mix / "resource_usage.json")
    if resources["test_after_fit"]:
        raise ValueError("The recorded i935 run must use validation without automatic test.")
    finished_by = datetime.fromisoformat(mix_run["captured_at"]) + timedelta(seconds=resources["seconds"])
    media = {view["sha256"] for row in inputs["clips"].values() for view in row["media"].values()}
    training_media = {row["media_sha256"] for row in training["clips"]}
    meiji = [row for row in training["clips"] if row["source"] == "meiji"]
    groups = Counter((row["split"], row["group_id"]) for row in meiji)
    expected = {("train", LEGACY_MEIJI_SPLIT["train"]): 72, ("val", LEGACY_MEIJI_SPLIT["val"]): 36,
                ("test", LEGACY_MEIJI_SPLIT["historical_holdout"]): 63}
    has_overlap = media & training_media
    if (groups != expected or has_overlap or any(
            "/processed/meiji_3cam/dataset/" not in row["provenance"]["video_path"] for row in meiji)):
        raise ValueError("Training metadata disagrees with the recorded Meiji-3cam split or shares media with 4cam.")
    recordings = inputs["recording_comparison"]["raw_container_metadata"]
    current_starts = [datetime.fromisoformat(row["creation_time"]) for row in recordings["meiji_4cam/video_000"].values()]
    if min(current_starts) <= finished_by:
        raise ValueError("The 4cam container creation times do not postdate the frozen training run.")

    config = yaml.safe_load(subprocess.check_output([
        "git", "show", f"{FT_E13_HEAD}:src/tasks/ball_detection/configs/data/rgb_sequence.yaml",
    ]))
    ft_splits = {name: subprocess.check_output(
        ["git", "show", f"{FT_E13_HEAD}:{config['split'][f'{name}_file']}"], text=True,
    ).split() for name in ("train", "val", "test")}
    if config["source"] != "tracknet" or ft_splits["val"] != ["game9"]:
        raise ValueError("The ft-e13 training or checkpoint selection source differs.")

    document = {
        "input_manifest": input_pin, "external_archive_provenance": archive_pin,
        "verified_original_jsons": len(original), "verified_rev1_jsons": len(rev1),
        "initial_external_model": archive["original"]["declared_model"],
        "initial_external_execution": archive["original"]["recorded_execution"],
        "mixed_ft": {
            "metadata": training_pin, "input_cache_pin": cache_pin, "selection": selection_pin,
            "run": run_pin, "resource_record": resources_pin, "checkpoint_sha256": CHECKPOINT_SHA256,
            "sources": {name: counts["clips_by_split"] for name, counts in training["counts"]["by_source"].items()},
            "store_camera_clips": len(training["clips"]), "exact_4cam_media_sha256_matches": len(has_overlap),
            "known_meiji_source": "meiji_3cam", "meiji_split": LEGACY_MEIJI_SPLIT,
            "min_days_from_run_end_to_4cam_container_creation": (min(current_starts) - finished_by).total_seconds() / 86400,
        },
        "ft_e13": {"source_commit": FT_E13_HEAD, "source": config["source"], "splits": ft_splits},
    }
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json_atomic(args.output, document)
    print(json.dumps({"external_original": len(original), "external_rev1": len(rev1), "mixed_ft_media_overlaps": len(has_overlap),
                      "min_days_after_mixed_ft": document["mixed_ft"]["min_days_from_run_end_to_4cam_container_creation"],
                      "ft_e13_source": config["source"]}))


if __name__ == "__main__":
    main()
