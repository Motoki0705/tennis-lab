"""Hash preparation arrays from the latest published scenes and the saved match preparation."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path
from time import monotonic

from src.tasks.event_vlm.frozen_meiji import frozen_clip_id
from verify_match_consumers import ARRAY_NAMES, LATEST_SCENES_SHA, compare_latest_clip

from src.tasks.ball_refiner_3d.post_training.dataset import PreparedDataset, verify_file
from src.tasks.ball_refiner_3d.post_training.motion import BodySkeleton
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "latest-scenes", "smplx", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    started = monotonic()
    prior_path = Path(__file__).parent / "evidence" / "consumer-migration.json"
    prior = json.loads(prior_path.read_bytes())
    prepared_sha = prior["training_preparation"]["prepared_sha256"]
    prepared = PreparedDataset.load(args.prepared, prepared_sha, prior["match_manifest_sha256"])
    if prepared.inputs["match_checksums_sha256"] != prior["match_checksums_sha256"]:
        raise ValueError("Prepared clips do not match the recorded match checksums")
    smplx_sha = prepared.inputs["smplx_sha256"]
    verify_file(args.smplx, smplx_sha)
    skeleton = BodySkeleton.load(args.smplx)
    release = read_pinned_json(args.latest_scenes / "manifest.json", LATEST_SCENES_SHA)
    exports_by_clip = {row["clip_id"]: row["exports"] for row in release["clips"]}
    clip_ids = sorted(prepared.inputs["clips"])
    if len(clip_ids) != 69 or len(release["clips"]) != 69 or {
        frozen_clip_id(clip_id) for clip_id in clip_ids
    } != exports_by_clip.keys():
        raise ValueError("Prepared and published scenes must cover the same 69 clips")

    counts: Counter[str] = Counter()
    comparisons = {}
    for clip_id in clip_ids:
        result = compare_latest_clip(
            prepared.clip(clip_id),
            args.latest_scenes,
            exports_by_clip[frozen_clip_id(clip_id)],
            skeleton,
        )
        comparisons[clip_id] = result
        for field in ARRAY_NAMES:
            counts[field] += result["latest_arrays"][field]["equal"]
        counts["track_ids"] += result["latest_track_ids_equal"]
        counts["fps"] += result["latest_fps_equal"]
        counts["event_labels"] += result["latest_labels_equal"]
        counts["coverage"] += (
            result["current_labels"]["coverage_sha256"] == result["latest_labels"]["coverage_sha256"]
        )
        print(f"{len(comparisons)}/{len(clip_ids)} {clip_id}", flush=True)

    report = {
        "implementation_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "prepared_implementation_head": prior["implementation_head"],
        "match_manifest_sha256": prior["match_manifest_sha256"],
        "match_checksums_sha256": prior["match_checksums_sha256"],
        "prepared_sha256": prepared_sha,
        "latest_scene_manifest_sha256": LATEST_SCENES_SHA,
        "smplx_sha256": smplx_sha,
        "compared_clips": len(clip_ids),
        "clips_equal": dict(counts),
        "elapsed_seconds": round(monotonic() - started, 3),
        "clips": comparisons,
    }
    write_json_atomic(args.output, report)
    if any(count != len(clip_ids) for count in counts.values()):
        raise SystemExit(f"Published and match preparation differ: {dict(counts)}")
    print(f"All {len(clip_ids)} clips match: {dict(counts)}", flush=True)


if __name__ == "__main__":
    main()
