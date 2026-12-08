"""Compare adopted motion features with the frozen Coverage R2 training input."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from src.tasks.ball_refiner_3d.post_training.dataset import MeijiBenchmark, verify_file
from src.tasks.ball_refiner_3d.post_training.motion import BodySkeleton, extract_motion
from src.tennis_scene.archive import load_scene_result
from src.tennis_scene.match_manifest import read_match_inventory
from src.utils.inference_benchmark_inputs import read_pinned_json

PREPARED = "e0c54222f9cfbfde278956e4438d158fe9fa4a17e92ec791b607bac396c24677"
FEATURES = ("ball_m", "ball_valid", "players", "root_valid", "smpl_valid")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", required=True, type=Path)
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--smplx", required=True, type=Path)
    args = parser.parse_args()

    torch.set_num_threads(2)
    inputs = read_pinned_json(args.prepared / "inputs.json", PREPARED)
    inventory = read_match_inventory(args.match)
    benchmark = MeijiBenchmark.load(args.benchmark, inputs["manifest_sha256"], match_directory=args.match)
    verify_file(args.smplx, inputs["smplx_sha256"])
    skeleton = BodySkeleton.load(args.smplx)
    rows = {}
    for name in ("clip_000", "clip_027", "clip_043"):
        clip_id = inventory.layout.clip_id(name)
        pinned = inputs["clips"][f"video_000/{name}"]
        archive = args.prepared / "clips" / pinned["path"]
        verify_file(archive, pinned["sha256"])
        previous = extract_motion(benchmark.scene(clip_id), skeleton)
        current = extract_motion(load_scene_result(inventory.layout.clip_scene_dir(name)), skeleton)
        labels, annotation_hash = benchmark.labels(clip_id)
        with np.load(archive, allow_pickle=False) as stored:
            arrays = {}
            for field in FEATURES:
                old, new = getattr(previous, field), getattr(current, field)
                if (old.dtype, old.shape) != (new.dtype, new.shape):
                    raise ValueError(f"{clip_id}: {field} differs in shape or dtype")
                if old.tobytes() != stored[field].tobytes():
                    raise ValueError(f"{clip_id}: previous {field} does not reproduce the archived input")
                arrays[field] = {
                    "archived_sha256": sha256(old.tobytes()).hexdigest(),
                    "adopted_sha256": sha256(new.tobytes()).hexdigest(),
                    "different_elements": int(np.count_nonzero(old != new)),
                }
            coverage_equal = np.array_equal(labels.coverage, stored["coverage"])
        rows[clip_id] = {
            "frames": len(current.ball_valid),
            "archived_npz_sha256": pinned["sha256"],
            "features": arrays,
            "same_track_ids": current.track_ids == previous.track_ids == tuple(pinned["track_ids"]),
            "max_absolute_player_feature_delta": float(np.max(np.abs(previous.players - current.players))),
            "match_annotation_sha256": annotation_hash,
            "coverage_matches_archived": coverage_equal,
            "events_match_archived": [asdict(event) for event in labels.events] == pinned["events"],
            "match_event_count": len(labels.events),
            "archived_event_count": len(pinned["events"]),
        }
    print(json.dumps({
        "match_manifest_sha256": inventory.manifest_sha256,
        "training_scene_manifest_sha256": inputs["manifest_sha256"],
        "prepared_sha256": PREPARED,
        "smplx_sha256": inputs["smplx_sha256"],
        "splits": {split: len(clips) for split, clips in benchmark.splits.items()},
        "clips": rows,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
