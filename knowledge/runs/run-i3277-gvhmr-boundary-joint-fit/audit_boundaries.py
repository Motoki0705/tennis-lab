"""Compare the E001 validation gaps with the published sampling and support."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.tennis_scene.evaluation.body_placement.__main__ import EVALUATION_MANIFEST
from src.tennis_scene.evaluation.body_placement.v6 import open_released_clip, read_benchmark
from src.tennis_scene.meiji_v6.inputs import FileChecks
from src.tennis_scene.pipeline.components.body.body_view_selection import supported_segments
from src.tennis_scene.pipeline.components.body.reconstruction import placement_weights
from src.tennis_scene.pipeline.frame_sampling import sampled_frame_indices


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("e001", type=Path)
    args = parser.parse_args()
    checks = FileChecks()
    records = []
    cases = []
    for row in read_benchmark(args.benchmark, EVALUATION_MANIFEST, "val"):
        cid = Path(row.clip_id).name
        previous = json.loads((args.e001 / f"{cid}.json").read_bytes())
        missing = [r for r in previous["missing"] if r["cause"] == "04_body_segment"]
        if not missing:
            continue
        released = open_released_clip(args.benchmark, row, checks)
        clip = released.placement
        people, timeline = released.inputs.people, released.timeline
        source = clip.source
        grid = sampled_frame_indices(source.num_frames, source.fps, max_frames=source.num_frames)
        config = clip.resolved_config(clip.config())
        records.append(
            {
                "clip": cid,
                "fps": timeline.fps,
                "last_native": source.num_frames - 1,
                "last_samples": grid[-4:].tolist(),
                "sample_count": len(grid),
                "scene_index_sha256": row.input_sha256["scene_index"],
                "gvhmr_descriptor_sha256": clip.store.references["gvhmr"]["sha256"],
            }
        )
        for person_id in sorted({r["player"] for r in missing}):
            player = int(np.flatnonzero(people.grouped.identities == person_id).item())
            recovered = clip.recovered.bodies[player]
            selection = clip.selection.selections[player]
            view = timeline.camera_ids.index(recovered.camera_id)
            grouped = people.grouped
            tracked_here = grouped.raw_indices[player, view] >= 0
            observed_here = people.raw.observed[view].any(-1)
            predicted = supported_segments(tracked_here[grid], grid, observed_here, source.fps)
            assert len(predicted) == len(selection.requests) == len(recovered.segments)
            for positions, request, segment in zip(predicted, selection.requests, recovered.segments, strict=True):
                np.testing.assert_array_equal(grid[positions], request.source_frames)
                np.testing.assert_array_equal(request.source_frames, segment.source_frames)
                assert len(segment.parameters.body_pose) == len(segment.source_frames)
            weights = placement_weights(people.skeleton, grouped, player, config)
            for gap in missing:
                if gap["player"] != person_id:
                    continue
                frame, edge = gap["frame"], gap["body"]["nearest_saved_segment_edge"]
                left, right = gap["body"]["previous_saved_last"], gap["body"]["next_saved_first"]
                cases.append(
                    {
                        "clip": cid,
                        "person_id": recovered.person_id,
                        "frame": frame,
                        "camera": recovered.camera_id,
                        "is_last_frame": frame == source.num_frames - 1,
                        "on_sample_grid": bool(frame in grid),
                        "nearest_saved_frame": edge,
                        "distance": abs(frame - edge),
                        "previous_saved_frame": left,
                        "next_saved_frame": right,
                        "missing_selection_samples": []
                        if left is None or right is None
                        else [
                            {"frame": int(f), "selected_player": bool(tracked_here[f]), "any_raw_player": bool(observed_here[f])}
                            for f in grid[(left < grid) & (grid < right)]
                        ],
                        "adopted_t2_views": int((grouped.raw_indices[player, :, frame] >= 0).sum()),
                        "measured_joints": int(people.skeleton.valid[player, frame].sum()),
                        "weighted_joints": int((weights[frame] > 0).sum()),
                        "min_joints": config.min_joints,
                    }
                )
    print(json.dumps(
        {"counts_by_location_and_distance": dict(Counter(
            f"{'last' if r['is_last_frame'] else 'seam'}_distance_{r['distance']}" for r in cases
        )), "clips": records, "cases": cases},
        ensure_ascii=False, indent=2,
    ))


if __name__ == "__main__":
    main()
