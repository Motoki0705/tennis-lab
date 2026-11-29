"""Choose the ball window constants on the train/val oracle clips.

The pre-pilot windows missed 3 of the 12 pilot clips, all between flights of
one point. The detector ball of the 69 oracle clips is rebuilt from the stored
node 112 detections (same i935 detector and settings as the pilot), passed
through the standard ``ball_points`` node of the current recipe and the pinned
fixed-camera triangulation, so the clips see the pilot's ball evidence.

Selection, fixed before the grid ran: among the grid settings whose
train+val coverage is at least ``COVERAGE_MIN``, take the one with the smallest
window fraction on the unlabelled pilot track; ties go to the smaller merge gap,
lead and tail. The test clips are only reported. Windows of one clip see only
that clip's ball (no clamp at its edges), so evidence outside the clip, which a
continuous run would add, can only merge windows further.
"""

from __future__ import annotations

import argparse
import itertools
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
from ball_stage import require_reference_detector, runtime_config
from ball_windows import (
    CAMERAS,
    VIDEO,
    Track,
    coverage,
    flight_spans,
    load_cameras,
    load_config,
    triangulate_clip,
    union_seconds,
    windows,
)

from src.tennis_scene.pipeline.components.ball.ball_detection import (
    BallDetectionOutput,
)
from src.tennis_scene.pipeline.orchestration.clip_inputs import prepare_video_inputs
from src.tennis_scene.pipeline.orchestration.orchestrator import TennisSceneOrchestrator
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.recipes.standard import standard_definition
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.utils.checksum import dual_sha256
from src.utils.io import json_value, load_json, write_json_atomic

NODE112_DATASET_SHA256 = (
    "968da7df0a235c4213af549ea661fa1b66c8e8c57c94b2c66d07775b23f50099"
)
COVERAGE_MIN = 0.95
GRID: dict[str, tuple[float, ...]] = {
    "merge_gap_s": (3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0),
    "lead_s": (1.0, 1.5, 2.0, 3.0),
    "tail_s": (1.0, 1.5, 2.0, 3.0),
}


def _load_detection(store: Path, reference: dict[str, Any], source: Any) -> Any:
    """Read one stored artifact without opening (or locking) the foreign store."""
    descriptor = read_component_descriptor(
        store,
        reference,
        node=None,
        source_sha256=document_digest(json_value(source)),
    )
    return ArtifactCodec(BallDetectionOutput).load(
        descriptor["payload"],
        (store / reference["path"]).parent,
        descriptor["arrays"],
    )


def rebuild_tracks(
    dataset: Path, replay: Path, checkpoint_root: Path, cameras: tuple[Any, ...]
) -> tuple[dict[str, Track], list[dict[str, Any]]]:
    if dual_sha256(dataset / "dataset.json") != NODE112_DATASET_SHA256:
        raise ValueError("The dataset differs from the one node 112 replayed")
    attempts = [
        load_json(path)
        for path in sorted((replay / "attempts").glob("*/progress.json"))
    ]
    complete = [p for p in attempts if p["status"] == "complete"]
    if len(complete) != 1:
        raise ValueError(f"Expected one complete node 112 attempt, got {len(complete)}")
    progress = complete[0]["clips"]
    cfg = runtime_config(checkpoint_root, "cpu")
    require_reference_detector(cfg)
    if cfg.ball_points.method != "current":
        raise ValueError("Expected the current ball_points selection")
    orchestrator = TennisSceneOrchestrator(cfg)
    _, prepared = prepare_video_inputs(dataset, VIDEO)
    if sorted(c.inputs.record.clip_id for c in prepared) != sorted(progress):
        raise ValueError("Node 112 clips differ from the dataset clips")
    tracks, rows = {}, []
    for clip in prepared:
        clip_id = clip.inputs.record.clip_id
        source = clip.media.source
        began = time.perf_counter()
        nodes = {
            node.name: node
            for node in standard_definition(
                cfg, source, code_identity=orchestrator.code_identity
            )
        }
        points = {}
        for camera in CAMERAS:
            reference = progress[clip_id][f"ball_detection/{camera}"]["reference"]
            if (reference["schema"], reference["version"]) != ("ball_detections", 2):
                raise ValueError(f"{clip_id}: unexpected detection artifact")
            detections = _load_detection(replay / "store" / clip_id, reference, source)
            node = nodes[f"ball_points/{camera}"]
            if node.bindings != {"detections": f"ball_detection/{camera}"}:
                raise ValueError("Unexpected ball_points bindings")
            points[f"ball_{camera}"] = node.component.process(
                node.assembler.assemble(node.context, {"detections": detections})
            )
        result = triangulate_clip(source, points, cameras)
        start = load_json(clip.inputs.clip_dir / "clip.json")["global_start_sec"]
        tracks[clip_id] = Track(
            start + np.arange(source.num_frames) / source.fps,
            result.trajectory.positions,
            result.trajectory.valid,
            source.fps,
        )
        rows.append(
            {
                "clip_id": clip_id,
                "frames": source.num_frames,
                "valid_3d": int(result.trajectory.valid.sum()),
                "observed_2d": {
                    c: int(points[f"ball_{c}"].observed.sum()) for c in CAMERAS
                },
                "status": result.status,
                "seconds": time.perf_counter() - began,
            }
        )
        print(f"{clip_id} valid {rows[-1]['valid_3d']}/{source.num_frames}", flush=True)
    return tracks, rows


def _score(rows: list[dict[str, Any]], splits: tuple[str, ...]) -> dict[str, Any]:
    kept = [r for r in rows if r["split"] in splits]
    covered = sum(r["covered"] for r in kept)
    return {"covered": covered, "clips": len(kept), "rate": covered / len(kept)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True, help="Node 112 root.")
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--pilot-track", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selected-config", type=Path, required=True)
    args = parser.parse_args()
    base = load_config(args.base_config)
    cameras = load_cameras(args.alignment)
    tracks, clips = rebuild_tracks(
        args.dataset.resolve(), args.replay, args.checkpoint_root, cameras
    )
    reference = {row["clip_id"]: row for row in load_json(args.reference)["clips"]}
    if set(reference) != set(tracks):
        raise ValueError("reference.json and the replay cover different clips")
    flights = {clip_id: flight_spans(track, base) for clip_id, track in tracks.items()}
    pilot = np.load(args.pilot_track)
    pilot_track = Track(
        pilot["times"], pilot["positions"], pilot["valid"], 60000 / 1001
    )
    pilot_range = (
        float(pilot_track.times[0]),
        float(pilot_track.times[-1]) + 1.0 / pilot_track.fps,
    )
    pilot_flights = flight_spans(pilot_track, base)
    pilot_reference = [
        row
        for row in reference.values()
        if pilot_range[0] <= row["global_start_sec"]
        and row["global_end_sec"] <= pilot_range[1]
    ]
    results: list[dict[str, Any]] = []
    for values in itertools.product(*GRID.values()):
        merge_gap_s, lead_s, tail_s = values
        config = replace(base, merge_gap_s=merge_gap_s, lead_s=lead_s, tail_s=tail_s)
        rows = [
            coverage(windows(flights[c], -np.inf, np.inf, config), [reference[c]])[0]
            for c in sorted(tracks)
        ]
        pilot_windows = windows(pilot_flights, *pilot_range, config)
        pilot_rows = coverage(pilot_windows, pilot_reference)
        results.append(
            {
                "config": asdict(config),
                "train_val": _score(rows, ("train", "val")),
                "test": _score(rows, ("test",)),
                "missed": [r["clip_id"] for r in rows if not r["covered"]],
                "pilot": {
                    "window_fraction": union_seconds(pilot_windows)
                    / (pilot_range[1] - pilot_range[0]),
                    "windows": len(pilot_windows),
                    "split_windows": sum(
                        w["split_from_longer_run"] for w in pilot_windows
                    ),
                    **_score(pilot_rows, ("train", "val", "test")),
                    "missed": [r["clip_id"] for r in pilot_rows if not r["covered"]],
                },
            }
        )
    eligible = [r for r in results if r["train_val"]["rate"] >= COVERAGE_MIN]
    selected = min(
        eligible,
        key=lambda r: (
            r["pilot"]["window_fraction"],
            *(r["config"][k] for k in GRID),
        ),
        default=None,
    )
    write_json_atomic(
        args.output,
        {
            "rule": {
                "coverage_min_train_val": COVERAGE_MIN,
                "objective": "smallest pilot window fraction",
                "grid": GRID,
            },
            "base_config": asdict(base),
            "clips": clips,
            "valid_3d_fraction": sum(c["valid_3d"] for c in clips)
            / sum(c["frames"] for c in clips),
            "pilot_valid_3d_fraction": float(pilot_track.valid.mean()),
            "eligible": len(eligible),
            "selected": selected,
            "results": results,
        },
    )
    if selected is None:
        raise SystemExit("No grid setting reaches the train+val coverage minimum")
    write_json_atomic(args.selected_config, selected["config"])
    print(selected)


if __name__ == "__main__":
    main()
