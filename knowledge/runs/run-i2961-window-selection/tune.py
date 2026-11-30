"""Select a detector-only window recipe on train/validation and score the fixed choice."""

from __future__ import annotations

import argparse
import itertools
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from src.tennis_scene.pipeline.components.ball.ball_detection import BallDetectionOutput
from src.tennis_scene.pipeline.orchestration.clip_inputs import prepare_video_inputs
from src.tennis_scene.pipeline.orchestration.orchestrator import TennisSceneOrchestrator
from src.tennis_scene.pipeline.recipes.standard import standard_definition
from src.tennis_scene.unsegmented.ball import (
    load_alignment,
    load_component,
    triangulate_clip,
)
from src.tennis_scene.unsegmented.components import runtime_config
from src.tennis_scene.unsegmented.windows import (
    BallTrack,
    WindowConfig,
    cut_windows,
    flight_spans,
)
from src.utils.checksum import dual_sha256
from src.utils.io import json_value, load_json, write_json_atomic

VIDEO_ID = "video_000"
FPS = 60000 / 1001
ANCHORS = (0, 8, 12, 16)
GRID = tuple(
    itertools.product((3, 4, 5, 6, 7, 8, 10, 12), (1, 1.5, 2, 3), (1, 1.5, 2, 3))
)
ALIGNMENT_PIN = "3b10d430436f7730dcac678a4741a5d1b9905ad6f9f56052f60bb16427b547c2"
DETECTOR_PIN = "37f4c59aead00062829280ad591b3874886978891104a290f704a2c33c3c1b36"
DEV_DATASET_PIN = "968da7df0a235c4213af549ea661fa1b66c8e8c57c94b2c66d07775b23f50099"


def load_progress(root, dataset, *, dev):
    documents = [
        load_json(p) for p in sorted((root / "attempts").glob("*/progress.json"))
    ]
    (complete,) = [p for p in documents if p["status"] == "complete"]
    expected = dual_sha256(dataset / "dataset.json")
    inputs = load_json(root / "replay-inputs.json") if dev else complete
    if inputs["dataset_sha256"] != expected or dev and expected != DEV_DATASET_PIN:
        raise ValueError("Unexpected dataset revision")
    pins = inputs["config"] if dev else inputs["settings"]
    checkpoint = pins["checkpoint"] if dev else complete["checkpoint"]
    if checkpoint["sha256"] != DETECTOR_PIN:
        raise ValueError("Unexpected ball checkpoint")
    return complete, pins


def reconstruct(dataset, evidence, reference, cfgs, cameras, *, dev):
    progress, stage = load_progress(evidence, dataset, dev=dev)
    settings = json_value(cfgs["current"][0].processing_settings)
    if any(settings[key] != stage[key] for key in ("ball_detection", "ball_smoothing")):
        raise ValueError("Unexpected detection or smoothing settings")
    _, prepared = prepare_video_inputs(
        dataset, VIDEO_ID, list(reference) if dev else None
    )
    pcs = {name: [] for name in cfgs}
    frame = 0
    for clip in prepared:
        source = clip.media.source
        left = load_json(clip.inputs.clip_dir / "clip.json")["global_start_sec"]
        refs = progress["clips"][source.clip_id]
        detections = {
            cam: load_component(
                evidence / "store" / source.clip_id,
                f"ball_detection/{cam}",
                source,
                refs[f"ball_detection/{cam}"]["reference"],
                BallDetectionOutput,
                "ball_detections",
                2,
            )
            for cam in source.camera_ids
        }
        for method, (cfg, identity) in cfgs.items():
            nodes = {
                n.name: n
                for n in standard_definition(
                    cfg, source, code_identity=identity, ball_prefix_only=True
                )
            }
            points = {}
            for cam in source.camera_ids:
                node = nodes[f"ball_points/{cam}"]
                points[cam] = node.component.process(
                    node.assembler.assemble(
                        node.context, {"detections": detections[cam]}
                    )
                )
            traj = triangulate_clip(
                source, points, cameras, reprojection_px=20.0, min_frames=5
            ).trajectory
            track = BallTrack(
                left + np.arange(source.num_frames) / source.fps,
                traj.positions,
                traj.valid,
                source.fps,
            )
            pcs[method].append((source.clip_id, frame, track))
            print(
                method,
                source.clip_id,
                int(traj.valid.sum()),
                source.num_frames,
                flush=True,
            )
        frame += source.num_frames
    if dev:
        return {
            method: {clip_id: track for clip_id, _, track in rows}
            for method, rows in pcs.items()
        }
    return {
        method: BallTrack(
            np.concatenate([t.times for _, _, t in rows]),
            np.concatenate([t.positions for _, _, t in rows]),
            np.concatenate([t.valid for _, _, t in rows]),
            rows[0][2].fps,
            tuple(s for _, s, _ in rows),
        )
        for method, rows in pcs.items()
    }


def needs(row):
    start = row["global_start_sec"]
    fps = row["fps"]
    return (
        start + (row["reference_opening_frame"] or 0) / fps - 0.5,
        start + row["reference_terminal_frame"] / fps
        if row["reference_terminal_frame"] is not None
        else row["global_end_sec"],
    )


def covers(items, bounds):
    return any(w.start_sec <= bounds[0] and w.end_sec >= bounds[1] for w in items)


def process(args):
    output = args.output.resolve()
    began = perf_counter()
    test = args.test_only
    rows = load_json(args.reference)["clips"]
    reference = {r["clip_id"]: r for r in rows if (r["split"] == "test") == test}
    pilot_ref = {
        c: needs(r)
        for c, r in reference.items()
        if 150 <= r["global_start_sec"] < r["global_end_sec"] <= 450
    }
    cameras = load_alignment(args.alignment, ALIGNMENT_PIN).geometry.cameras
    methods = ("current", "wasb")
    chosen = load_json(output / "selection.json") if test else None
    selected_methods = (chosen["method"],) if test else methods
    cfgs = {
        method: runtime_config(
            args.checkpoints,
            "cpu",
            [
                f"ball_points.method={method}",
                f"ball_points.max_candidates={8 if method == 'wasb' else 1}",
            ],
        )
        for method in dict.fromkeys(("current", *selected_methods))
    }
    cfgs = {
        method: (cfg, TennisSceneOrchestrator(cfg).code_identity)
        for method, cfg in cfgs.items()
    }
    if test and chosen["method"] == "wasb":
        # Detection settings are independent of the point selector.
        cfgs["current"] = cfgs["wasb"]
    tracks = reconstruct(
        args.dataset.resolve(),
        args.evidence.resolve(),
        reference,
        cfgs,
        cameras,
        dev=True,
    )
    if test:
        pilot = np.load(output / f"pilot-ball-{chosen['method']}.npz")
        config = WindowConfig(**chosen["config"])
        items = cut_windows(
            flight_spans(
                BallTrack(
                    pilot["times"],
                    pilot["positions"],
                    pilot["valid"],
                    float(pilot["fps"]),
                    tuple(pilot["chunk_starts"]),
                ),
                config,
            ),
            150,
            450,
            config,
        )
        result = {
            "clips": {
                c: covers(
                    cut_windows(flight_spans(t, config), -1e9, 1e9, config),
                    needs(reference[c]),
                )
                for c, t in tracks[chosen["method"]].items()
            },
            "pilot": {c: covers(items, bounds) for c, bounds in pilot_ref.items()},
            "wall_seconds": perf_counter() - began,
        }
        write_json_atomic(output / "test-coverage.json", result)
        print(result)
        return

    pilot = reconstruct(
        args.pilot_dataset.resolve(),
        args.pilot_ball.resolve(),
        {},
        cfgs,
        cameras,
        dev=False,
    )
    for method, track in pilot.items():
        np.savez_compressed(output / f"pilot-ball-{method}.npz", **asdict(track))
    results = []
    for method in methods:
        for anchor in ANCHORS:
            seed = WindowConfig(anchor_speed_mps=anchor)
            pilot_flights = flight_spans(pilot[method], seed)
            clip_flights = {c: flight_spans(t, seed) for c, t in tracks[method].items()}
            for gap, lead, tail in GRID:
                for edge in (0,) if anchor == 0 else (0, 1.5, 3):
                    config = WindowConfig(
                        merge_gap_s=gap,
                        lead_s=lead,
                        tail_s=tail,
                        anchor_speed_mps=anchor,
                        edge_support_s=edge,
                    )
                    covered = {
                        c: covers(
                            cut_windows(flights, -1e9, 1e9, config), needs(reference[c])
                        )
                        for c, flights in clip_flights.items()
                    }
                    items = cut_windows(pilot_flights, 150, 450, config)
                    pilot_cover = {
                        c: covers(items, bounds) for c, bounds in pilot_ref.items()
                    }
                    seconds = sum(w.end_sec - w.start_sec for w in items)
                    results.append(
                        {
                            "method": method,
                            "config": asdict(config),
                            "train_val_covered": sum(covered.values()),
                            "missed_train_val": [
                                c for c, v in covered.items() if not v
                            ],
                            "pilot_train_val_covered": sum(pilot_cover.values()),
                            "missed_pilot_train_val": [
                                c for c, v in pilot_cover.items() if not v
                            ],
                            "window_seconds": seconds,
                            "window_count": len(items),
                        }
                    )
    eligible = [
        r
        for r in results
        if r["train_val_covered"] >= 0.95 * len(reference)
        and r["pilot_train_val_covered"] >= 0.95 * len(pilot_ref)
    ]
    ranked = sorted(
        eligible,
        key=lambda row: (
            row["window_seconds"],
            row["method"],
            *(
                row["config"][key]
                for key in (
                    "merge_gap_s",
                    "lead_s",
                    "tail_s",
                    "anchor_speed_mps",
                    "edge_support_s",
                )
            ),
        ),
    )
    diagnostics = {
        "results": results,
        "selected": ranked[0] if ranked else None,
        "eligible": len(eligible),
        "train_val": len(reference),
        "pilot_train_val": len(pilot_ref),
        "valid_3d_frames": {m: int(t.valid.sum()) for m, t in pilot.items()},
        "valid_3d_isolated": {
            m: [
                sum(int(t.valid.sum()) for t in v.values()),
                sum(len(t.times) for t in v.values()),
            ]
            for m, v in tracks.items()
        },
        "pilot_frames": len(pilot["current"].times),
        "wall_seconds": perf_counter() - began,
    }
    write_json_atomic(output / "tune.json", diagnostics)
    if not ranked:
        raise SystemExit("No candidate met both development coverage gates")
    best = ranked[0]
    write_json_atomic(output / "selection.json", best)
    write_json_atomic(output / "selected-config.json", best["config"])
    print(best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "dataset",
        "evidence",
        "pilot-dataset",
        "pilot-ball",
        "reference",
        "alignment",
        "checkpoints",
        "output",
    ):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--test-only", action="store_true")
    process(parser.parse_args())


if __name__ == "__main__":
    main()
