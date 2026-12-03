"""Render and measure the longest S1 recovery windows outside fixed test."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from pathlib import Path
from time import perf_counter, process_time
from typing import Any

import cv2
import numpy as np
from fixed_inputs import PROTOCOL, head, read_json, write_json
from measure import Trace, input_signature
from render_comparison import window_video
from replay_comparison import _write_shot, environment
from replay_s1_orientation import untimed

from src.tennis_scene.evaluation.body_placement.metrics import (
    coverage,
    distribution,
    input_support,
    solver_effort,
)
from src.tennis_scene.evaluation.body_placement.replay import (
    cpu_geometry,
    geometry_asset_paths,
    open_placement_clip,
    replay_placement,
)
from src.tennis_scene.evaluation.body_placement.stages import StageRecorder
from src.utils.checksum import dual_sha256


def recovery_windows(ledger: Path, non_test: set[str]) -> list[dict[str, Any]]:
    selections: dict[tuple[str, int, int, int], str] = {}
    with ledger.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if (
                row["condition"] != "S1"
                or row["clip"] not in non_test
                or row["scope"] != "player"
                or row["change"] != "recovered"
                or row["stage_or_reason"] not in ("root", "mesh")
            ):
                continue
            ident = (
                row["clip"],
                int(row["player"]),
                int(row["start"]),
                int(row["stop"]),
            )
            if ident[3] - ident[2] != int(row["length"]) or ident[3] <= ident[2]:
                raise ValueError(f"Malformed recovery interval {ident}")
            if ident not in selections or row["stage_or_reason"] == "root":
                selections[ident] = row["stage_or_reason"]
    ordered = sorted(selections, key=lambda key: (key[2] - key[3], key))
    if len(ordered) < 2:
        raise ValueError("Expected two distinct root or mesh recovery windows")
    return [
        {
            "id": f"recovery_{clip}_{selections[(clip, player, start, stop)]}_f{start}-{stop - 1}",
            "clip": clip,
            "player": player,
            "start": start,
            "stop": stop,
            "recovered_stage": selections[(clip, player, start, stop)],
        }
        for clip, player, start, stop in ordered[:2]
    ]


def motion_in_window(
    trace: Trace, window: dict[str, Any], acute_deg: float
) -> dict[str, Any]:
    (person,) = np.flatnonzero(trace["player_ids"] == window["player"])
    rows = slice(window["start"], window["stop"])
    frames, times = trace["frame"][rows], trace["time_s"][rows]
    if not np.array_equal(frames, np.arange(window["start"], window["stop"])) or np.any(
        np.diff(times) <= 0
    ):
        raise ValueError(f"Unexpected original timeline for {window['id']}")
    seg, valid = (
        trace["body_segment_id"][person, rows],
        trace["root_valid"][person, rows],
    )
    positions = trace["root_position_court_m"][person, rows]
    pair = valid[:-1] & valid[1:] & (seg[1:] == seg[:-1]) & (seg[1:] >= 0)
    frame_after = frames[1:][pair]
    angle = np.rad2deg(trace["final_step_rad"][person, rows][1:][pair])
    velocity = (np.linalg.norm(np.diff(positions, axis=0), axis=-1) / np.diff(times))[
        pair
    ]
    return {
        "root_valid_frames": int(valid.sum()),
        "mesh_valid_frames": int(trace["mesh_valid"][person, rows].sum()),
        "adjacent_so3_angle_deg": distribution(angle),
        "root_speed_mps": distribution(velocity),
        "angle_max_frame_after": int(frame_after[np.argmax(angle)])
        if angle.size
        else None,
        "speed_max_frame_after": int(frame_after[np.argmax(velocity)])
        if velocity.size
        else None,
        "frames_after_angle_at_least_45_deg": frame_after[angle >= acute_deg].tolist(),
        "frames_after_root_speed_over_12_mps": frame_after[velocity > 12.0].tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("body_models", type=Path)
    parser.add_argument("phase1_replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    wall, cpu = perf_counter(), process_time()
    environment()
    cv2.setNumThreads(1)
    bundle = PROTOCOL.parent
    plan = read_json(PROTOCOL)
    pinned = read_json(bundle / "input-receipt.json")
    if dual_sha256(args.benchmark / "manifest.json") != plan["manifest_sha256"]:
        raise ValueError("Recovery review requires the pinned benchmark")
    phase1 = read_json(bundle / "phase1/phase1-replay.json")
    ledger = bundle / "phase1/coverage-changes.csv"
    non_test = set(pinned["clips"]) - set(plan["test"])
    selected = recovery_windows(ledger, non_test)
    assets = geometry_asset_paths(args.body_models)
    if {name: dual_sha256(path) for name, path in assets.items()} != pinned[
        "body_assets_sha256"
    ]:
        raise ValueError("Geometry assets changed since the input audit")
    output = args.output.resolve()
    benchmark = args.benchmark.resolve()
    if benchmark in (output, *output.parents):
        raise ValueError("Recovery video must be written outside the benchmark")
    output.mkdir(parents=True, exist_ok=False)
    shots = output / "shots"
    numbers: dict[str, dict[str, Any]] = {window["id"]: {} for window in selected}
    prior_digests = {}
    for name in dict.fromkeys(window["clip"] for window in selected):
        digest = phase1["clip_reports_sha256"][name]
        prior = read_json(args.phase1_replay / name / "report.json", digest)
        prior_digests[name] = digest
        scene = pinned["clips"][name]["scene"]
        clip = open_placement_clip(
            benchmark / scene["path"], scene_sha256=scene["sha256"]
        )
        target = shots / name
        windows = [window for window in selected if window["clip"] == name]
        files = {}
        with cpu_geometry(clip, assets) as body:
            for label in ("S0", "S1"):
                config = clip.config(
                    {
                        **plan["solver"][label],
                        **plan["window"],
                        **plan["orientation"]["B0"],
                    }
                )
                support = input_support(clip, config)
                recorder = StageRecorder(clip, support, config)
                placed = replay_placement(
                    clip, body, config=config, trace_sink=recorder
                )
                trace = recorder.finish(placed)
                stored = prior["cases"][label]
                if label == "S0":
                    base = placed
                actual = {
                    "input_arrays_sha256": input_signature(trace),
                    "resolved_config": asdict(clip.resolved_config(config)),
                    "coverage": coverage(placed, support, baseline=base),
                    "solver_effort": solver_effort(placed),
                }
                changed = [
                    key
                    for key, value in actual.items()
                    if untimed(value) != untimed(stored[key])
                ]
                if changed:
                    raise ValueError(
                        f"The recovery replay changed from phase 1 in {name} {label}: {changed}"
                    )
                folder = target / label
                folder.mkdir(parents=True)
                for window in windows:
                    item = motion_in_window(trace, window, plan["metrics"]["acute_deg"])
                    measured = item[f"{window['recovered_stage']}_valid_frames"]
                    if measured != (
                        window["stop"] - window["start"] if label == "S1" else 0
                    ):
                        raise ValueError(
                            f"The recovered window changed in {name} {label}"
                        )
                    numbers[window["id"]][label] = item
                    _write_shot(
                        folder,
                        window,
                        placed,
                        trace,
                        np.atleast_2d(body.root_regressor)[:1].astype(np.float32),
                    )
                    relative = f"{label}/{window['id']}.npz"
                    files[relative] = dual_sha256(target / relative)
        write_json(target / "report.json", {"files_sha256": files})

    videos = []
    for window in selected:
        videos.append(
            {
                **window_video(window, ["S0", "S1"], pinned, shots, benchmark, output),
                "motion_in_recovered_window": numbers[window["id"]],
            }
        )
        print(f"Rendered {window['id']}", flush=True)
    write_json(
        output / "recovery-videos.json",
        {
            "code_commit": head(),
            "ledger_sha256": dual_sha256(ledger),
            "phase1_clip_reports_sha256": prior_digests,
            "shot_sha256": {
                name: read_json(shots / name / "report.json")["files_sha256"]
                for name in prior_digests
            },
            "cpu_seconds": process_time() - cpu,
            "wall_seconds": perf_counter() - wall,
            "videos": videos,
        },
    )


if __name__ == "__main__":
    main()
