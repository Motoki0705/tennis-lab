"""Extrapolate the pilot to the full video and apply the stage B launch gate.

Stage 1 (ball) is measured in the pilot. Stage 2 (people and the multiview body
recovery on the windows) uses the per-frame wall time of the same recipe on the
same video: i2363 (people, TensorRT FP16) and node 106 (3D-tracking bodies).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

from src.utils.io import load_json, write_json_atomic

FPS = 60000 / 1001
CLIP_FRAMES = 46228  # the 69 oracle clips
I2363_WALL_S = 43858.458501909  # people + legacy body, run 83
NODE106_WALL_S = 4541.326202505  # 3D-tracking body recovery, run 106
BUDGET_H = {"ball_and_people": 17.0, "body": 1.5}  # stage A upper estimate
FACTOR = 1.3
COVERAGE_MIN = 0.95


def elapsed_seconds(log: Path) -> float:
    match = re.search(
        r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (?:(\d+):)?(\d+):([\d.]+)",
        log.read_text(errors="replace"),
    )
    if match is None:
        raise ValueError(f"No /usr/bin/time elapsed line in {log}")
    hours, minutes, seconds = match.groups()
    return int(hours or 0) * 3600 + int(minutes) * 60 + float(seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--ball-log", type=Path, required=True)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export = load_json(args.export)
    report = load_json(args.windows)
    clips = load_json(args.reference)["clips"]
    start, end = export["common_coverage_sec"]
    full_start = max(0.0, start)
    full_seconds = end - full_start
    match = (clips[0]["global_start_sec"], clips[-1]["global_end_sec"])
    pilot_frames = sum(chunk["num_frames"] for chunk in export["chunks"])
    pilot_seconds = report["range_sec"][1] - report["range_sec"][0]
    ball_s = elapsed_seconds(args.ball_log)
    fraction = report["window_fraction"]
    full_frames = full_seconds * FPS
    window_s = {
        # The pilot fraction over the whole recording.
        "linear": fraction * full_seconds,
        # The pilot fraction inside the match; warm-up and end fully windowed.
        "conservative": fraction * (match[1] - match[0])
        + (full_seconds - (match[1] - match[0])),
    }
    stages: dict[str, Any] = {}
    for case, seconds in window_s.items():
        frames = seconds * FPS
        ball = ball_s * full_frames / pilot_frames
        people = I2363_WALL_S * frames / CLIP_FRAMES
        body = NODE106_WALL_S * frames / CLIP_FRAMES
        stages[case] = {
            "window_seconds": seconds,
            "window_frames": frames,
            "hours": {
                "ball": ball / 3600,
                "people": people / 3600,
                "ball_and_people": (ball + people) / 3600,
                "body": body / 3600,
                "total": (ball + people + body) / 3600,
            },
        }
    limits = {key: FACTOR * value for key, value in BUDGET_H.items()}
    limits["total"] = FACTOR * sum(BUDGET_H.values())
    coverage = report["coverage"]
    gate = {
        case: {
            "ball_and_people": stage["hours"]["ball_and_people"]
            <= limits["ball_and_people"],
            "body": stage["hours"]["body"] <= limits["body"],
            "total": stage["hours"]["total"] <= limits["total"],
        }
        for case, stage in stages.items()
    }
    write_json_atomic(
        args.output,
        {
            "pilot": {
                "range_sec": report["range_sec"],
                "seconds": pilot_seconds,
                "synchronized_frames": pilot_frames,
                "ball_job_wall_seconds": ball_s,
                "ball_seconds_per_camera_frame": ball_s / (4 * pilot_frames),
                "export_wall_seconds": export["wall_seconds"],
                "export_workers": export["workers"],
                "window_fraction": fraction,
            },
            "full": {
                "range_sec": [full_start, end],
                "seconds": full_seconds,
                "frames": full_frames,
                "match_sec": list(match),
            },
            "rates": {
                "people_seconds_per_frame": I2363_WALL_S / CLIP_FRAMES,
                "body_seconds_per_frame": NODE106_WALL_S / CLIP_FRAMES,
            },
            "extrapolation": stages,
            "limits_hours": limits,
            "gpu_gate": gate,
            "coverage_gate": {
                "rate": coverage["rate"],
                "covered": coverage["covered"],
                "clips": coverage["clips"],
                "passes": coverage["rate"] is not None
                and coverage["rate"] >= COVERAGE_MIN,
            },
        },
    )


if __name__ == "__main__":
    main()
