"""Extrapolate measured ball work and windowed stage timings to a full video."""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path

from src.utils.io import load_json, write_json_atomic

FPS = 60000 / 1001
RUNS = Path(__file__).resolve().parent.parent
LIMITS_H = {"ball_and_people": 22.1, "body": 1.95, "total": 24.05}
COVERAGE_MIN = 0.95


@dataclass(frozen=True)
class Timing:
    seconds: float
    source_frames: int

    def hours(self, frames: float) -> float:
        return self.seconds * frames / self.source_frames / 3600


def elapsed_seconds(log: Path) -> float:
    match = re.search(
        r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (?:(\d+):)?(\d+):([\d.]+)",
        log.read_text(errors="replace"),
    )
    if match is None:
        raise ValueError(f"No /usr/bin/time elapsed line in {log}")
    hours, minutes, seconds = match.groups()
    return int(hours or 0) * 3600 + int(minutes) * 60 + float(seconds)


def window_timings() -> dict[str, tuple[Timing, Timing]]:
    """Use separate historical stages, with their observed frame denominators."""
    prior = RUNS / "run-i2363-trt-player-video"
    with (prior / "clips.csv").open() as source:
        clips = list(csv.DictReader(source))
    all_frames = sum(int(row["frames"]) for row in clips)
    generated_frames = sum(int(row["frames"]) for row in clips if row["status"] == "generated")
    models = load_json(prior / "performance.json")["by_model"]
    two_d = models["dino"]["wall_seconds"] + models["vitpose"]["wall_seconds"]
    appearance = models["clip"]["wall_seconds"]
    pose = load_json(RUNS / "run-multiview-pose-link-recall-20261124/meiji4.json")
    tracks = load_json(RUNS / "run-i2445-player-slot-integration/meiji4.json")
    return {
        "people": (Timing(two_d, all_frames), Timing(two_d + appearance, all_frames)),
        # Node 106's five new-body stages on the 55 common clips, then the
        # full new-body recorder on all 69. Each replay already had 2D and tracks.
        "body": (Timing(2721.38, generated_frames), Timing(4541.326202505, all_frames)),
        # Alternate measurements from the respective run READMEs.
        "candidates": (Timing(pose["wall_seconds"], all_frames), Timing(571.58, all_frames)),
        "player_slots": (Timing(tracks["wall_seconds"], all_frames), Timing(135.90, all_frames)),
    }


def limit_status(hours: list[float], limit: float) -> str:
    low, high = hours
    if high <= limit:
        return "within_limit"
    if low > limit:
        return "over_limit"
    return "straddles_limit"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True)
    ball_timing = parser.add_mutually_exclusive_group(required=True)
    ball_timing.add_argument("--ball-log", type=Path)
    ball_timing.add_argument("--ball-wall-seconds", type=float)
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
    ball_s = elapsed_seconds(args.ball_log) if args.ball_log is not None else args.ball_wall_seconds
    if not 0 < ball_s < float("inf"):
        parser.error("ball wall time must be finite and positive")
    fraction = report["window_fraction"]
    full_frames = full_seconds * FPS
    window_s = {
        "linear": fraction * full_seconds,
        # The full match scales with the pilot. Warm-up and end stay windowed.
        "conservative": fraction * (match[1] - match[0])
        + (full_seconds - (match[1] - match[0])),
    }
    timings = window_timings()
    ball_hours = Timing(ball_s, pilot_frames).hours(full_frames)
    stages = {}
    gate = {}
    for case, seconds in window_s.items():
        frames = seconds * FPS
        window_hours = {
            stage: [measurement.hours(frames) for measurement in estimates]
            for stage, estimates in timings.items()
        }
        ball_and_people = [ball_hours + value for value in window_hours["people"]]
        combined = {
            "ball_and_people": ball_and_people,
            "body": window_hours["body"],
            "total": [people + body for people, body in zip(
                ball_and_people, window_hours["body"], strict=True,
            )],
        }
        stages[case] = {
            "window_seconds": seconds,
            "window_frames": frames,
            "hours": {"ball": ball_hours, "people": window_hours["people"], **combined},
            "cpu_hours": {stage: window_hours[stage] for stage in ("candidates", "player_slots")},
        }
        gate[case] = {stage: limit_status(hours, LIMITS_H[stage]) for stage, hours in combined.items()}
    coverage = report["coverage"]
    covered = coverage["rate"] is not None and coverage["rate"] >= COVERAGE_MIN
    write_json_atomic(
        args.output,
        {
            "version": 2,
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
            "timing_observations": {
                stage: [{"seconds": item.seconds, "source_frames": item.source_frames}
                        for item in estimates]
                for stage, estimates in timings.items()
            },
            "extrapolation": stages,
            "limits_hours": LIMITS_H,
            "gpu_gate": gate,
            "coverage_gate": {
                "rate": coverage["rate"], "covered": coverage["covered"],
                "clips": coverage["clips"], "passes": covered,
            },
            "launch_ready": covered and all(
                state == "within_limit" for stages_at_limit in gate.values()
                for state in stages_at_limit.values()
            ),
        },
    )


if __name__ == "__main__":
    main()
