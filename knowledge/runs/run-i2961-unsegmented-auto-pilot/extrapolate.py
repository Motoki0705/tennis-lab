"""Scale checked pilot stage costs to the whole fixed-camera recording."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from shutil import disk_usage
from subprocess import check_output

from src.utils.io import load_json, write_json_atomic

GPU_PHASES = ("chunk_ball", "window_observations", "body")
MATCH_SECONDS = 1946.8


def size(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def elapsed(path):
    raw = path.read_text()
    match = re.search(r"Elapsed \(wall clock\) time .*:\s+([\d:.]+)\s*$", raw, re.M)
    if not match:
        raise ValueError(f"No wall time in {path}")
    return sum(float(v) * 60**i for i, v in enumerate(reversed(match[1].split(":"))))


def cpu_elapsed(path):
    raw = path.read_text()
    return sum(
        float(re.search(rf"{field} time \(seconds\): ([\d.]+)", raw)[1])
        for field in ("User", "System")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--reused-chunks", type=Path, required=True)
    parser.add_argument("--c3-chunk-export", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pilot = args.pilot
    recon = pilot / "reconstruction"
    windows = load_json(pilot / "windows.json")
    left, right = windows["range_sec"]
    span = right - left
    window_seconds = windows["window_seconds"]
    scale = MATCH_SECONDS / span
    chunk_export = load_json(args.c3_chunk_export)
    ball = load_json(pilot / "ball.json")
    replay = load_json(pilot / "ball-wasb.json")
    base_ball_bytes = int((pilot / "chunk-ball-bytes-before-reselect.txt").read_text())
    all_ball_bytes = int(
        check_output(
            ["du", "--apparent-size", "-sb", str(pilot / "chunk-ball")], text=True
        ).split()[0]
    )
    body = load_json(recon / "body.json")
    if any(result["status"] != "complete" for result in (ball, replay, body)):
        raise ValueError("Extrapolation needs a completed detector and body pilot")
    # Window stages scale with detector-window footage. The conservative
    # scenario uses the same within-match rate and covers all pre/post match.
    before_after = 154.417302 + MATCH_SECONDS - 1925.334182
    cautious_window_seconds = (MATCH_SECONDS - before_after) * (
        window_seconds / span
    ) + before_after
    cautious_scale = cautious_window_seconds / window_seconds
    rows = []

    def add(
        stage,
        seconds,
        bytes_used,
        on_windows,
        retry,
        *,
        source="C6 pilot",
        cpu_seconds=None,
    ):
        resource = "gpu" if stage in GPU_PHASES else "cpu"
        conservative = cautious_scale if on_windows else scale
        rows.append(
            {
                "stage": stage,
                "resource": resource,
                "pilot_wall_seconds": seconds,
                "pilot_cpu_seconds": cpu_seconds,
                "pilot_bytes": bytes_used,
                "sample_source": source,
                "linear_wall_hours": seconds * scale / 3600,
                "linear_bytes": round(bytes_used * scale),
                "linear_cpu_hours": cpu_seconds * scale / 3600
                if cpu_seconds is not None
                else None,
                "conservative_wall_hours": seconds * conservative / 3600,
                "conservative_bytes": round(bytes_used * conservative),
                "conservative_cpu_hours": cpu_seconds * conservative / 3600
                if cpu_seconds is not None
                else None,
                "retry_unit": retry,
            }
        )

    add(
        "chunk_export",
        chunk_export["wall_seconds"],
        size(args.reused_chunks),
        False,
        "60 s synchronized chunk",
        source="C3 identical chunk media; measured with five export workers",
    )
    add(
        "chunk_ball",
        elapsed(pilot / "chunk-ball.log"),
        base_ball_bytes,
        False,
        "chunk and cached camera stages",
        cpu_seconds=cpu_elapsed(pilot / "chunk-ball.log"),
    )
    add(
        "ball_point_reselection",
        elapsed(pilot / "time-ball-reselect.txt"),
        all_ball_bytes - base_ball_bytes,
        False,
        "same detector receipt, ball point nodes per chunk",
        cpu_seconds=cpu_elapsed(pilot / "time-ball-reselect.txt"),
    )
    add(
        "window_selection",
        elapsed(pilot / "time-windows.txt"),
        (pilot / "ball3d.npz").stat().st_size,
        False,
        "CPU rebuild of global ball/windows",
        cpu_seconds=cpu_elapsed(pilot / "time-windows.txt"),
    )
    add(
        "window_export",
        elapsed(pilot / "time-window-export.txt"),
        size(pilot / "window-media"),
        True,
        "window",
        cpu_seconds=cpu_elapsed(pilot / "time-window-export.txt"),
    )
    add(
        "shared_court",
        elapsed(pilot / "time-reconstruction-court.txt"),
        size(recon / "court"),
        True,
        "whole court scope; prepared media reused",
        cpu_seconds=cpu_elapsed(pilot / "time-reconstruction-court.txt"),
    )
    add(
        "window_observations",
        elapsed(pilot / "time-reconstruction-observe.txt"),
        size(recon / "observations"),
        True,
        "window and cached components",
        cpu_seconds=cpu_elapsed(pilot / "time-reconstruction-observe.txt"),
    )
    add(
        "pose_tracking",
        elapsed(pilot / "time-reconstruction-track.txt"),
        size(recon / "side") + size(recon / "candidates") + size(recon / "tracks"),
        True,
        "shared orientation and window pose/track artifacts",
        cpu_seconds=cpu_elapsed(pilot / "time-reconstruction-track.txt"),
    )
    add(
        "body",
        elapsed(pilot / "time-reconstruction-body.txt"),
        size(recon / "scenes"),
        True,
        "window and cached body components",
        cpu_seconds=cpu_elapsed(pilot / "time-reconstruction-body.txt"),
    )
    add(
        "release",
        elapsed(pilot / "time-reconstruction-release.txt"),
        size(recon / "releases"),
        True,
        "atomic versioned release",
        cpu_seconds=cpu_elapsed(pilot / "time-reconstruction-release.txt"),
    )
    analytics = pilot / "analytics"
    analytics_timing = pilot / "time-analytics.txt"
    add(
        "analytics",
        elapsed(analytics_timing),
        size(analytics) + (pilot / "evaluation.json").stat().st_size,
        True,
        "pinned ingest, statistics and evaluation",
        cpu_seconds=cpu_elapsed(analytics_timing),
    )
    available = disk_usage(pilot).free
    write_json_atomic(
        args.output,
        {
            "schema": "detector_window_extrapolation_v1",
            "full_range_sec": [0, MATCH_SECONDS],
            "pilot_range_sec": [left, right],
            "pilot_window_seconds": window_seconds,
            "linear_window_seconds": window_seconds * scale,
            "conservative_window_seconds": cautious_window_seconds,
            "outputs_available_bytes": available,
            "pilot_gpu_wall_seconds": sum(
                r["pilot_wall_seconds"] for r in rows if r["resource"] == "gpu"
            ),
            "missing_costs": [
                "allocation queue delays",
                "model artifact provisioning",
                "full video acceptance evaluation overhead beyond the linear estimate",
                "temporary PostgreSQL volume and peak space during media encoding",
            ],
            "stages": rows,
            "linear_bytes": sum(r["linear_bytes"] for r in rows),
            "conservative_bytes": sum(r["conservative_bytes"] for r in rows),
            **{
                f"{model}_{resource}_hours": sum(
                    r[f"{model}_wall_hours"] for r in rows if r["resource"] == resource
                )
                for model in ("linear", "conservative")
                for resource in ("gpu", "cpu")
            },
        },
    )


if __name__ == "__main__":
    main()
