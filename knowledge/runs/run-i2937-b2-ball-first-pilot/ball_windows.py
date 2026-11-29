"""Triangulate chunk ball points with the fixed cameras and cut ball windows.

Every saved ``camera_alignment`` of the 55 calibrated Meiji clips is the same
artifact (the cameras are fixed and calibrated from the video-shared court), so
one pinned geometry triangulates any time of the video. The triangulation is
the standard ``reconstruct_ball`` with the ``ball_reconstruction`` settings.

A window is a run of ball flight, extended by a lead-in and a tail. The window
constants come from ``--config`` (``window-config.json``, chosen on the
train/val oracle clips by ``tune_windows.py``). Coverage of the oracle clips is
scored afterwards from the reference rows in ``reference.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.pipeline.components.ball.ball_points import BallPointsOutput
from src.tennis_scene.pipeline.components.ball.ball_reconstruction import (
    reconstruct_ball,
    single_ball_observations,
)
from src.tennis_scene.pipeline.components.court.camera_alignment import (
    CameraAlignmentOutput,
)
from src.tennis_scene.pipeline.input_assembly.observations import gather_balls
from src.tennis_scene.pipeline.orchestration.clip_inputs import prepare_video_inputs
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.utils.io import json_value, load_json, write_json_atomic

VIDEO = "video_000"
CAMERAS = ("cam0", "cam1", "cam2", "cam3")
ALIGNMENT_SHA256 = "3b10d430436f7730dcac678a4741a5d1b9905ad6f9f56052f60bb16427b547c2"
REPROJECTION_PX = 20.0  # pipeline.yaml ball_reconstruction
MIN_FRAMES = 5
COVER_LEAD_S = 0.5  # coverage needs this much before the opening serve


@dataclass(frozen=True)
class WindowConfig:
    flight_speed_mps: float = 5.0  # above a carried or held ball, below any stroke
    flight_min_frames: int = 6  # 0.1 s of sustained flight
    flight_bridge_frames: int = 3  # missing frames inside one flight
    merge_gap_s: float = 3.0  # flights of one point
    lead_s: float = 1.0  # serve toss before the first stroke
    tail_s: float = 1.0  # last bounces after the final flight
    max_window_s: float = 68.0  # standard pipeline limit (2,048 sampled frames)


def load_config(path: Path) -> WindowConfig:
    values = load_json(path)
    if set(values) != {f.name for f in fields(WindowConfig)}:
        raise ValueError(f"{path} must give every WindowConfig field")
    return WindowConfig(**values)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cameras(path: Path) -> tuple[Any, ...]:
    if sha256(path) != ALIGNMENT_SHA256:
        raise ValueError("Camera alignment differs from the pinned artifact")
    descriptor = json.loads(path.read_text())
    for name, item in descriptor["arrays"].items():
        if sha256(path.parent / name) != item["sha256"]:
            raise ValueError(f"Camera alignment array {name} is corrupt")
    output = ArtifactCodec(CameraAlignmentOutput).load(
        descriptor["payload"], path.parent, descriptor["arrays"]
    )
    geometry = output.geometry
    if geometry is None or geometry.camera_ids != CAMERAS:
        raise ValueError("Pinned alignment lacks the four-camera geometry")
    cameras: tuple[Any, ...] = geometry.cameras
    return cameras


@dataclass(frozen=True)
class Track:
    times: NDArray[np.float64]
    positions: NDArray[np.float32]
    valid: NDArray[np.bool_]
    fps: float


def triangulate(
    dataset: Path, ball: Path, cameras: tuple[Any, ...]
) -> tuple[Track, list[dict[str, Any]]]:
    progress = _complete_progress(ball)
    _, prepared = prepare_video_inputs(dataset, VIDEO)
    pieces, chunks = [], []
    for clip in sorted(
        prepared,
        key=lambda c: load_json(c.inputs.clip_dir / "clip.json")["global_start_sec"],
    ):
        source = clip.media.source
        manifest = load_json(clip.inputs.clip_dir / "clip.json")
        clip_id = clip.inputs.record.clip_id
        store = ClipStore(
            ball / "store" / clip_id, json_value(source), memory_entries=0
        )
        artifacts = {
            f"ball_{camera}": store.load(
                ArtifactRef(
                    **progress["clips"][clip_id][f"ball_points/{camera}"]["reference"]
                ),
                ArtifactCodec(BallPointsOutput),
            )
            for camera in CAMERAS
        }
        result = triangulate_clip(source, artifacts, cameras)
        frames = source.num_frames
        times = manifest["global_start_sec"] + np.arange(frames) / source.fps
        valid = result.trajectory.valid
        pieces.append((times, result.trajectory.positions, valid))
        chunks.append(
            {
                "clip_id": clip_id,
                "frames": frames,
                "valid_3d": int(valid.sum()),
                "observed_2d": {
                    c: int(a.observed.sum())
                    for c, a in zip(
                        CAMERAS, (artifacts[f"ball_{c}"] for c in CAMERAS), strict=True
                    )
                },
                "status": result.status,
            }
        )
    fps = prepared[0].media.source.fps
    track = Track(
        np.concatenate([p[0] for p in pieces]),
        np.concatenate([p[1] for p in pieces]),
        np.concatenate([p[2] for p in pieces]),
        fps,
    )
    if np.any(np.diff(track.times) <= 0):
        raise ValueError("Chunks overlap or are out of order")
    return track, chunks


def triangulate_clip(
    source: Any, artifacts: dict[str, BallPointsOutput], cameras: tuple[Any, ...]
) -> Any:
    """The standard single-ball reconstruction with the pinned cameras."""
    grouped = single_ball_observations(
        gather_balls(source, artifacts).select_views(tuple(range(len(CAMERAS)))),
        threshold=0.0,
    )
    return reconstruct_ball(
        grouped,
        cameras,
        fps=source.fps,
        reprojection_px=REPROJECTION_PX * source.pixel_threshold_scale,
        min_frames=MIN_FRAMES,
    )


def _complete_progress(ball: Path) -> dict[str, Any]:
    attempts = sorted((ball / "attempts").glob("*/progress.json"))
    complete = [load_json(p) for p in attempts if load_json(p)["status"] == "complete"]
    if len(complete) != 1:
        raise ValueError(
            f"Expected exactly one complete ball attempt, found {len(complete)}"
        )
    progress: dict[str, Any] = complete[0]
    return progress


def speeds(track: Track) -> NDArray[np.float64]:
    """Central difference over valid neighbours, one-sided at gaps."""
    p = track.positions.astype(np.float64)
    v = track.valid
    speed = np.full(len(p), np.nan)
    dt = 1.0 / track.fps
    prev_ok = np.r_[False, v[:-1] & v[1:]]
    next_ok = np.r_[v[:-1] & v[1:], False]
    step = np.linalg.norm(np.diff(p, axis=0), axis=1) / dt
    backward = np.r_[np.nan, step]
    forward = np.r_[step, np.nan]
    both = prev_ok & next_ok
    speed[both] = (backward[both] + forward[both]) / 2
    speed[prev_ok & ~next_ok] = backward[prev_ok & ~next_ok]
    speed[next_ok & ~prev_ok] = forward[next_ok & ~prev_ok]
    return speed


def runs(mask: NDArray[np.bool_], bridge: int) -> list[tuple[int, int]]:
    """Half-open index runs of ``mask`` joined over gaps of at most ``bridge``."""
    index = np.flatnonzero(mask)
    if not len(index):
        return []
    breaks = np.flatnonzero(np.diff(index) > bridge + 1)
    starts = np.r_[index[0], index[breaks + 1]]
    ends = np.r_[index[breaks], index[-1]] + 1
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def _split(
    flights: list[tuple[float, float]], config: WindowConfig
) -> list[list[tuple[float, float]]]:
    """Split a merged run at its widest flight gap until it fits the pipeline."""
    left, right = flights[0][0] - config.lead_s, flights[-1][1] + config.tail_s
    if right - left <= config.max_window_s or len(flights) == 1:
        return [flights]
    gaps = [flights[i + 1][0] - flights[i][1] for i in range(len(flights) - 1)]
    cut = int(np.argmax(gaps)) + 1
    return _split(flights[:cut], config) + _split(flights[cut:], config)


def flight_spans(track: Track, config: WindowConfig) -> list[tuple[float, float]]:
    """Global first and last times of each sustained run above the flight speed."""
    flying = np.nan_to_num(speeds(track), nan=0.0) >= config.flight_speed_mps
    return [
        (float(track.times[a]), float(track.times[b - 1]))
        for a, b in runs(flying, config.flight_bridge_frames)
        if b - a >= config.flight_min_frames
    ]


def windows(
    flights: list[tuple[float, float]], start: float, end: float, config: WindowConfig
) -> list[dict[str, Any]]:
    merged: list[list[tuple[float, float]]] = []
    for span in flights:
        if merged and span[0] - merged[-1][-1][1] <= config.merge_gap_s:
            merged[-1].append(span)
        else:
            merged.append([span])
    result = []
    for group in merged:
        pieces = _split(group, config)
        for piece in pieces:
            left, right = (
                max(start, piece[0][0] - config.lead_s),
                min(end, piece[-1][1] + config.tail_s),
            )
            result.append(
                {
                    "start_sec": left,
                    "end_sec": right,
                    "seconds": right - left,
                    "flights": len(piece),
                    "split_from_longer_run": len(pieces) > 1,
                    "over_pipeline_limit": right - left > config.max_window_s,
                }
            )
    # Extended windows may touch; the union is what stage 2 processes.
    return result


def union_seconds(items: list[dict[str, Any]]) -> float:
    total, last = 0.0, -np.inf
    for item in sorted(items, key=lambda w: w["start_sec"]):
        left = max(item["start_sec"], last)
        if item["end_sec"] > left:
            total += item["end_sec"] - left
        last = max(last, item["end_sec"])
    return total


def coverage(
    items: list[dict[str, Any]], reference: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    rows = []
    for ref in reference:
        fps = ref["fps"]
        opening = ref["global_start_sec"] + (
            ref["reference_opening_frame"] / fps
            if ref["reference_opening_frame"] is not None
            else 0.0
        )
        terminal = (
            ref["global_start_sec"] + ref["reference_terminal_frame"] / fps
            if ref["reference_terminal_frame"] is not None
            else ref["global_end_sec"]
        )
        need = (opening - COVER_LEAD_S, terminal)
        hits = [
            w for w in items if w["start_sec"] <= need[0] and w["end_sec"] >= need[1]
        ]
        clip_span = (ref["global_start_sec"], ref["global_end_sec"])
        overlap = sum(
            max(
                0.0, min(w["end_sec"], clip_span[1]) - max(w["start_sec"], clip_span[0])
            )
            for w in items
        )
        rows.append(
            {
                "clip_id": ref["clip_id"],
                "split": ref["split"],
                "essential_sec": list(need),
                "terminal_from": "reference"
                if ref["reference_terminal_frame"] is not None
                else "clip_end",
                "covered": bool(hits),
                "whole_clip_in_one_window": any(
                    w["start_sec"] <= clip_span[0] and w["end_sec"] >= clip_span[1]
                    for w in items
                ),
                "clip_fraction_in_windows": min(
                    1.0, overlap / (clip_span[1] - clip_span[0])
                ),
                "lead_margin_sec": (need[0] + COVER_LEAD_S - hits[0]["start_sec"])
                if hits
                else None,
                "nearest_windows": [
                    w
                    for w in items
                    if w["end_sec"] >= clip_span[0] and w["start_sec"] <= clip_span[1]
                ],
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--ball", type=Path, required=True)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, required=True, help="WindowConfig fields as JSON."
    )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--track", type=Path, help="Optional NPZ of the global ball track."
    )
    args = parser.parse_args()
    config = load_config(args.config)
    began = time.perf_counter()
    cameras = load_cameras(args.alignment)
    track, chunks = triangulate(args.dataset.resolve(), args.ball.resolve(), cameras)
    triangulated = time.perf_counter()
    start, end = float(track.times[0]), float(track.times[-1]) + 1.0 / track.fps
    flights = flight_spans(track, config)
    items = windows(flights, start, end, config)
    reference = [
        row
        for row in load_json(args.reference)["clips"]
        if start <= row["global_start_sec"] and row["global_end_sec"] <= end
    ]
    rows = coverage(items, reference)
    covered = sum(row["covered"] for row in rows)
    report = {
        "range_sec": [start, end],
        "frames": len(track.times),
        "valid_3d_frames": int(track.valid.sum()),
        "constants": {
            **asdict(config),
            "config_sha256": sha256(args.config),
            "cover_lead_s": COVER_LEAD_S,
            "reprojection_px": REPROJECTION_PX,
        },
        "alignment_sha256": ALIGNMENT_SHA256,
        "chunks": chunks,
        "flights": len(flights),
        "windows": items,
        "window_union_seconds": union_seconds(items),
        "window_fraction": union_seconds(items) / (end - start),
        "windows_over_pipeline_limit": sum(w["over_pipeline_limit"] for w in items),
        "windows_split_from_longer_runs": sum(
            w["split_from_longer_run"] for w in items
        ),
        "coverage": {
            "clips": len(rows),
            "covered": covered,
            "rate": covered / len(rows) if rows else None,
            "by_split": {
                split: [
                    sum(r["covered"] for r in rows if r["split"] == split),
                    sum(r["split"] == split for r in rows),
                ]
                for split in ("train", "val", "test")
            },
            "whole_clip_in_one_window": sum(
                r["whole_clip_in_one_window"] for r in rows
            ),
        },
        "clips": rows,
        "seconds": {
            "triangulate": triangulated - began,
            "total": time.perf_counter() - began,
        },
    }
    write_json_atomic(args.report, report)
    if args.track is not None:
        np.savez_compressed(
            args.track,
            times=track.times,
            positions=track.positions,
            valid=track.valid,
            speed=speeds(track),
        )
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "valid_3d_frames",
                    "frames",
                    "flights",
                    "window_union_seconds",
                    "window_fraction",
                    "coverage",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
