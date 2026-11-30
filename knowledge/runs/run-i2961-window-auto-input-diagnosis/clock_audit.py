"""Audit the trial's camera frame origins, scene arrays and relative time."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.tennis_scene.analytics.point_outcome.inputs import (
    ObservationClip,
    read_unlabeled_observations,
)
from src.utils.checksum import dual_sha256
from src.utils.io import load_json, write_json_atomic

C6_PIN = "22926c2deb6693f58336bb8822136ff74f43f675276d2e26a343c70d7a5ded9a"
V5_PIN = "50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7"
REFERENCE_PIN = "72edbb7d12e4dd248447f16d2970a5c97ca0c3acc0e5f8f4cc10af2d21cfec06"


@dataclass(frozen=True)
class Clip:
    row: dict
    meta: dict
    observed: ObservationClip

    @property
    def key(self):
        return self.row["clip_id"]

    @property
    def start(self):
        return self.meta["global_start_sec"]

    @property
    def end(self):
        return self.meta["global_end_sec"]

    @property
    def times(self):
        return self.start + np.arange(self.observed.frames) / self.observed.fps


def checked_json(path, expected):
    if dual_sha256(path) != expected:
        raise ValueError(f"Unexpected evidence digest: {path}")
    return load_json(path)


def read_clips(root, pin, keys=None):
    manifest = checked_json(root / "manifest.json", pin)
    clips = []
    for row in manifest["clips"]:
        if keys is not None and row["clip_id"] not in keys:
            continue
        info = row["clip_json"]
        meta = checked_json(root / info["path"], info["sha256"])
        observed = read_unlabeled_observations(root, row)
        if (meta["clip_id"], meta["fps"], meta["num_frames"]) != (
            observed.clip_id,
            observed.fps,
            observed.frames,
        ):
            raise ValueError(f"Mismatched timeline: {row['clip_id']}")
        clips.append(Clip(row, meta, observed))
    if keys is not None and {clip.key for clip in clips} != keys:
        raise ValueError("Incomplete requested clip selection")
    return sorted(clips, key=lambda clip: clip.start)


def load_trial(pilot, v5, reference):
    selected = [
        row
        for row in checked_json(reference, REFERENCE_PIN)["clips"]
        if 150 <= row["global_start_sec"] < row["global_end_sec"] <= 450
    ]
    windows = read_clips(
        pilot / "reconstruction/releases/auto-windows-pilot-v1", C6_PIN
    )
    clips = read_clips(v5, V5_PIN, {row["clip_id"] for row in selected})
    if len(clips) != 12 or len(windows) != 9:
        raise ValueError("Expected the fixed trial of 12 clips and nine windows")
    return windows, clips, selected


def matching_frames(clip, times, lag=0):
    """Project an external clock onto the nearest frame of a half-open clip."""
    shifted = times + lag / clip.observed.fps
    index = np.rint((shifted - clip.start) * clip.observed.fps).astype(np.int64)
    query = np.flatnonzero(
        (clip.start <= shifted)
        & (shifted < clip.end)
        & (index >= 0)
        & (index < clip.observed.frames)
    )
    return query, index[query]


def summary(values):
    if not len(values):
        return {"n": 0, "median": None, "p90": None, "max": None}
    values = np.asarray(values)
    return {
        "n": len(values),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.9)),
        "max": float(values.max()),
    }


def raw_indices(clip, camera):
    return np.rint((clip.times + camera["offset_sec"]) * camera["source_fps"]).astype(
        np.int64
    )


def camera_rows(clip):
    rows = {}
    for camera in clip.meta["cameras"]:
        indices = raw_indices(clip, camera)
        rows[camera["camera_id"]] = {
            **{
                key: camera[key]
                for key in (
                    "offset_sec",
                    "source_fps",
                    "source_frame_start",
                    "source_frame_end",
                )
            },
            "first_residual_frames": int(indices[0]) - camera["source_frame_start"],
            "last_residual_frames": int(indices[-1]) - camera["source_frame_end"],
        }
    return rows


def ball_distances(window, clip, lag=0):
    i, j = matching_frames(window, clip.times, lag)
    a, b = window.observed.arrays, clip.observed.arrays
    valid = a["ball_3d_valid"][j] & b["ball_3d_valid"][i]
    av, bv = a["ball_3d"][j[valid]], b["ball_3d"][i[valid]]
    return np.linalg.norm(av - bv, axis=1), np.linalg.norm(
        av - bv * [-1, -1, 1], axis=1
    )


def player_distances(window, clip, i, j, rotation):
    a, b = window.observed.arrays, clip.observed.arrays
    errors = []
    for left, right in zip(j, i, strict=True):
        av = a["player_position"][a["player_valid"][:, left], left]
        bv = b["player_position"][b["player_valid"][:, right], right] * rotation
        if len(av) and len(bv):
            distances = np.linalg.norm(av[:, None, :] - bv[None, :, :], axis=2)
            x, y = linear_sum_assignment(distances)
            errors.extend(distances[x, y])
    return errors


def compare(window, clip):
    i, j = matching_frames(window, clip.times)
    assert len(i) > 0 and int(i.max()) < clip.observed.frames
    w_camera = {c["camera_id"]: c for c in window.meta["cameras"]}
    v_camera = {c["camera_id"]: c for c in clip.meta["cameras"]}
    if w_camera.keys() != v_camera.keys():
        raise ValueError("Camera inventories differ")
    cameras = {}
    for key, w in sorted(w_camera.items()):
        v = v_camera[key]
        if (
            Path(w["source_path"]).name != Path(v["source_path"]).name
            or w["source_fps"] != v["source_fps"]
        ):
            raise ValueError(f"Raw camera source differs: {key}")
        diff = raw_indices(window, w)[j] - raw_indices(clip, v)[i]
        cameras[key] = {
            "offset_difference_sec": w["offset_sec"] - v["offset_sec"],
            "raw_frame_difference": {
                str(int(k)): int(n)
                for k, n in zip(*np.unique(diff, return_counts=True), strict=True)
            },
        }
    clock = (window.times[j] - clip.times[i]) * 1000
    ball, rotated_ball = ball_distances(window, clip)
    players = player_distances(window, clip, i, j, [1, 1, 1])
    rotated_players = player_distances(window, clip, i, j, [-1, -1, 1])
    row = {
        "v5_clip": clip.key,
        "window": window.key,
        "overlapping_frames": len(i),
        "relative_clock_ms": {
            "median": float(np.median(clock)),
            "max_abs": float(np.abs(clock).max()),
        },
        "camera_origins": cameras,
        "ball_distance_m": summary(ball),
        "player_distance_m": summary(players),
        "half_turn_ball_distance_m": summary(rotated_ball),
        "half_turn_player_distance_m": summary(rotated_players),
    }
    return row, ball, players, rotated_ball, rotated_players


def release_copy(pilot, window):
    body = load_json(pilot / "reconstruction/body.json")
    scene_dir = pilot / "reconstruction/scenes"
    relative = window.key + "/scene.json"
    path = scene_dir / relative
    index = load_json(path)
    if index["artifacts"]["scene_assembly"] != body["clips"][window.key]["scene"]:
        raise ValueError(f"Body receipt does not match the live assembly: {window.key}")
    ref = window.row["scene"]
    if dual_sha256(path) != ref["sha256"]:
        raise ValueError(f"Published scene index differs from the source: {window.key}")
    original = read_unlabeled_observations(
        scene_dir, {**window.row, "scene": {**ref, "path": relative}}
    )
    fields = [
        name
        for name in original.arrays
        if np.array_equal(
            original.arrays[name], window.observed.arrays[name], equal_nan=True
        )
    ]
    if set(fields) != original.arrays.keys():
        raise ValueError(
            f"Published assembly differs from reconstruction: {window.key}"
        )
    media = pilot / "window-media" / window.row["clip_json"]["path"]
    if dual_sha256(media) != window.row["clip_json"]["sha256"]:
        raise ValueError(f"Media and released timelines differ: {window.key}")
    return fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("pilot", "v5", "reference", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    began = perf_counter()
    windows, clips, refs = load_trial(args.pilot, args.v5, args.reference)
    origins = {clip.key: camera_rows(clip) for clip in (*windows, *clips)}
    pairs = [
        (window, clip)
        for clip in clips
        for window in windows
        if window.start < clip.end and clip.start < window.end
    ]
    rows, balls, players, rotated_balls, rotated_people = zip(
        *(compare(*pair) for pair in pairs), strict=True
    )
    shift_rows = []
    for lag in range(-120, 121):
        errors = np.concatenate([ball_distances(*pair, lag)[0] for pair in pairs])
        shift_rows.append({"lag_frames": lag, **summary(errors)})
    floor = shift_rows[120]["n"] * 0.75
    best = min(
        (r for r in shift_rows if r["n"] >= floor and r["n"]), key=lambda r: r["median"]
    )
    report = {
        "schema": "i2961_detector_window_clock_audit_v1",
        "sample": [row["clip_id"] for row in refs],
        "origin_metadata": origins,
        "release_arrays_verified": {
            clip.key: release_copy(args.pilot, clip) for clip in windows
        },
        "fps": sorted({clip.observed.fps for clip in (*windows, *clips)}),
        "max_abs_clock_ms": max(row["relative_clock_ms"]["max_abs"] for row in rows),
        "ball_m": summary(np.concatenate(balls)),
        "players_m": summary(np.concatenate(players)),
        "half_turn_ball_m": summary(np.concatenate(rotated_balls)),
        "half_turn_players_m": summary(np.concatenate(rotated_people)),
        "ball_lag_sweep": shift_rows,
        "best_ball_lag": best,
        "overlaps": rows,
        "wall_seconds": perf_counter() - began,
    }
    write_json_atomic(args.output, report)
    print(
        {
            key: report[key]
            for key in (
                "fps",
                "max_abs_clock_ms",
                "ball_m",
                "players_m",
                "best_ball_lag",
                "wall_seconds",
            )
        }
    )


if __name__ == "__main__":
    main()
