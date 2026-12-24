"""Offline E020 evaluation. Only this stage reads the reviewed teachers."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import FileRef
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json_atomic

from ..features.inputs import INPUT_SHA, Row, VideoInputs
from ..generate_dataset.inputs import Arrays, resize_pixels
from ..training.data import read_teacher
from .audit import TEACHER, summarize
from .build import select
from .hires import DEFAULTS, highest, path, points
from .hires_run import identity, read, seed_peaks
from .hires_seed import SEED_SHA


def groups(t: Arrays) -> Arrays:
    ok = t["ball_weight"] > 0
    near = t["ball_3d"][:, 1] < 0
    masks = dict(all=ok, near=ok & near, far=ok & ~near)
    lo, hi = t["ball_intervals"].T
    keep = t["event_in_point"] & ~t["event_ignored_for_runs"]
    for kind in ("shot", "bounce"):
        mask = np.zeros_like(ok)
        for frame in t["event_frame"][keep & (t["event_kind"] == kind)]:
            if not ((lo <= frame) & (frame <= hi)).any():
                continue
            distance = np.where(ok, np.abs(t["frame"] - frame), np.inf)
            i = int(distance.argmin())
            if distance[i] > 2:
                raise ValueError("Contact without matching teacher time")
            mask[max(0, i - 2) : i + 3] = True
        masks[kind] = ok & mask
    return masks


def metrics(values: np.ndarray) -> Row:
    detected, error, oracle = values
    hit = detected.astype(bool)
    return dict(
        **summarize(hit, error),
        within8=float((hit & (error <= 8)).mean()) if len(error) else None,
        candidate8=float(oracle.mean()) if len(error) else None,
    )


def winner(scores: Row) -> str | None:
    baseline = scores["current.dp"]
    eligible = [
        name
        for name in DEFAULTS
        if all(
            scores[name + ".dp"][key] > baseline[key]
            for key in ("candidate8", "within8")
        )
    ]
    return max(eligible, key=lambda name: scores[name + ".dp"]["within8"], default=None)


def at_times(track: np.ndarray, frame: np.ndarray) -> np.ndarray:
    values: np.ndarray = track[frame].copy()
    ok = values[:, 3] > 0
    values[ok, :2] = resize_pixels(values[ok, :2])
    return values


def score(
    source: VideoInputs, seed_file: Path, output: Path, *, baseline_only: bool = False
) -> Row:
    teacher = source.inputs.parent / "teacher"
    labels = FileRef(teacher / "manifest.json", TEACHER).read_json()
    if labels["inputs_sha256"] != INPUT_SHA or labels["status"] != "reviewed":
        raise ValueError("Expected reviewed teacher")
    targets = {r["file"]: r for r in labels["examples"]}
    pools: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    methods = () if baseline_only else DEFAULTS
    hashes: Row = {}
    with np.load(FileRef(seed_file, SEED_SHA).verify(), allow_pickle=False) as seed:
        for row in source.rows:
            if row["split"] != "val":
                continue
            table = source.read(row)
            frame = table["frame"]
            t = read_teacher(teacher, targets[row["file"]], row, table)
            masks = groups(t)
            camera = PinholeCamera(row["camera"], table["K"], table["R"], table["t"])
            uv, front = camera.project(t["ball_3d"])
            if not front[masks["all"]].all():
                raise ValueError("Teacher behind camera")
            for name in ("current", *methods):
                tracks = {}
                if name == "current":
                    peaks = seed_peaks(seed, row)
                    tracks["input"] = select(*peaks, frame)
                    tracks["top"] = at_times(highest(peaks), frame)
                    tracks["dp"] = at_times(points(peaks, path(peaks)), frame)
                else:
                    meta = identity(name, source.video(row), row)
                    hashes[name] = meta["config_sha256"]
                    peaks, data = read(
                        output / name / row["file"], meta, row["num_frames"]
                    )
                    if len(peaks.score) != row["num_frames"]:
                        raise ValueError(f"Incomplete {name}/{row['file']}")
                    for key in ("top", "dp"):
                        tracks[key] = at_times(data[key], frame)
                distance = np.linalg.norm(
                    resize_pixels(peaks.uv[frame]) - uv[:, None], axis=-1
                )
                oracle = ((distance <= 8) & peaks.valid[frame]).any(1)
                for key, track in tracks.items():
                    error = np.linalg.norm(uv - track[:, :2], axis=-1)
                    values = np.stack([track[:, 3], error, oracle])
                    for group, mask in masks.items():
                        pools[group, name + "." + key].append(values[:, mask])
    scores: Row = {}
    for (group, label), arrays in pools.items():
        scores.setdefault(group, {})[label] = metrics(np.concatenate(arrays, axis=1))
    return dict(
        val=scores,
        selected=None if baseline_only else winner(scores["all"]),
        config_sha256=hashes,
        teacher_sha256=TEACHER,
        seed_sha256=SEED_SHA,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    result = score(
        VideoInputs(args.data), args.seed, args.output, baseline_only=args.baseline_only
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    save_json_atomic(
        result, args.output / ("baseline.json" if args.baseline_only else "scores.json")
    )
