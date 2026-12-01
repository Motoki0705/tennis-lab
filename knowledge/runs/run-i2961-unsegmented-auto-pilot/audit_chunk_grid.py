"""Audit historical chunk boundaries and their overlap with the saved pilot."""

from __future__ import annotations

import argparse
from itertools import pairwise
from pathlib import Path

from src.tennis_scene.clip_studio.timeline import ExportFrameGrid, source_frame_index
from src.utils.checksum import dual_sha256
from src.utils.io import load_json, write_json_atomic

CHUNK_DATASET_PIN = "e62bd41886593c92ca03597396985a9dbda4a8da6d345954eb86493a5a2f6948"
REFERENCE_PIN = "72edbb7d12e4dd248447f16d2970a5c97ca0c3acc0e5f8f4cc10af2d21cfec06"
WINDOWS_PIN = "6bba6df0ee99ab7952b1f3fda9ed3c00b53d480b98eb1f4b8f001f1db572a7da"


def clip_manifests(root):
    paths = sorted(root.glob("videos/video_000/clips/*/clip.json"))
    return [(load_json(path), dual_sha256(path)) for path in paths]


def covers(row, time):
    return row["global_start_sec"] <= time < row["global_end_sec"]


def contains_raw_frame(window, camera_id, frame, source_fps, offset):
    camera = next(camera for camera in window["cameras"] if camera["camera_id"] == camera_id)
    if (camera["source_fps"], camera["offset_sec"]) != (source_fps, offset):
        raise ValueError("Old pilot window and chunk disagree on source timing")
    start, last = camera["source_frame_start"], camera["source_frame_end"]
    if not start <= frame <= last:
        return False
    return any(
        source_frame_index(
            window["global_start_sec"] + index / window["fps"],
            offset_sec=offset, fps=source_fps, frame_count=last + 1,
        ) == frame
        for index in range(window["num_frames"])
    )


def audit(args):
    for path, pin in (
        (args.chunks / "dataset.json", CHUNK_DATASET_PIN),
        (args.reference, REFERENCE_PIN),
        (args.windows, WINDOWS_PIN),
    ):
        if dual_sha256(path) != pin:
            raise ValueError(f"Historical checksum mismatch: {path.name}")
    chunks = clip_manifests(args.chunks)
    window_media = clip_manifests(args.window_media)
    windows = load_json(args.windows)["windows"]
    if len(chunks) != 5 or len(window_media) != len(windows) or len(windows) != 9:
        raise ValueError("Expected the recorded five chunks and nine windows")
    for (manifest, _), window in zip(window_media, windows, strict=True):
        if any(manifest[f"global_{name}"] != window[name] for name in ("start_sec", "end_sec")):
            raise ValueError("Historical window media do not match the pilot report")
    start = chunks[0][0]["global_start_sec"]
    end = chunks[-1][0]["global_end_sec"]
    fps = chunks[0][0]["fps"]
    grid = ExportFrameGrid(start, fps)
    oracle = [
        row for row in load_json(args.reference)["clips"]
        if start <= row["global_start_sec"] < row["global_end_sec"] <= end
    ]
    missed, overlaps, revised = [], [], []
    for (previous, _), (following, _) in pairwise(chunks):
        boundary = previous["global_end_sec"]
        if following["global_start_sec"] != boundary:
            raise ValueError("Expected contiguous historical time ranges")
        frame = grid.frame(boundary)
        for before, after in zip(previous["cameras"], following["cameras"], strict=True):
            camera, offset, source_fps = (
                before["camera_id"], before["offset_sec"], before["source_fps"]
            )
            if (after["camera_id"], after["offset_sec"], after["source_fps"]) != (camera, offset, source_fps):
                raise ValueError("Source camera changed across historical chunks")
            last, first = before["source_frame_end"], after["source_frame_start"]
            if first <= last:
                overlaps.append({"camera": camera, "cut_sec": boundary, "frames": list(range(first, last + 1))})
            for missing in range(last + 1, first):
                time = missing / source_fps - offset
                missed.append({
                    "camera": camera, "cut_sec": boundary, "source_frame": missing,
                    "global_sec": time,
                    "windows": [row["clip_id"] for row, _ in window_media if covers(row, time)],
                    "oracle_clips": [row["clip_id"] for row in oracle if covers(row, time)],
                    "stage2_exported_in": [
                        window["clip_id"] for window, _ in window_media
                        if contains_raw_frame(window, camera, missing, source_fps, offset)
                    ],
                })
            revised.append({
                "camera": camera, "cut_sec": boundary, "output_frame": frame,
                "before": grid.source_frame(frame - 1, offset, source_fps),
                "after": grid.source_frame(frame, offset, source_fps),
            })
    if any(row["after"] != row["before"] + 1 for row in revised):
        raise ValueError("The shared grid does not preserve an adjacent source pair")
    result = {
        "chunk_manifests": {row["clip_id"]: pin for row, pin in chunks},
        "window_manifests": {row["clip_id"]: pin for row, pin in window_media},
        "oracle_clips": len(oracle),
        "legacy_total_frames": sum(row["num_frames"] for row, _ in chunks),
        "revised_total_frames": grid.frame(end),
        "missed_legacy_source_frames": missed,
        "overlapping_legacy_source_frames": overlaps,
        "revised_boundaries": revised,
    }
    write_json_atomic(args.output, result)
    print(f"Historical misses {len(missed)}, overlaps {len(overlaps)}, revised joins checked {len(revised)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chunks", "reference", "windows", "window-media", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
