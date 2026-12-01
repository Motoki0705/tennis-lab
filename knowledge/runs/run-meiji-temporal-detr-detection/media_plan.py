"""Resolve the pinned original videos and stream BGR frames in display order."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from protocol import (
    CAMERAS,
    CLIP_FRAMES,
    EVALUATION_ID,
    EVALUATION_IMAGES,
    EVALUATION_SHA256,
    FPS_DENOMINATOR,
    FPS_NUMERATOR,
    SIZE_WH,
    SOURCE_ID,
    SOURCE_SHA256,
)

from src.tennis_scene.evaluation.player_pose.bundle import load_manifest, pinned_file
from src.tennis_scene.evaluation.player_pose.scoring import FrameKey
from src.utils.io import write_json_atomic
from src.utils.video.reader import OpenCVVideoFrameReader


@dataclass(frozen=True)
class MediaSeries:
    clip_id: str
    camera_id: str
    path: Path
    media_pin: Mapping[str, Any]
    frame_count: int
    size_wh: tuple[int, int]
    score_frames: tuple[int, ...]

    def key(self, source_frame: int) -> FrameKey:
        return FrameKey(self.clip_id, self.camera_id, source_frame)

    def inputs(self, stride: int) -> range | tuple[int, ...]:
        if stride == 1:
            return range(self.frame_count)
        if stride == 2:
            return self.score_frames
        raise ValueError(f"Unsupported comparison stride: {stride}")


def _validate_clip(
    clip: dict[str, Any], source: dict[str, Any], clip_json: dict[str, Any]
) -> None:
    meta = {
        "clip_id": clip["clip_id"],
        "num_frames": clip["source_frames"],
        "width": SIZE_WH[0],
        "height": SIZE_WH[1],
        "fps": FPS_NUMERATOR / FPS_DENOMINATOR,
        "camera_ids": list(CAMERAS),
    }
    cameras = clip["source_videos"]
    if (
        (clip["width"], clip["height"], clip["fps"], clip["camera_ids"])
        != (SIZE_WH[0], SIZE_WH[1], meta["fps"], meta["camera_ids"])
        or source["cameras"] != cameras
        or source["frames"] != meta["num_frames"]
        or source["fps"] != meta["fps"]
        or any(clip_json.get(key) != value for key, value in meta.items())
        or [row["camera_id"] for row in cameras] != list(CAMERAS)
        or any(
            row["fps"] != meta["fps"]
            or row["num_frames"] != meta["num_frames"]
            or row["path"]
            != f"videos/{clip['clip_id'].replace('/', '/clips/', 1)}/media/{row['camera_id']}.mp4"
            for row in cameras
        )
        or clip_json["video_paths"] != [f"media/{camera}.mp4" for camera in CAMERAS]
    ):
        raise ValueError(
            f"Source media metadata differ from the cohort for {clip['clip_id']}"
        )


def open_series(cohort: Path, source_root: Path) -> tuple[MediaSeries, ...]:
    manifest = load_manifest(cohort, expected_sha256=EVALUATION_SHA256)
    source = json.loads(
        pinned_file(
            source_root, {"path": "manifest.json", "sha256": SOURCE_SHA256}
        ).read_bytes()
    )
    expected_clips = {
        f"video_000/clip_{clip}": count for clip, count in CLIP_FRAMES.items()
    }
    if (
        manifest["benchmark_id"] != EVALUATION_ID
        or source["benchmark_id"] != SOURCE_ID
        or manifest["source_benchmark"]
        != {"benchmark_id": SOURCE_ID, "manifest_sha256": SOURCE_SHA256}
        or {clip["clip_id"]: clip["source_frames"] for clip in manifest["clips"]}
        != expected_clips
        or len(manifest["clips"]) != len(expected_clips)
    ):
        raise ValueError("Unexpected source benchmark or clip cohort")
    source_by_clip = {row["clip_id"]: row for row in source["clips"]}
    series = []
    for clip in sorted(manifest["clips"], key=lambda row: row["clip_id"]):
        clip_id, frame_count = clip["clip_id"], clip["source_frames"]
        ref = source_by_clip[clip_id]
        clip_json = json.loads(pinned_file(source_root, ref["clip_json"]).read_bytes())
        _validate_clip(clip, ref, clip_json)
        frames = tuple(clip["evaluation_frames"])
        if (
            not frames
            or frames[0] != 0
            or frames[-1] != frame_count - 1
            or any(type(frame) is not int for frame in frames)
            or any(b - a not in (1, 2) for a, b in pairwise(frames))
        ):
            raise ValueError(f"The published scoring schedule changed for {clip_id}")
        series.extend(
            MediaSeries(
                clip_id,
                row["camera_id"],
                pinned_file(source_root, row),
                row,
                frame_count,
                SIZE_WH,
                frames,
            )
            for row in clip["source_videos"]
        )
    if sum(len(item.score_frames) for item in series) != EVALUATION_IMAGES:
        raise ValueError("Unexpected image count in the pinned evaluation cohort")
    return tuple(series)


def media_plan(series: Sequence[MediaSeries], stride: int) -> dict[str, Any]:
    return {
        "schema": "meiji_temporal_detection_input_v1",
        "evaluation": {"id": EVALUATION_ID, "manifest_sha256": EVALUATION_SHA256},
        "source": {"id": SOURCE_ID, "manifest_sha256": SOURCE_SHA256},
        "nominal_stride": stride,
        "nominal_input_fps": [FPS_NUMERATOR, FPS_DENOMINATOR * stride],
        "images": sum(len(item.inputs(stride)) for item in series),
        "series": [
            {
                "clip_id": item.clip_id,
                "camera_id": item.camera_id,
                "media": dict(item.media_pin),
                "size_wh": list(item.size_wh),
                "requested_source_frames": list(item.inputs(stride)),
                "scoring_source_frames": list(item.score_frames),
                "physical_prefix_frames": 0,
            }
            for item in series
        ],
    }


def decode_frames(
    series: MediaSeries,
    indices: Sequence[int],
) -> Iterator[tuple[int, NDArray[np.uint8]]]:
    """Decode once from frame zero through the last requested display index."""
    if (
        not len(indices)
        or indices[0] < 0
        or indices[-1] >= series.frame_count
        or any(b <= a for a, b in pairwise(indices))
    ):
        raise ValueError(
            f"Invalid ordered frame range for {series.clip_id}/{series.camera_id}"
        )
    target = iter(indices)
    wanted = next(target)
    width, height = series.size_wh
    for index, packet in enumerate(
        OpenCVVideoFrameReader(series.path, max_frames=indices[-1] + 1)
    ):
        if (
            packet.index != index
            or packet.original_size != series.size_wh
            or (
                packet.frame.shape != (height, width, 3)
                or packet.frame.dtype != np.uint8
            )
        ):
            raise ValueError(
                f"Unexpected decoded frame identity at {series.key(index)}"
            )
        if index == wanted:
            yield index, packet.frame
            following = next(target, None)
            if following is None:
                return
            wanted = following
    raise ValueError(f"Video ended before requested frame {series.key(wanted)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--stride", type=int, choices=(1, 2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json_atomic(
        args.output, media_plan(open_series(args.cohort, args.source), args.stride)
    )


if __name__ == "__main__":
    main()
