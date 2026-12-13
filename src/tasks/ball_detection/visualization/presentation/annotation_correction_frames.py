"""Explicit, verified video or dataset-store RGB sources for presentation."""

from __future__ import annotations

from collections.abc import Callable, Generator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from src.tasks.base.annotation.media import decode_range, probe_video
from src.utils.checksum import dual_sha256

from .annotation_correction_inputs import AnnotationComparison

RGBDecoder = Callable[[int, int], Generator[NDArray[np.uint8], None, None]]


@dataclass(frozen=True)
class FrameInput:
    rate: Fraction
    metadata: dict[str, Any]
    decode: RGBDecoder


def open_frame_input(
    clip: AnnotationComparison,
    *,
    source: Literal["dataset", "video"],
    video: Path | None,
) -> FrameInput:
    meta = clip.metadata
    camera = clip.clip
    rate = camera.fps
    pts = tuple(row.pts for row in camera.rows)
    if meta.media_sha256 != clip.cache.identity.video_sha256:
        raise ValueError("Candidate media SHA-256 mismatch")
    if any(
        (b - a) * camera.time_base != 1 / rate
        for a, b in zip(pts, pts[1:], strict=False)
    ):
        raise ValueError(
            "Native-FPS presentation requires constant source frame durations"
        )
    if source == "video" and video is not None:
        if not video.is_file():
            raise FileNotFoundError(video)
        digest = dual_sha256(video)
        if digest != meta.media_sha256:
            raise ValueError("Video SHA-256 mismatch")
        timeline = probe_video(video)
        if (
            (timeline.width, timeline.height) != meta.native_size
            or timeline.rate != rate
            or timeline.time_base != camera.time_base
            or timeline.pts != pts
            or any(
                duration * timeline.time_base != 1 / rate
                for duration in timeline.durations
            )
        ):
            raise ValueError("Video size, FPS or PTS/duration differs from Web")

        def video_frames(
            start: int, stop: int
        ) -> Generator[NDArray[np.uint8], None, None]:
            decoder = decode_range(video, timeline, start, stop)
            try:
                for frame in decoder:
                    yield frame.to_ndarray(format="rgb24")
            finally:
                decoder.close()

        return FrameInput(
            rate,
            dict(
                source=source,
                path=str(video),
                sha256=digest,
                saved_resolution=list(meta.native_size),
            ),
            video_frames,
        )
    if source != "dataset" or video is not None:
        raise ValueError(
            "Select dataset alone or video with the explicit original path"
        )
    dataset = clip.dataset
    path = dataset.root / meta.shard
    sha = dual_sha256(path)
    if sha != dataset.file_digest(meta.shard):
        raise ValueError("Web JPEG shard SHA-256 mismatch")

    def images(start: int, stop: int) -> Generator[NDArray[np.uint8], None, None]:
        if not 0 <= start < stop <= len(camera):
            raise ValueError("Invalid Web frame interval")
        for index in range(start, stop):
            yield cv2.cvtColor(camera[index].image.read_bgr(), cv2.COLOR_BGR2RGB)

    return FrameInput(
        rate,
        dict(
            source=source,
            dataset_dir=str(dataset.root),
            dataset_digest=dataset.digest,
            media_sha256=meta.media_sha256,
            saved_resolution=list(meta.image_size),
            source_resolution=list(meta.native_size),
            coordinate_scale=[
                a / b for a, b in zip(meta.image_size, meta.native_size, strict=True)
            ],
            index=dict(
                path=str(dataset.root / meta.image_index),
                sha256=dataset.file_digest(meta.image_index),
            ),
            image_payload=dict(path=str(path), sha256=sha, bytes=path.stat().st_size),
        ),
        images,
    )
