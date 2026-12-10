"""Encode preview MP4s from the already sampled RGB arrays and their timestamps."""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Iterator
from dataclasses import replace
from fractions import Fraction
from io import BytesIO
from itertools import pairwise
from pathlib import Path

import av
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from src.tasks.event_vlm.camera_layout import (
    VideoLayout,
    compose_multiview_frame,
    composed_frame_size,
    video_item_count,
)
from src.tasks.event_vlm.vlm_inputs import VideoFrames

_TRANSPARENT = (255, 0, 255)


def _camera_label(camera_id: str, size: tuple[int, int]) -> NDArray[np.uint8]:
    image = Image.new("RGB", size, _TRANSPARENT)
    draw = ImageDraw.Draw(image)
    inset = max(2, size[1] // 60)
    font = ImageFont.load_default(size=max(12, size[1] // 10))
    x, y = 2 * inset, 2 * inset
    _, _, right, bottom = draw.textbbox((x, y), camera_id, font=font, anchor="lt")
    draw.rectangle((inset, inset, right + inset, bottom + inset), fill="black")
    draw.text((x, y), camera_id, font=font, anchor="lt", fill="white")
    label: NDArray[np.uint8] = np.asarray(image)
    return label


def labeled_previews(
    videos: tuple[VideoFrames, ...], camera_ids: tuple[str, ...], layout: VideoLayout
) -> Iterator[VideoFrames]:
    """Compose labels in model tile order and apply them to preview copies."""
    if len(videos) != video_item_count(len(camera_ids), layout):
        raise ValueError("Video items do not match the preview's camera layout")
    columns, rows = composed_frame_size((1, 1), layout)
    _, height, width, _ = videos[0].frames.shape
    size = width // columns, height // rows
    layers = compose_multiview_frame(
        [_camera_label(camera_id, size) for camera_id in camera_ids], layout
    )
    for video, layer in zip(videos, layers, strict=True):
        if video.frames.shape[1:] != layer.shape:
            raise ValueError("Preview tiles do not match the model video's dimensions")
        visible = np.any(layer != _TRANSPARENT, axis=-1)
        pixels = video.frames.copy()
        pixels[:, visible] = layer[visible]
        yield replace(video, frames=pixels)


def encode_preview(video: VideoFrames) -> bytes:
    output = BytesIO()
    # Use the source timestamps, including nonuniform sampling. Use the same
    # last-frame duration as the previous sample interval.
    tick = Fraction(1, 90000)
    positions = [
        round((index - video.indices[0]) / video.fps / float(tick))
        for index in video.indices
    ]
    intervals = [b - a for a, b in pairwise(positions)]
    frame_ticks = intervals[-1] if intervals else round(1 / video.fps / float(tick))
    durations = [*intervals, frame_ticks]
    rate = Fraction(90000, max(1, frame_ticks))
    _, height, width, _ = video.frames.shape
    with av.open(output, mode="w", format="mp4") as container:
        stream = container.add_stream(
            "libx264", rate=rate, options={"preset": "ultrafast", "bf": "0"}
        )
        stream.width, stream.height = width, height
        stream.pix_fmt = "yuv420p" if width % 2 == height % 2 == 0 else "yuv444p"
        stream.time_base = tick
        stream.codec_context.time_base = tick
        duration_by_pts = dict(zip(positions, durations, strict=True))
        for pts, rgb in zip(positions, video.frames, strict=True):
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = pts, tick
            for packet in stream.encode(frame):
                packet.duration = duration_by_pts[packet.pts]
                container.mux(packet)
        for packet in stream.encode():
            packet.duration = duration_by_pts[packet.pts]
            container.mux(packet)
    return output.getvalue()


def store_previews(
    root: Path,
    videos: tuple[VideoFrames, ...],
    camera_ids: tuple[str, ...],
    layout: VideoLayout,
) -> list[str]:
    names = []
    for video in labeled_previews(videos, camera_ids, layout):
        media = encode_preview(video)
        filename = hashlib.sha256(media).hexdigest() + ".mp4"
        path = root / filename
        if not path.is_file():
            with tempfile.NamedTemporaryFile(
                dir=root, suffix=".part", delete=False
            ) as handle:
                temporary = Path(handle.name)
                try:
                    handle.write(media)
                    handle.close()
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
        names.append(filename)
    return names
