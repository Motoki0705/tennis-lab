"""Encode preview MP4s from the already sampled RGB arrays and their timestamps."""

from __future__ import annotations

import hashlib
import tempfile
from fractions import Fraction
from io import BytesIO
from itertools import pairwise
from pathlib import Path

import av

from src.tasks.event_vlm.vlm_inputs import VideoFrames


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


def store_previews(root: Path, videos: tuple[VideoFrames, ...]) -> list[str]:
    names = []
    for video in videos:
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
