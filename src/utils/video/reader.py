"""OpenCV-backed video frame readers."""

from __future__ import annotations

import os
from collections.abc import Generator
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from src.utils.inference_recording import measured, span
from src.utils.video.types import FramePacket, VideoInfo


class VideoReadError(RuntimeError):
    """The selected media could not be opened or decoded."""

@dataclass(frozen=True)
class OpenCVDecodeIdentity:
    backend: str
    properties: dict[str, float | None]
    options_sha256: dict[str, str]


_DECODE_PROPERTIES = {
    "format": cv2.CAP_PROP_FORMAT,
    "mode": cv2.CAP_PROP_MODE,
    "convert_rgb": cv2.CAP_PROP_CONVERT_RGB,
    "codec_pixel_format": cv2.CAP_PROP_CODEC_PIXEL_FORMAT,
    "orientation_auto": cv2.CAP_PROP_ORIENTATION_AUTO,
    "hw_acceleration": cv2.CAP_PROP_HW_ACCELERATION,
    "hw_device": cv2.CAP_PROP_HW_DEVICE,
    "hw_use_opencl": cv2.CAP_PROP_HW_ACCELERATION_USE_OPENCL,
    "video_stream": cv2.CAP_PROP_VIDEO_STREAM,
    "threads": cv2.CAP_PROP_N_THREADS,
}


def _decode_identity(capture: cv2.VideoCapture) -> OpenCVDecodeIdentity:
    backend = capture.getBackendName()
    properties = {name: capture.get(prop) for name, prop in _DECODE_PROPERTIES.items()}
    prefixes: tuple[str, ...] = ("OPENCV_VIDEOIO_",)
    if backend == "FFMPEG":
        prefixes += ("OPENCV_FFMPEG_",)
    elif backend == "GSTREAMER":
        prefixes += ("GST_",)
    # Capture options may contain credentials, so only content digests enter artifacts.
    options = {
        name: sha256(os.fsencode(value)).hexdigest()
        for name, value in os.environ.items()
        if name.startswith(prefixes)
    }
    return OpenCVDecodeIdentity(
        backend=backend,
        properties={name: value if isfinite(value) else None for name, value in properties.items()},
        options_sha256=options,
    )


def probe_video_decoder(video_path: str | Path) -> OpenCVDecodeIdentity:
    """Inspect the selected backend and properties of an opened video."""
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise VideoReadError(f"Failed to open video: {video_path}")
        return _decode_identity(capture)
    finally:
        capture.release()


def _open_frame_capture(video_path: str | Path) -> cv2.VideoCapture:
    with span("video_read", media=str(video_path)):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            raise VideoReadError(f"Failed to open video: {video_path}")
        return cap


def probe_video_info(video_path: str | Path) -> VideoInfo:
    """Read video metadata without decoding all frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise VideoReadError(f"Failed to open video: {video_path}")
    try:
        return VideoInfo(
            fps=float(cap.get(cv2.CAP_PROP_FPS)),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        cap.release()


def read_video_timestamps(
    video_path: Path, *, num_frames: int, size_wh: tuple[int, int],
) -> NDArray[np.float64]:
    """Read presentation times in seconds for a source prefix, relative to frame 0."""
    from itertools import islice

    import av

    if num_frames < 1:
        raise ValueError("A source timestamp prefix requires at least one frame")
    timestamps: list[float] = []
    try:
        with av.open(str(video_path)) as container:
            if not container.streams.video:
                raise VideoReadError(f"No video stream: {video_path}")
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 2
            origin = None
            for frame in islice(container.decode(stream), num_frames):
                if frame.pts is None or frame.time_base is None or (frame.width, frame.height) != size_wh:
                    raise VideoReadError(f"Invalid source frame size or presentation time: {video_path}")
                time = frame.pts * frame.time_base
                if origin is None:
                    origin = time
                seconds = float(time - origin)
                if not isfinite(seconds) or (timestamps and seconds <= timestamps[-1]):
                    raise VideoReadError(f"Source presentation times must strictly increase: {video_path}")
                timestamps.append(seconds)
    except av.FFmpegError as error:
        raise VideoReadError(f"Failed to read presentation timestamps: {video_path}") from error
    if len(timestamps) != num_frames:
        raise VideoReadError(f"PTS did not cover all {num_frames} source frames: {video_path}")
    return np.asarray(timestamps, dtype=np.float64)


@measured("decode")
def read_video_frame(
    video_path: str | Path, frame_index: int
) -> FramePacket[NDArray[np.uint8]]:
    """Read one decoded BGR frame by source frame index."""
    if frame_index < 0:
        raise ValueError(f"frame_index must be non-negative, got {frame_index}")

    cap = _open_frame_capture(video_path)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame_bgr = cap.read()
        if not ok:
            raise VideoReadError(f"Failed to read frame {frame_index} from {video_path}")
        frame_bgr = cast(NDArray[np.uint8], np.asarray(frame_bgr, dtype=np.uint8))
        original_size = (int(frame_bgr.shape[1]), int(frame_bgr.shape[0]))
        return FramePacket(
            index=frame_index,
            frame=frame_bgr,
            original_size=original_size,
        )
    finally:
        cap.release()


class OpenCVVideoFrameReader:
    """Stream decoded BGR frames from a video file."""

    def __init__(
        self,
        video_path: str | Path,
        *,
        max_frames: int | None = None,
        expected_decoder: OpenCVDecodeIdentity | None = None,
    ) -> None:
        self.video_path = Path(video_path)
        self.max_frames = max_frames
        self.expected_decoder = expected_decoder

    def __iter__(self) -> Generator[FramePacket[NDArray[np.uint8]], None, None]:
        cap = _open_frame_capture(self.video_path)
        try:
            if self.expected_decoder is not None and _decode_identity(cap) != self.expected_decoder:
                raise ValueError(f"Video decoder changed after planning: {self.video_path}")
            frame_index = 0
            while self.max_frames is None or frame_index < self.max_frames:
                with span("decode", frame_index=frame_index):
                    ok, frame_bgr = cap.read()
                if not ok:
                    break
                frame_bgr = cast(
                    NDArray[np.uint8], np.asarray(frame_bgr, dtype=np.uint8)
                )
                original_size = (int(frame_bgr.shape[1]), int(frame_bgr.shape[0]))
                yield FramePacket(
                    index=frame_index,
                    frame=frame_bgr,
                    original_size=original_size,
                )
                frame_index += 1
        finally:
            cap.release()


class RandomAccessVideoReader:
    """Random-access BGR frame reader with a grab-ahead seek shortcut.

    Keeps one ``cv2.VideoCapture`` open across calls. Small forward jumps are
    served by ``grab()`` (cheap sequential decode); backward jumps and large
    forward jumps fall back to an absolute seek. This makes both scrubbing and
    monotonically increasing access patterns efficient on long videos.

    Args:
        video_path: Source video file.
        seek_grab_threshold: Maximum forward distance (in frames) bridged by
            sequential ``grab()`` calls before an absolute seek is used.
    """

    def __init__(
        self, video_path: str | Path, *, seek_grab_threshold: int = 24
    ) -> None:
        if seek_grab_threshold < 0:
            raise ValueError(
                f"seek_grab_threshold must be non-negative, got {seek_grab_threshold}"
            )
        self.video_path = Path(video_path)
        self.seek_grab_threshold = seek_grab_threshold
        self._cap: cv2.VideoCapture | None = None
        self._next_index = 0

    @measured("decode")
    def read(self, frame_index: int) -> NDArray[np.uint8]:
        """Decode and return the BGR frame at ``frame_index``."""
        if frame_index < 0:
            raise ValueError(f"frame_index must be non-negative, got {frame_index}")
        if self._cap is None:
            cap = _open_frame_capture(self.video_path)
            self._cap = cap
            self._next_index = 0
        cap = self._cap

        distance = frame_index - self._next_index
        if 0 < distance <= self.seek_grab_threshold:
            for skipped in range(distance):
                if not cap.grab():
                    raise VideoReadError(
                        f"Failed to grab frame {self._next_index + skipped} "
                        f"from {self.video_path}"
                    )
        elif distance != 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

        ok, frame_bgr = cap.read()
        if not ok:
            raise VideoReadError(
                f"Failed to read frame {frame_index} from {self.video_path}"
            )
        self._next_index = frame_index + 1
        return np.asarray(frame_bgr, dtype=np.uint8)

    def close(self) -> None:
        """Release the underlying capture (idempotent)."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> RandomAccessVideoReader:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def iter_video_rgb(
    video_path: str | Path,
    *,
    max_frames: int | None = None,
    scale: float = 1.0,
) -> Generator[NDArray[np.uint8], None, None]:
    """Yield RGB uint8 frames, using INTER_AREA when rescaling."""
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")

    with closing(OpenCVVideoFrameReader(video_path, max_frames=max_frames).__iter__()) as packets:
        for packet in packets:
            frame_bgr = packet.frame
            if scale != 1.0:
                frame_bgr = np.asarray(
                    cv2.resize(
                        frame_bgr,
                        None,
                        fx=scale,
                        fy=scale,
                        interpolation=cv2.INTER_AREA,
                    ),
                    dtype=np.uint8,
                )
            yield frame_bgr[..., ::-1]


def read_video_rgb(
    video_path: str | Path,
    *,
    max_frames: int | None = None,
    scale: float = 1.0,
) -> NDArray[np.uint8]:
    """Decode up to max_frames into a contiguous RGB uint8 (N, H, W, 3) array."""
    frames = list(iter_video_rgb(video_path, max_frames=max_frames, scale=scale))
    if not frames:
        raise VideoReadError(f"No frames decoded from {video_path}")
    return np.ascontiguousarray(np.stack(frames, axis=0))
