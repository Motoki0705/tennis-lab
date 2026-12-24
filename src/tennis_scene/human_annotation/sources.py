"""Random-access preview frames for Human Annotation.

Long match videos cannot be decoded eagerly, so previews are served by
:class:`PreviewSource`: a smart-seek reader (sequential ``grab()`` for small
forward jumps, absolute seek otherwise) that downscales each decoded frame to
tile size and keeps a per-source LRU cache so scrubbing back and forth over
the same region reuses previously decoded previews. After a seek the frames
before the requested one are kept too, so that steps back are ready as well.
The cache holds JPEG images, which take a tenth of the memory of the pixels.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path
from types import TracebackType

import cv2
import numpy as np
from numpy.typing import NDArray

from src.utils.video import (
    RandomAccessVideoReader,
    VideoInfo,
    VideoReadError,
    probe_video_info,
)

# Frames kept before the requested one after a seek. Every seek decodes from the
# last key frame, so walking back pays for that once in this many frames.
READ_BEHIND = 12


class PreviewSource:
    """Cached, downscaled random access to one source video.

    Thread safety: all public methods are serialized by an internal lock, so
    one instance may be used from a worker thread while others run in
    parallel.

    Args:
        video_path: Source video file.
        tile_width: Width in pixels of decoded preview frames (height keeps
            the source aspect ratio). Sources narrower than this are kept at
            native size.
        cache_frames: Maximum number of preview frames kept in the LRU cache.
        seek_grab_threshold: Forwarded to :class:`RandomAccessVideoReader`.
    """

    def __init__(
        self,
        video_path: str | Path,
        *,
        tile_width: int = 640,
        cache_frames: int = 96,
        seek_grab_threshold: int = 24,
    ) -> None:
        if tile_width <= 0:
            raise ValueError(f"tile_width must be positive, got {tile_width}")
        if cache_frames <= 0:
            raise ValueError(f"cache_frames must be positive, got {cache_frames}")
        self.video_path = Path(video_path)
        self.info: VideoInfo = probe_video_info(self.video_path)
        self.tile_width = min(tile_width, self.info.width)
        self.cache_frames = cache_frames
        self._reader = RandomAccessVideoReader(
            self.video_path, seek_grab_threshold=seek_grab_threshold
        )
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._next_index = 0
        self._lock = threading.Lock()

    def get_jpeg(self, frame_index: int) -> bytes:
        """Return the downscaled preview frame at ``frame_index`` as a JPEG."""
        if not 0 <= frame_index < self.info.frame_count:
            raise ValueError(
                f"frame_index {frame_index} out of range "
                f"[0, {self.info.frame_count}) for {self.video_path}"
            )
        with self._lock:
            if frame_index not in self._cache:
                ahead = frame_index - self._next_index
                reads_on = 0 <= ahead <= self._reader.seek_grab_threshold
                behind = 0 if reads_on else min(READ_BEHIND, self.cache_frames - 1)
                for index in range(max(0, frame_index - behind), frame_index + 1):
                    if index not in self._cache:
                        self._cache[index] = self._encode(self._reader.read(index))
                        self._next_index = index + 1
            self._cache.move_to_end(frame_index)
            while len(self._cache) > self.cache_frames:
                self._cache.popitem(last=False)
            return self._cache[frame_index]

    def _encode(self, frame_bgr: NDArray[np.uint8]) -> bytes:
        height, width = frame_bgr.shape[:2]
        if width > self.tile_width:
            size = self.tile_width, max(1, round(height * self.tile_width / width))
            frame_bgr = np.asarray(
                cv2.resize(frame_bgr, size, interpolation=cv2.INTER_AREA), np.uint8
            )
        encoded, jpeg = cv2.imencode(".jpg", frame_bgr)
        if not encoded:
            raise VideoReadError(f"Failed to encode a frame of {self.video_path}")
        return jpeg.tobytes()

    def close(self) -> None:
        with self._lock:
            self._reader.close()
            self._cache.clear()

    def __enter__(self) -> PreviewSource:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


__all__ = ["PreviewSource"]
