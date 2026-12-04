"""In-memory observations for one clip and camera of a sequential detector."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, NamedTuple, Protocol

import numpy as np
from numpy.typing import NDArray


class SeriesKey(NamedTuple):
    clip_id: str
    camera_id: str


@dataclass(frozen=True)
class RawRows:
    """Valid decoder queries before lifecycle or score filtering."""

    boxes_xyxy: NDArray[np.float32]
    scores: NDArray[np.float32]
    query_kind: NDArray[np.uint8]  # 0 detection, 1 tracking


@dataclass(frozen=True)
class TrackRows:
    """Native tracker observations with identities local to the series."""

    boxes_xyxy: NDArray[np.float32]
    scores: NDArray[np.float32]
    track_ids: NDArray[np.int64]
    origin: NDArray[np.uint8]  # 0 current decoder, 1 held/predicted, 2 unknown
    raw_index: NDArray[np.int64]  # compact RawRows index, or -1


@dataclass(frozen=True)
class StepOutput:
    source_frame: int
    last_consumed_frame: int
    raw: RawRows
    tracks: TrackRows


class SequentialDetector(Protocol):
    model_id: str
    backend: str
    lookahead_frames: int

    def reset(self, series: SeriesKey) -> None: ...

    def step(self, frame_bgr: np.ndarray, source_frame: int) -> list[StepOutput]: ...

    def flush(self) -> list[StepOutput]: ...

    def describe(self) -> dict[str, Any]: ...


def _check_frame_index(name: str, index: int) -> None:
    if (
        isinstance(index, (bool, np.bool_))
        or not isinstance(index, (int, np.integer))
        or index < 0
    ):
        raise ValueError(f"{name} must be a nonnegative source frame index")


def _check_rows(
    name: str,
    boxes: NDArray[np.float32],
    scores: NDArray[np.float32],
    image_hw: tuple[int, int],
) -> int:
    if scores.ndim != 1 or scores.dtype != np.float32 or boxes.dtype != np.float32:
        raise ValueError(f"{name} boxes and 1-D scores must be float32")
    count = int(scores.size)
    if boxes.shape != (count, 4) or not np.isfinite(boxes).all():
        raise ValueError(f"{name} boxes must have shape (N, 4) and be finite")
    if not np.isfinite(scores).all() or np.any((scores < 0.0) | (scores > 1.0)):
        raise ValueError(f"{name} scores must be finite probabilities in [0, 1]")

    height, width = image_hw
    scale = np.array([width, height], dtype=np.float64)
    low, high = boxes[:, :2] / scale, boxes[:, 2:] / scale
    extent, center = high - low, (high + low) / 2
    # Both upstream decoders predict normalized cxcywh. Corners may extend
    # outside the image and the native export preserves them for IoU scoring.
    tolerance = 1e-6
    if (
        np.any(extent <= 0)
        or np.any(extent > 1 + tolerance)
        or np.any(center < -tolerance)
        or np.any(center > 1 + tolerance)
    ):
        raise ValueError(f"{name} boxes are outside the native-pixel cxcywh range")
    return count


def validate_step_output(output: StepOutput, image_hw: tuple[int, int]) -> None:
    """Reject malformed frame, decoder and tracker rows without changing them."""
    if min(image_hw) <= 0:
        raise ValueError("image height and width must be positive")
    _check_frame_index("source_frame", output.source_frame)
    _check_frame_index("last_consumed_frame", output.last_consumed_frame)
    if output.last_consumed_frame < output.source_frame:
        raise ValueError("the reported source frame has not been consumed")

    raw, tracks = output.raw, output.tracks
    raw_count = _check_rows("raw", raw.boxes_xyxy, raw.scores, image_hw)
    if (
        raw.query_kind.shape != (raw_count,)
        or raw.query_kind.dtype != np.uint8
        or np.any(raw.query_kind > 1)
    ):
        raise ValueError("raw query_kind must be uint8 with one valid kind per row")

    track_count = _check_rows("track", tracks.boxes_xyxy, tracks.scores, image_hw)
    if (
        tracks.track_ids.shape != (track_count,)
        or tracks.track_ids.dtype != np.int64
        or np.any(tracks.track_ids < 0)
        or len(np.unique(tracks.track_ids)) != track_count
    ):
        raise ValueError("track_ids must be unique nonnegative int64 IDs")
    if (
        tracks.origin.shape != (track_count,)
        or tracks.origin.dtype != np.uint8
        or np.any(tracks.origin > 2)
    ):
        raise ValueError("track origin must be uint8 with one valid origin per row")
    if (
        tracks.raw_index.shape != (track_count,)
        or tracks.raw_index.dtype != np.int64
        or np.any((tracks.raw_index < -1) | (tracks.raw_index >= raw_count))
    ):
        raise ValueError("track raw_index must be int64 and reference a raw row or -1")
    if np.any((tracks.raw_index >= 0) & (tracks.origin != 0)):
        raise ValueError(
            "a track referencing a raw row must have current-decoder origin"
        )


class OnlineDetector:
    """Shared ordered B=1 entry point for online models with no buffered output."""

    lookahead_frames = 0

    def __init__(self, model_id: str, backend: str, input_fps: float) -> None:
        if not isfinite(input_fps) or input_fps <= 0:
            raise ValueError("input_fps must be positive and finite")
        self.model_id = model_id
        self.backend = backend
        self.input_fps = float(input_fps)
        self._series: SeriesKey | None = None
        self._last_frame = -1
        self._image_hw: tuple[int, int] | None = None

    def reset(self, series: SeriesKey) -> None:
        if not isinstance(series, SeriesKey) or not all(
            isinstance(key, str) and key for key in series
        ):
            raise ValueError("reset requires a nonempty clip and camera key")
        self._series = None
        self._reset_state()
        self._last_frame = -1
        self._image_hw = None
        self._series = series

    def step(self, frame_bgr: np.ndarray, source_frame: int) -> list[StepOutput]:
        if self._series is None:
            raise RuntimeError("reset the detector before stepping a series")
        _check_frame_index("source_frame", source_frame)
        if source_frame <= self._last_frame:
            raise ValueError(
                "source frames must be strictly increasing within a series"
            )
        if (
            frame_bgr.dtype != np.uint8
            or frame_bgr.ndim != 3
            or frame_bgr.shape[2] != 3
        ):
            raise ValueError("expected an H×W×3 uint8 BGR frame")
        image_hw = (frame_bgr.shape[0], frame_bgr.shape[1])
        if min(image_hw) <= 0 or (
            self._image_hw is not None and image_hw != self._image_hw
        ):
            raise ValueError(
                "frames in a series must have the same positive dimensions"
            )

        try:
            raw, tracks = self._infer(frame_bgr)
            output = StepOutput(int(source_frame), int(source_frame), raw, tracks)
            validate_step_output(output, image_hw)
        except Exception:
            # A failing model step may already have advanced native state.
            self._series = None
            raise
        self._last_frame = int(source_frame)
        self._image_hw = image_hw
        return [output]

    def flush(self) -> list[StepOutput]:
        return []

    def describe(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "backend": self.backend,
            "input_fps": self.input_fps,
            "lookahead_frames": self.lookahead_frames,
            "warmup_frames": 0,
            "boundary_padding_frames": 0,
            "state_scope": "clip_camera",
        }

    def _reset_state(self) -> None:
        raise NotImplementedError

    def _infer(self, frame_bgr: np.ndarray) -> tuple[RawRows, TrackRows]:
        raise NotImplementedError
