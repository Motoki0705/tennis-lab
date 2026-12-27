"""Video and camera contract, independent of scene targets."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
from numpy.typing import NDArray

from src.utils.geometry.triangulation import PinholeCamera

CAMERAS = ("cam0", "cam1", "cam2", "cam3")
SOURCE_SIZE = (1920, 1080)
IMAGE_SIZE = (768, 448)
TIME_BASE = 60_000
STEP = 1001
SCALE = np.divide(IMAGE_SIZE, SOURCE_SIZE)
Arrays = dict[str, NDArray[Any]]


def resize_rgb(rgb: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Resize a single RGB image, retaining OpenCV's half-pixel convention."""
    if rgb.shape != (*SOURCE_SIZE[::-1], 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected RGB uint8 [1080,1920,3]")
    return np.asarray(cv2.resize(rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA))


def resize_pixels(uv: NDArray[np.floating]) -> NDArray[np.float64]:
    return (np.asarray(uv, np.float64) + 0.5) * SCALE - 0.5


def court_rotation(half_turn: bool) -> NDArray[np.float32]:
    return np.diag(np.array([-1, -1, 1] if half_turn else [1, 1, 1], np.float32))


def calibration(camera: PinholeCamera) -> Arrays:
    side = int(np.sign(camera.center[1]))
    if side != (-1 if CAMERAS.index(camera.camera_id) < 2 else 1):
        raise ValueError(f"{camera.camera_id}: unexpected camera side {side}")
    image_transform = np.diag([*SCALE, 1.0])
    image_transform[:2, 2] = (SCALE - 1) * 0.5
    canonical = camera.half_turned(side > 0)
    return dict(
        K=image_transform @ canonical.intrinsic,
        R=canonical.rotation,
        t=canonical.translation,
        camera_side=np.array(side, np.int8),
        half_turn=np.array(side > 0),
    )


def display_pts(path: Path, count: int) -> NDArray[np.int64]:
    """One MP4 sample per frame. B-frames require presentation ordering."""
    with av.open(str(path)) as container:
        (stream,) = container.streams.video
        if (
            (stream.width, stream.height) != SOURCE_SIZE
            or stream.time_base != Fraction(1, TIME_BASE)
            or stream.frames != count
            or stream.codec.name != "h264"
        ):
            raise ValueError(f"Unexpected video stream: {path}")
        timestamps = []
        for packet in container.demux(stream):
            if packet.size:
                if packet.pts is None:
                    raise ValueError(f"Missing presentation timestamp: {path}")
                timestamps.append(packet.pts)
    if len(timestamps) != count:
        raise ValueError(f"Incomplete PTS: {path}")
    return np.array(sorted(timestamps), np.int64)


def nearest_frames(
    pts: NDArray[np.int64], ticks: NDArray[np.int64]
) -> NDArray[np.int64]:
    right = np.minimum(np.searchsorted(pts, ticks), len(pts) - 1)
    left = np.maximum(right - 1, 0)
    return np.where(ticks - pts[left] <= pts[right] - ticks, left, right)


def timetable(pts: NDArray[np.int64]) -> Arrays:
    if (
        pts.ndim != 1
        or len(pts) == 0
        or pts.dtype != np.int64
        or not np.all(np.diff(pts) == STEP)
    ):
        raise ValueError("Expected int64 display PTS with constant step 1001")
    relative = pts - pts[0]
    ticks: NDArray[np.int64] = np.arange(
        0, relative[-1] + STEP, TIME_BASE // 30, dtype=np.int64
    )
    frame = nearest_frames(relative, ticks)
    k: NDArray[np.int32] = np.arange(len(frame), dtype=np.int32)
    first = k[::2]
    return dict(
        k=k,
        seconds=k / 30,
        frame=frame.astype(np.int32),
        pts=pts[frame],
        num_frames=np.array(len(pts), np.int32),
        patch_center_s=(first + np.minimum(first + 1, len(k) - 1)) / 60,
    )
