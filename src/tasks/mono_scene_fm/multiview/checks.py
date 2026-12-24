"""Measures of one rig on one clip: court paint, bounce height, gravity, net tape."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import FileRef, json_object
from src.tennis_scene.ball_events.rules import RuleThresholds, detect_ball_events
from src.utils.geometry.triangulation import PinholeCamera

from ..skeleton.tracks import Component
from .lens import Array, LensCamera
from .paint import Paint, court_paint
from .source import CAMERAS, FPS

SAVED = Path("outputs/court_side/evaluate/meiji_clips/i932-detector-v1-20260927/stores")
# The rule's own gates on height would hide a wrong ground plane.
OPEN_BOUNCE = RuleThresholds(bounce_max_height_m=1.0, max_below_ground_m=1.0)


def paint_error(cameras: Sequence[LensCamera], paint: Paint, clip: str) -> Array:
    """Signed distance [camera, sample] of the seen stripes from the projected paint."""
    error = []
    for camera, uv, normal, offset in zip(
        cameras, paint.uv, paint.normal, paint.offset[clip], strict=True
    ):
        predicted = camera.project(court_paint()[0])[0]
        error.append(((predicted - uv) * normal).sum(1) - offset)
    return np.stack(error)


def saved_cameras(root: Path, clip: str) -> list[LensCamera] | None:
    """Pinhole cameras fitted to this clip alone by the standard pipeline, if any."""
    directory = root / SAVED / clip
    index = directory / "scene.json"
    if not index.exists():
        return None
    rows = json_object(index.read_bytes(), "scene.json")["artifacts"]
    if "court_calibration" not in rows:
        return None
    ref = FileRef.from_manifest(directory, rows["court_calibration"])
    component = Component(ref.path, ref.read_json())
    calibration = component.payload["calibration"]
    if calibration is None:
        return None
    cameras = []
    for name, view in zip(CAMERAS, calibration["views"], strict=True):
        c = view["camera"]
        if c["camera_id"] != name:
            raise ValueError(f"{clip}: unexpected camera order")
        pinhole = PinholeCamera(
            name,
            *(component.array(c[k]) for k in ("intrinsic", "rotation", "translation")),
        )
        # Its far camera looks from +Y in this frame, as confirmed for every clip.
        turned = pinhole.half_turned(name == "cam2")
        cameras.append(LensCamera(turned, "radial", (0.0, 0.0)))
    return cameras


def bounce_heights(points: Array, valid: np.ndarray) -> list[float]:
    """Ball centre at detected bounces, without a narrow gate on the height itself."""
    events = detect_ball_events(
        np.where(valid[:, None], points, 0).astype(np.float32),
        valid,
        FPS,
        thresholds=OPEN_BOUNCE,
    )
    return [
        float(points[e.frame, 2])
        for e in events
        if e.kind == "bounce" and valid[e.frame]
    ]


def slow_falls(points: Array, valid: np.ndarray, frames: int = 24) -> list[float]:
    """Vertical acceleration (m/s2) in smooth slow flight: a scale that needs no court."""
    t = np.arange(frames) / FPS
    result = []
    i = 0
    while i + frames <= len(points):
        if valid[i : i + frames].all():
            path = points[i : i + frames]
            fitted = np.polyfit(t, path, 2)
            error = path - np.stack([np.polyval(c, t) for c in fitted.T], -1)
            speed = np.linalg.norm(np.diff(path, axis=0), axis=1).mean() * FPS
            # The largest error, so that a contact at the end does not pass.
            if np.linalg.norm(error, axis=1).max() < 0.04 and 2 < speed < 10:
                result.append(float(2 * fitted[0, 2]))
                i += frames
                continue
        i += 1
    return result
