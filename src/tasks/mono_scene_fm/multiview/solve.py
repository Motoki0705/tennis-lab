"""One camera set and linear clocks per recording, from ball tracks and court paint."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from src.utils.geometry.triangulation import PinholeCamera, triangulate_multiview

from .lens import Array, LensCamera, LensModel
from .source import CAMERAS, SIZE, Clip

LENSES: tuple[LensModel, ...] = ("fisheye", "radial", "radial")
VIEWS = len(CAMERAS)
BALL_PX = 1.5
PAINT_PX = 1.0
MAX_FRAMES = 1500
MIN_FRAMES = 100
MIN_PAINT = 28  # per camera; the ball alone leaves scale, heading and origin free
RATE_UNIT = 1e-4


@dataclass(frozen=True)
class Clock:
    """Frame shown by a camera when cam0 shows ``frame``, in raw video frame numbers."""

    offset: float
    rate: float
    origin: float

    def __call__(self, frame: Array) -> Array:
        return frame + self.offset + self.rate * (frame - self.origin)

    def inverse(self, frame: Array) -> Array:
        return (frame - self.offset + self.rate * self.origin) / (1 + self.rate)


@dataclass(frozen=True)
class Rig:
    cameras: tuple[LensCamera, ...]
    clocks: dict[str, tuple[Clock, ...]]  # recording -> camera

    def times(self, clip: Clip, base: int = 0) -> Array:
        """Fractional clip frame [camera, frame] at each frame time of camera ``base``."""
        clocks = self.clocks[clip.recording]
        frame: Array = np.arange(clip.uv.shape[1], dtype=np.float64) + clip.start[base]
        reference = clocks[base].inverse(frame)
        times = np.stack(
            [c(reference) - s for c, s in zip(clocks, clip.start, strict=True)]
        )
        times[base] = frame - clip.start[base]  # exactly on its own frames
        return times


def resample(uv: Array, times: Array) -> Array:
    """Linear between two adjacent observed frames. Gaps and clip ends stay NaN."""
    left = np.floor(times).astype(np.int64)
    weight = times - left
    right = left + (weight > 0)
    ok = (left >= 0) & (right < len(uv))
    result: Array = np.full((len(times), 2), np.nan)
    w = weight[ok, None]
    result[ok] = (1 - w) * uv[left[ok]] + w * uv[right[ok]]
    return result


def aligned(rig: Rig, clip: Clip, base: int = 0) -> Array:
    """Ball pixels [camera, frame, 2] at the frame times of camera ``base``."""
    return np.stack(
        [resample(uv, t) for uv, t in zip(clip.uv, rig.times(clip, base), strict=True)]
    )


def triangulate(
    cameras: Sequence[LensCamera], uv: Array, use: Sequence[int], steps: int = 2
) -> Array:
    """[camera, N, 2] observed pixels of ``use`` to world points; NaN if impossible."""
    ideal = np.stack([cameras[i].ideal(uv[i]) for i in use], 1)
    fit = triangulate_multiview(
        ideal,
        np.isfinite(ideal).all(-1).astype(np.float64),
        np.stack([cameras[i].pinhole.matrix for i in use]),
        min_score=0.0,
        refinement_steps=steps,
    )
    return fit.points


def leave_one_out(cameras: Sequence[LensCamera], uv: Array) -> Array:
    """Pixel error [frame, camera] of each view predicted from the other views only.

    NaN unless every camera observes the ball.
    """
    seen = np.isfinite(uv).all((0, 2))
    error: Array = np.full((len(seen), len(cameras)), np.nan)
    for held, camera in enumerate(cameras):
        others = [i for i in range(len(cameras)) if i != held]
        points = triangulate(cameras, uv[:, seen], others, steps=6)
        predicted = camera.project(points)[0]
        error[seen, held] = np.linalg.norm(predicted - uv[held, seen], axis=1)
    return error


# Parameters: per camera [f/1000, k1, k2, rotation vector, t/10], then per recording
# [offset1, offset2, rate1, rate2] relative to the nominal whole-frame offsets.
CAMERA_SCALE = np.array([0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.1, 0.1, 0.1])
CLOCK_SCALE = np.array([1.0, 1.0, 0.1, 0.1])


def pack_camera(camera: LensCamera) -> Array:
    p = camera.pinhole
    rotation = Rotation.from_matrix(p.rotation).as_rotvec()
    return np.r_[p.intrinsic[0, 0] / 1000, camera.k, rotation, p.translation / 10]


def unpack_camera(index: int, v: Array) -> LensCamera:
    f = v[0] * 1000
    K = np.array([[f, 0, SIZE[0] / 2], [0, f, SIZE[1] / 2], [0, 0, 1]])
    R = Rotation.from_rotvec(v[3:6]).as_matrix()
    pinhole = PinholeCamera(CAMERAS[index], K, R, v[6:9] * 10)
    return LensCamera(pinhole, LENSES[index], (float(v[1]), float(v[2])))


class Problem:
    """Residuals of the selected clips. Points are eliminated by triangulation."""

    def __init__(
        self, clips: Sequence[Clip], paint: dict[str, list[tuple[Array, ...]]]
    ) -> None:
        self.recordings = sorted({c.recording for c in clips})
        if set(paint) != set(self.recordings):
            raise ValueError("Every fitted recording needs its own court paint")
        for name, views in paint.items():
            if any(len(world) < MIN_PAINT for world, _, _ in views):
                raise ValueError(f"{name}: too little court paint to fix the scale")
        self.clips, self.paint = list(clips), paint
        self.nominal, self.origin = {}, {}
        for name in self.recordings:
            starts = np.array([c.start for c in clips if c.recording == name])
            self.nominal[name] = np.round(np.median(starts - starts[:, :1], 0))
            self.origin[name] = float(np.median(starts[:, 0]))

    def rig(self, v: Array) -> Rig:
        cameras = [unpack_camera(i, v[9 * i : 9 * i + 9]) for i in range(VIEWS)]
        clocks = {}
        for name, c in zip(self.recordings, v[9 * VIEWS :].reshape(-1, 4), strict=True):
            offset = self.nominal[name] + np.r_[0, c[:2]]
            rate = np.r_[0, c[2:]] * RATE_UNIT
            clocks[name] = tuple(
                Clock(float(o), float(r), self.origin[name])
                for o, r in zip(offset, rate, strict=True)
            )
        return Rig(tuple(cameras), clocks)

    def select(self, rig: Rig) -> None:
        """Evenly spaced frames that keep all three views within one frame of shift."""
        self.rows = []
        for clip in self.clips:
            times = rig.times(clip)
            seen = np.ones(times.shape[1], bool)
            for shift in (-1, 0, 1):
                for uv, t in zip(clip.uv, times, strict=True):
                    seen &= np.isfinite(resample(uv, t + shift)).all(-1)
            self.rows.append(np.flatnonzero(seen))
        total = sum(map(len, self.rows))
        if total < MIN_FRAMES:
            raise ValueError(f"Only {total} frames with three observed balls")
        step = max(1, int(np.ceil(total / MAX_FRAMES)))
        self.rows = [rows[::step] for rows in self.rows]

    def residuals(self, rig: Rig) -> Array:
        parts = []
        uv = np.concatenate(
            [
                np.stack(
                    [
                        resample(u, t[rows])
                        for u, t in zip(clip.uv, rig.times(clip), strict=True)
                    ]
                )
                for clip, rows in zip(self.clips, self.rows, strict=True)
            ],
            1,
        )
        points = triangulate(rig.cameras, uv, range(VIEWS))
        for index, (camera, seen) in enumerate(zip(rig.cameras, uv, strict=True)):
            error = camera.project(points)[0] - seen
            # Only the optimizer sees this bound; a lost point must not stay cheap.
            parts.append(np.nan_to_num(error, nan=300.0).clip(-300, 300) / BALL_PX)
            for views in self.paint.values():
                world, pixel, normal = views[index]
                distance = ((camera.project(world)[0] - pixel) * normal).sum(1)
                parts.append(np.nan_to_num(distance, nan=300.0) / PAINT_PX)
        return np.concatenate([p.ravel() for p in parts])


def fit(
    clips: Sequence[Clip],
    paint: dict[str, list[tuple[Array, ...]]],
    start: Sequence[LensCamera],
    *,
    fixed_cameras: bool = False,
) -> tuple[Rig, dict[str, Any]]:
    """Robust least squares from ``start``. Raises if it does not converge."""
    problem = Problem(clips, paint)
    count = len(problem.recordings)
    v = np.r_[np.concatenate([pack_camera(c) for c in start]), np.zeros(4 * count)]
    scale = np.r_[np.tile(CAMERA_SCALE, VIEWS), np.tile(CLOCK_SCALE, count)]
    clocks = np.arange(len(v)) >= 9 * VIEWS
    everything = clocks if fixed_cameras else np.ones(len(v), bool)
    # The frames within reach of all views change with the first solution.
    for free in (clocks, everything, everything):
        problem.select(problem.rig(v))

        def residual(x: Array, free: Any = free, v: Array = v) -> Array:
            full = v.copy()
            full[free] = x
            return problem.residuals(problem.rig(full))

        result = least_squares(
            residual,
            v[free],
            loss="soft_l1",
            x_scale=scale[free],
            ftol=1e-5,
            xtol=1e-7,
            max_nfev=60,
        )
        if result.status <= 0:
            raise RuntimeError("Shared calibration did not converge")
        v = v.copy()
        v[free] = result.x
    return problem.rig(v), dict(
        frames=sum(map(len, problem.rows)), cost=float(result.cost), nfev=result.nfev
    )
