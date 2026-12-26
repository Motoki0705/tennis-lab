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
from .source import SIZE, Clip

LENSES: tuple[LensModel, ...] = ("fisheye", "radial", "radial")
LEAST_VIEWS = 3  # that show the ball at a fitted frame; two always meet somewhere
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


def times(
    clocks: Sequence[Clock], start: Sequence[int], frames: int, base: int = 0
) -> Array:
    """Fractional clip frame [camera, frame] at each frame time of camera ``base``.

    ``start`` is the frame of each raw video at frame 0 of the clip.
    """
    frame: Array = np.arange(frames, dtype=np.float64) + start[base]
    reference = clocks[base].inverse(frame)
    result = np.stack([c(reference) - s for c, s in zip(clocks, start, strict=True)])
    result[base] = frame - start[base]  # exactly on its own frames
    return result


@dataclass(frozen=True)
class Rig:
    cameras: tuple[LensCamera, ...]
    clocks: dict[str, tuple[Clock, ...]]  # recording -> camera

    def times(self, clip: Clip, base: int = 0) -> Array:
        """See :func:`times`."""
        return times(self.clocks[clip.recording], clip.start, clip.uv.shape[1], base)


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
# [offset1, .., rate1, ..] relative to the nominal whole-frame offsets.
CAMERA_SCALE = np.array([0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.1, 0.1, 0.1])
CLOCK_SCALE = np.array([1.0, 0.1])  # offset, rate


def pack_camera(camera: LensCamera) -> Array:
    p = camera.pinhole
    rotation = Rotation.from_matrix(p.rotation).as_rotvec()
    return np.r_[p.intrinsic[0, 0] / 1000, camera.k, rotation, p.translation / 10]


def unpack_camera(v: Array, like: LensCamera) -> LensCamera:
    """``like`` gives the name and the kind of lens."""
    f = v[0] * 1000
    K = np.array([[f, 0, SIZE[0] / 2], [0, f, SIZE[1] / 2], [0, 0, 1]])
    R = Rotation.from_rotvec(v[3:6]).as_matrix()
    pinhole = PinholeCamera(like.pinhole.camera_id, K, R, v[6:9] * 10)
    return LensCamera(pinhole, like.model, (float(v[1]), float(v[2])))


class Problem:
    """Residuals of the selected clips. Points are eliminated by triangulation."""

    def __init__(
        self,
        clips: Sequence[Clip],
        paint: dict[str, list[tuple[Array, ...]]],
        start: Sequence[LensCamera],
    ) -> None:
        self.start, self.views = tuple(start), len(start)
        if self.views < LEAST_VIEWS or any(len(c.uv) != self.views for c in clips):
            raise ValueError(f"Expected {LEAST_VIEWS} views or more, the same in all")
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
        lenses, others = 9 * self.views, self.views - 1
        cameras = [
            unpack_camera(c, like)
            for c, like in zip(v[:lenses].reshape(-1, 9), self.start, strict=True)
        ]
        clocks = {}
        found = v[lenses:].reshape(-1, 2 * others)
        for name, c in zip(self.recordings, found, strict=True):
            offset = self.nominal[name] + np.r_[0, c[:others]]
            rate = np.r_[0, c[others:]] * RATE_UNIT
            clocks[name] = tuple(
                Clock(float(o), float(r), self.origin[name])
                for o, r in zip(offset, rate, strict=True)
            )
        return Rig(tuple(cameras), clocks)

    def select(self, rig: Rig) -> None:
        """Evenly spaced frames that keep three views within one frame of shift.

        A view that does not keep the ball there gives no residual.
        """
        self.rows, kept = [], []
        for clip in self.clips:
            times = rig.times(clip)
            seen = np.ones(times.shape, bool)
            for shift in (-1, 0, 1):
                for v, (uv, t) in enumerate(zip(clip.uv, times, strict=True)):
                    seen[v] &= np.isfinite(resample(uv, t + shift)).all(-1)
            self.rows.append(np.flatnonzero(seen.sum(0) >= LEAST_VIEWS))
            kept.append(seen)
        total = sum(map(len, self.rows))
        if total < MIN_FRAMES:
            raise ValueError(f"Only {total} frames with three observed balls")
        step = max(1, int(np.ceil(total / MAX_FRAMES)))
        self.rows = [rows[::step] for rows in self.rows]
        self.seen = np.concatenate(
            [seen[:, rows] for seen, rows in zip(kept, self.rows, strict=True)], 1
        )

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
        uv[~self.seen] = np.nan
        points = triangulate(rig.cameras, uv, range(self.views))
        for index, (camera, ball) in enumerate(zip(rig.cameras, uv, strict=True)):
            error = (camera.project(points)[0] - ball)[self.seen[index]]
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
    fixed_lenses: bool = False,
) -> tuple[Rig, dict[str, Any]]:
    """Robust least squares from ``start``. Raises if it does not converge.

    ``fixed_lenses`` is for pictures whose lens was taken out: only the focal length
    and the pose of ``start`` move.
    """
    problem = Problem(clips, paint, start)
    count, views = len(problem.recordings), problem.views
    clock: Array = np.repeat(CLOCK_SCALE, views - 1)
    v = np.r_[
        np.concatenate([pack_camera(c) for c in start]), np.zeros(count * len(clock))
    ]
    scale = np.r_[np.tile(CAMERA_SCALE, views), np.tile(clock, count)]
    clocks = np.arange(len(v)) >= 9 * views
    everything = clocks if fixed_cameras else np.ones(len(v), bool)
    if fixed_lenses:
        everything = everything & (clocks | ~np.isin(np.arange(len(v)) % 9, (1, 2)))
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
