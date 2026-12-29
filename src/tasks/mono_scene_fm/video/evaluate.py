"""Numbers for a scene without a 3D teacher, from its own 2D detections.

``floor`` points are where the rays of a detection meet a horizontal plane. They are a
geometric guide with the error of the calibration, not a teacher. The joints and the
ball were also inputs of the model, so a small projection error is no proof of depth.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.utils.geometry.triangulation import PinholeCamera
from src.utils.physics.ball.surfaces import TENNIS_BALL

from ..evaluation.body import Motion
from ..features.inputs import Row
from ..multiview.score import STANDING

Array: TypeAlias = NDArray[np.float64]
Mask: TypeAlias = NDArray[np.bool_]
SIDES = {"near": (0, 1), "far": (2, 3)}
PLANTED = dict(reach=3, height=0.03)  # times on each side, share of the body height
WINDOW, GRAVITY, FREE = 7, -9.8, 5.0
JUMP_M = 0.5


@dataclass(frozen=True)
class Seen:
    """Detections at 768x448. ``use`` leaves out times that were hidden on purpose."""

    camera: PinholeCamera
    joints: Array  # F,4,17,4
    balls: Mapping[str, Array]  # F,4 each
    slots: tuple[bool, ...]
    use: Mask


def on_plane(camera: PinholeCamera, pixels: Array, height: float) -> Array:
    """Court x, y of the rays at one height. NaN where they do not meet."""
    uv1 = np.concatenate((pixels, np.ones_like(pixels[..., :1])), -1)
    rays = uv1 @ np.linalg.inv(camera.intrinsic).T @ camera.rotation
    centre = camera.center
    with np.errstate(divide="ignore", invalid="ignore"):
        along = (height - centre[2]) / rays[..., 2]
        points = centre[:2] + along[..., None] * rays[..., :2]
    return np.asarray(np.where((along > 0)[..., None], points, np.nan), np.float64)


def project(camera: PinholeCamera, points: Array) -> Array:
    uv, front = camera.project(points.reshape(-1, 3))
    return np.where(front[:, None], uv, np.nan).reshape(*points.shape[:-1], 2)


def summary(values: Array) -> Row:
    found = values[np.isfinite(values)]
    if not len(found):
        return dict(count=0)
    return dict(
        count=len(found),
        median=float(np.median(found)),
        mean=float(found.mean()),
        p90=float(np.percentile(found, 90)),
    )


def body_height(joints: Array) -> float:
    """Median extent in the picture, over times that show at least 15 joints."""
    valid = joints[..., 3] > 0
    v = np.where(valid, joints[..., 1], np.nan)[valid.sum(1) >= 15]
    if not len(v):
        raise ValueError("The player is never seen whole")
    return float(np.median(np.nanmax(v, 1) - np.nanmin(v, 1)))


def planted(ankles: Array, height: float) -> Mask:
    """[F, 2] a foot that stays on one place of the picture for seven times."""
    reach = PLANTED["reach"]
    result = np.zeros(ankles.shape[:2], bool)
    for t in range(int(reach), len(ankles) - int(reach)):
        near = ankles[t - int(reach) : t + int(reach) + 1]
        away = np.linalg.norm(near[..., :2] - np.median(near[..., :2], 0), axis=-1)
        still = (away <= PLANTED["height"] * height).all(0)
        result[t] = still & (near[..., 3] > 0).all(0)
    return result


def second(points: Array, use: Mask) -> tuple[Array, Mask]:
    """Second differences at the middle of three used times."""
    return np.diff(points, n=2, axis=0), use[:-2] & use[1:-1] & use[2:]


def player(motion: Motion, seen: Seen, slot: int) -> tuple[Row, dict[str, Array]]:
    joints, coco = seen.joints[:, slot], motion.coco[:, slot].astype(float)
    height = body_height(joints[seen.use])
    valid = (joints[..., 3] > 0) & seen.use[:, None]
    feet = on_plane(seen.camera, joints[:, 15:, :2], STANDING)
    feet[~valid[:, 15:]] = np.nan
    guide = feet.mean(1)
    gap = coco[:, 15:, :2].mean(1) - guide
    ahead = guide - seen.camera.center[:2]
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    depth = (gap * ahead).sum(1)
    across = gap[:, 0] * ahead[:, 1] - gap[:, 1] * ahead[:, 0]
    still = planted(joints[:, 15:], height) & seen.use[:, None]
    foot = np.linalg.norm(coco[:, 15:, :2] - feet, axis=-1)
    error = np.linalg.norm(
        project(seen.camera, coco[:, 5:]) - joints[:, 5:, :2], axis=-1
    )
    error[~valid[:, 5:]] = np.nan
    low = coco[:, 15:, 2].min(1)
    bend, three = second(motion.pelvis[:, slot].astype(float), seen.use)
    distance = np.linalg.norm(gap, axis=1)
    pose = summary(error)
    return dict(
        body_px=height,
        position_m=summary(distance),
        depth_m=float(np.nanmedian(depth)),
        across_m=float(np.nanmedian(across)),
        planted_m=summary(foot[still]),
        planted_height_m=summary(coco[:, 15:, 2][still]),
        pose_px=pose,
        pose_share=pose["mean"] / height,
        ankle_m=summary(low[seen.use]),
        below_floor=float((low[seen.use] < 0).mean()),
        pelvis_accel_mm=float(1000 * np.linalg.norm(bend[three], axis=1).mean()),
    ), dict(distance=distance, guide=guide, planted=still)


def free_fall(ball: Array, breaks: Sequence[int], use: Mask) -> Row:
    """Vertical acceleration of used windows without a bounce or a hit, in m/s2."""
    t = (np.arange(WINDOW) - WINDOW // 2) / 30
    values = [
        2 * np.polyfit(t, ball[i : i + WINDOW, 2], 2)[0]
        for i in range(len(ball) - WINDOW + 1)
        if use[i : i + WINDOW].all() and not any(i <= b < i + WINDOW for b in breaks)
    ]
    if not values:
        return dict(count=0)
    a = np.array(values)
    return dict(summary(a), near_gravity=float((np.abs(a - GRAVITY) <= FREE).mean()))


def leftover(ball: Array, noise: Array) -> Row:
    """Share and correlation of the initial noise that is still in the path."""
    x, n = (np.diff(a.astype(float), n=2, axis=0) for a in (ball, noise))
    share = (x * n).sum(0) / (n * n).sum(0)
    r = [float(np.corrcoef(x[:, i], n[:, i])[0, 1]) for i in range(3)]
    return dict(share=share.tolist(), correlation=r)


def ball(
    motion: Motion,
    seen: Seen,
    bounces: Sequence[int],
    hits: Sequence[int] | None,
    noise: Array | None,
) -> tuple[Row, dict[str, Array]]:
    """``hits`` None: the breaks of the path are unknown, so no fall is fitted."""
    xyz = motion.ball.astype(float)
    uv = project(seen.camera, xyz)
    errors: dict[str, Array] = {}
    for name, points in seen.balls.items():
        error = np.linalg.norm(uv - points[:, :2], axis=1)
        errors[name] = np.where((points[:, 3] > 0) & seen.use, error, np.nan)
    bend, three = second(xyz, seen.use)
    size = np.linalg.norm(bend[three], axis=1)
    row: Row = dict(
        projection_px={k: summary(v) for k, v in errors.items()},
        accel_mm=float(1000 * size.mean()),
        jumps=float((size / 2 > JUMP_M).mean()),
        below_floor=float((xyz[seen.use, 2] < 0).mean()),
    )
    if noise is not None:
        row["leftover"] = leftover(xyz, noise)
    if hits is not None:
        row["fall"] = free_fall(xyz, [*bounces, *hits], seen.use)
    marks = []
    if bounces:
        points = seen.balls["a1024"]
        for t in bounces:
            guide = on_plane(seen.camera, points[t, :2], TENNIS_BALL.radius_m)
            if not points[t, 3] > 0:
                guide[:] = np.nan
            around = xyz[max(0, t - 2) : t + 3, 2]
            marks.append(
                [t, *guide, *xyz[t], np.linalg.norm(xyz[t, :2] - guide), around.min()]
            )
        found = np.array(marks, float)
        row["bounce"] = dict(
            seen=int(np.isfinite(found[:, 6]).sum()),
            gap_m=summary(found[:, 6]),
            height_m=summary(found[:, 5]),
            lowest_m=summary(found[:, 7]),
        )
    return row, dict(errors, bounces=np.array(marks, float).reshape(-1, 8))


def measure(
    motion: Motion,
    seen: Seen,
    *,
    bounces: Sequence[int] = (),
    hits: Sequence[int] | None = None,
    noise: Array | None = None,
) -> tuple[Row, Row]:
    """Metrics by side, and the values at every time behind them."""
    result: Row = {}
    times: Row = {}
    for side, pair in SIDES.items():
        found = [player(motion, seen, s) for s in pair if seen.slots[s]]
        result[side] = [row for row, _ in found]
        times[side] = [values for _, values in found]
    result["ball"], times["ball"] = ball(motion, seen, bounces, hits, noise)
    return result, times


def spread(paths: Array) -> Row:
    """[seed, time, 3] standard deviation at each time."""
    centre = paths.mean(0, keepdims=True)
    square = ((paths - centre) ** 2).sum(-1).sum(0) / (len(paths) - 1)
    return summary(np.sqrt(square))
