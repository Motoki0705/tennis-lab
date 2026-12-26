"""White court paint in still images: the only evidence of metric scale and heading."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import cv2
import numpy as np
from numpy.typing import NDArray

from src.tasks.court_detection.geometry.paint_observations import (
    PaintConfig,
    stripe_pairs,
)
from src.tennis_scene.analytics.ingest.input_files import FileRef
from src.utils.schema.court import (
    HALF_DOUBLES_WIDTH,
    HALF_LENGTH,
    HALF_SINGLES_WIDTH,
    NET_HEIGHT_POST,
    SERVICE_LINE_DISTANCE,
    net_height_at_x,
)

from .lens import Array, LensCamera

SAMPLES = 40
STILLS = 7
# Paint widths, measured on close lines of cam1 and cam2 (0.05-0.06 m, 0.10 m).
# The court dimensions refer to the outer edges, the image stripe to its centre.
LINE_WIDTH = 0.05
BASELINE_WIDTH = 0.10
STRIPE = PaintConfig(min_gradient=1.5, min_contrast=4.0, max_width_px=22.0)
KINDS = {
    "baseline": ("far_baseline", "near_baseline"),
    "doubles": ("left_doubles", "right_doubles"),
    "singles": ("left_singles", "right_singles"),
    "service": ("far_service", "near_service"),
    "centre": ("centre_service",),
}


@cache
def court_paint() -> tuple[Array, NDArray[np.str_]]:
    """Samples on the nine stripe centres [line * SAMPLES, 3] and their line names."""
    d, s = HALF_DOUBLES_WIDTH, HALF_SINGLES_WIDTH
    y, v = HALF_LENGTH, SERVICE_LINE_DISTANCE
    half, base = LINE_WIDTH / 2, BASELINE_WIDTH / 2
    ends = dict(
        far_baseline=((-d, y - base), (d, y - base)),
        near_baseline=((-d, base - y), (d, base - y)),
        left_doubles=((half - d, -y), (half - d, y)),
        right_doubles=((d - half, -y), (d - half, y)),
        left_singles=((half - s, -y), (half - s, y)),
        right_singles=((s - half, -y), (s - half, y)),
        far_service=((-s, v - half), (s, v - half)),
        near_service=((-s, half - v), (s, half - v)),
        centre_service=((0, -v), (0, v)),
    )
    along = np.linspace(0.01, 0.99, SAMPLES)[:, None]
    xy = [(1 - along) * np.array(a) + along * np.array(b) for a, b in ends.values()]
    world = np.c_[np.concatenate(xy), np.zeros(len(ends) * SAMPLES)]
    return world, np.repeat(list(ends), SAMPLES)


def still(video: FileRef, count: int) -> NDArray[np.uint8]:
    """Median of evenly spaced frames: moving people and balls mostly disappear."""
    capture = cv2.VideoCapture(str(video.verify()))
    images = []
    for frame in np.linspace(0, count - 1, STILLS).round():
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = capture.read()
        if not ok:
            raise ValueError(f"{video.path}: cannot read frame {frame}")
        images.append(image)
    capture.release()
    return np.median(images, 0).astype(np.uint8)


def curve(camera: LensCamera) -> tuple[Array, Array]:
    """Projected paint centres and unit normals in the image."""
    uv, front = camera.project(court_paint()[0])
    if not front.all():
        raise ValueError(f"{camera.pinhole.camera_id}: court behind the camera")
    tangent = np.gradient(uv.reshape(-1, SAMPLES, 2), axis=1).reshape(-1, 2)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    return uv, np.c_[-tangent[:, 1], tangent[:, 0]]


def near_tape(camera: LensCamera, uv: Array, margin: float) -> NDArray[np.bool_]:
    """The net tape is a second white stripe and must never pass for paint."""
    post = HALF_DOUBLES_WIDTH + 1
    x, z = np.meshgrid(np.linspace(-post, post, 100), np.linspace(0.8, 1.1, 7))
    tape = camera.project(np.c_[x.ravel(), np.zeros(x.size), z.ravel()])[0]
    distance = np.linalg.norm(uv[:, None] - tape[None], axis=-1).min(1)
    return np.asarray(distance < margin)


def consensus(offset: Array) -> Array:
    """Keep samples of one line on a common smooth curve. Discard unsupported lines."""
    result: Array = np.full_like(offset, np.nan)
    ok = np.flatnonzero(np.isfinite(offset))
    if len(ok) < 6:
        return result
    t = ok / SAMPLES - 0.5
    keep = np.abs(offset[ok] - np.median(offset[ok])) <= 2.0
    for _ in range(10):
        if keep.sum() < max(6, len(ok) / 2):
            return result
        error = np.abs(
            offset[ok] - np.polyval(np.polyfit(t[keep], offset[ok][keep], 2), t)
        )
        keep = error <= max(0.5, 2.5 * np.median(error))
    result[ok[keep]] = offset[ok[keep]]
    return result


def measure(image: NDArray[np.uint8], camera: LensCamera, radius: float) -> Array:
    """Signed pixel offset of the stripe from the projected paint, NaN when unseen."""
    uv, normal = curve(camera)
    steps = np.arange(-radius - 6, radius + 6.01, STRIPE.profile_step_px)
    xy = uv[:, None] + steps[None, :, None] * normal[:, None]
    inside = ((xy >= 2) & (xy < np.array(image.shape[1::-1]) - 3)).all((1, 2))
    # White is high in every channel; green turf and sand are not.
    darkest = image.min(2).astype(np.float32)
    x, y = np.moveaxis(xy.astype(np.float32), -1, 0)
    profile = cv2.remap(darkest, x, y, cv2.INTER_LINEAR)
    offset: Array = np.full(len(uv), np.nan)
    for i in np.flatnonzero(inside & ~near_tape(camera, uv, radius + 2)):
        centres = [c for c, _ in stripe_pairs(profile[i], steps, STRIPE)]
        if centres and abs(best := min(centres, key=abs)) <= radius:
            offset[i] = best
    return np.concatenate([consensus(line) for line in offset.reshape(-1, SAMPLES)])


@dataclass(frozen=True)
class Paint:
    """Stripe offsets of many stills from one fixed reference curve per camera."""

    uv: Array  # [camera, sample, 2]
    normal: Array
    offset: dict[str, Array]  # clip -> [camera, sample]

    def pool(
        self, clips: list[str], omit: str | None = None
    ) -> list[tuple[Array, ...]]:
        """Per camera: world point, pixel, normal. Median over clips seeing the sample."""
        stack = np.stack([self.offset[c] for c in clips])
        seen = np.isfinite(stack).mean(0) >= 0.4
        if omit is not None:
            seen &= ~np.isin(court_paint()[1], KINDS[omit])
        offset = np.nanmedian(np.where(seen, stack, 0), 0)
        pixel = self.uv + offset[..., None] * self.normal
        world = court_paint()[0]
        return [
            (world[s], p[s], n[s])
            for s, p, n in zip(seen, pixel, self.normal, strict=True)
        ]


def tape_height(image: NDArray[np.uint8], camera: LensCamera, x: float) -> float:
    """Height of the strongest stripe above (x, 0) between 0.7 and 1.1 m, else NaN."""
    z = np.linspace(0.7, 1.1, 81)
    uv = camera.project(np.c_[np.full(81, x), np.zeros(81), z])[0]
    length = np.r_[0, np.linalg.norm(np.diff(uv, axis=0), axis=1).cumsum()]
    steps = np.arange(0, length[-1], STRIPE.profile_step_px)
    path = np.stack([np.interp(steps, length, c) for c in uv.T], -1).astype(np.float32)
    darkest = image.min(2).astype(np.float32)
    profile = cv2.remap(darkest, path[None, :, 0], path[None, :, 1], cv2.INTER_LINEAR)
    found = stripe_pairs(profile[0], steps, STRIPE)
    return float(np.interp(found[0][0], length, z)) if found else float("nan")


def draw(image: NDArray[np.uint8], camera: LensCamera) -> NDArray[np.uint8]:
    """Regulation court (yellow) and net top (magenta) over a still."""
    result = image.copy()

    def stroke(points: Array, colour: tuple[int, int, int]) -> None:
        uv = np.round(camera.project(points)[0] * 8).astype(np.int32)
        cv2.polylines(result, [uv], False, colour, 1, cv2.LINE_AA, shift=3)

    for line in court_paint()[0].reshape(-1, SAMPLES, 3):
        stroke(line, (0, 255, 255))
    x = np.linspace(-HALF_DOUBLES_WIDTH, HALF_DOUBLES_WIDTH, 21)
    top = [net_height_at_x(float(a)) for a in x]
    stroke(np.c_[x, np.zeros(21), top], (255, 0, 255))
    for end in (x[0], x[-1]):
        stroke(np.array([[end, 0, 0], [end, 0, NET_HEIGHT_POST]]), (255, 0, 255))
    return result
