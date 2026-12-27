"""Longest continuous shot of an edited clip, and a court check inside it.

Many Web clips join rallies filmed by one fixed camera. The picture and the
tracker decide the cuts. Splits, slots and training results are never read.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from src.utils.geometry.triangulation import PinholeCamera
from src.utils.schema.court import (
    HALF_DOUBLES_WIDTH,
    HALF_LENGTH,
    HALF_SINGLES_WIDTH,
    SERVICE_LINE_DISTANCE,
)

from ..features.inputs import Row

GREY_STEP = 12  # A changed pixel of the 1/8 picture, in 8-bit levels.
MIN_CHANGED = 0.01  # Share of the picture. The weakest real cut has 0.021.
MIN_RATIO = 5.0  # Against the median of four frames on each side.
SAME_PLAYER = 0.7  # Correlation of a player's 1/4 crop, best shift within 4 px.
SEARCH = 4
MIN_SECONDS = 3
# Cross-fades have no sudden change at their start, so they were found by eye.
FADES = {263: (332, 341)}
MAX_LINE_OFFSET = 5.0  # Native px, the E026 limit between calibration frames.

X1, X2 = HALF_SINGLES_WIDTH, HALF_DOUBLES_WIDTH
Y1, Y2 = SERVICE_LINE_DISTANCE, HALF_LENGTH
COURT_LINES = np.array(
    [
        *(((x, -Y2), (x, Y2)) for x in (-X2, -X1, X1, X2)),
        *(((-X2, y), (X2, y)) for y in (-Y2, Y2)),
        *(((-X1, y), (X1, y)) for y in (-Y1, Y1)),
        ((0.0, -Y1), (0.0, Y1)),
    ]
)


def sudden_changes(small: NDArray[np.uint8]) -> list[tuple[int, float, float]]:
    """(frame, changed share, ratio to nearby frames) of isolated changes."""
    step = np.abs(np.diff(small.astype(np.int16), axis=0)) > GREY_STEP
    share = np.concatenate(([0.0], step.mean((1, 2))))
    result = []
    for i in range(1, len(share)):
        near = np.concatenate((share[max(1, i - 4) : i], share[i + 1 : i + 5]))
        ratio = share[i] / (np.median(near) + 1e-3) if len(near) else 0.0
        if share[i] >= MIN_CHANGED and ratio >= MIN_RATIO:
            result.append((i, float(share[i]), float(ratio)))
    return result


def same_player(
    before: NDArray[np.uint8], after: NDArray[np.uint8], box: NDArray[np.floating]
) -> float | None:
    """How well the crop before a change is found again right after it."""
    size = np.array(before.shape[::-1])
    low = np.maximum(box[:2], SEARCH).astype(int)
    high = np.minimum(box[2:], size - SEARCH).astype(int)
    if np.any(high - low < (4, 8)):
        return None
    crop = before[low[1] : high[1], low[0] : high[0]]
    area = after[
        low[1] - SEARCH : high[1] + SEARCH,
        low[0] - SEARCH : high[0] + SEARCH,
    ]
    return float(cv2.matchTemplate(area, crop, cv2.TM_CCOEFF_NORMED).max())


def is_cut(similarity: list[float | None], tracker_lost: bool) -> bool:
    """A shake keeps the players and their tracks. A cut breaks both."""
    seen = [s for s in similarity if s is not None]
    return tracker_lost and bool(seen) and min(seen) < SAME_PLAYER


def shots(count: int, cuts: list[int], fade: tuple[int, int] | None) -> list[Row]:
    """Kept candidates [start, stop) and why each one ends."""
    breaks = [(c, c, "cut") for c in cuts]
    if fade is not None:
        breaks = [b for b in breaks if not fade[0] <= b[0] <= fade[1]]
        breaks.append((*fade, "cross-fade"))
    result, start = [], 0
    for stop, resume, reason in [*sorted(breaks), (count, count, "end")]:
        result.append(dict(start=start, stop=stop, ends_by=reason))
        start = resume
    return result


def longest(candidates: list[Row], grounded: NDArray[np.bool_]) -> Row:
    """Longest shot that shows every player's place on the ground [player, frame]."""
    usable = [s for s in candidates if grounded[:, s["start"] : s["stop"]].any(1).all()]
    if not usable:
        raise ValueError("No shot places every approved player")
    return max(usable, key=lambda s: s["stop"] - s["start"])


def find_cuts(
    pictures: Sequence[bytes],
    boxes: NDArray[np.floating],
    observed: NDArray[np.bool_],
) -> list[Row]:
    """Every sudden change with its evidence. boxes is [frame, player, xyxy]."""

    def read(i: int, mode: int) -> NDArray[np.uint8]:
        image = cv2.imdecode(np.frombuffer(pictures[i], np.uint8), mode)
        if image is None:
            raise ValueError(f"Invalid JPEG at frame {i}")
        return image.astype(np.uint8)

    small = np.stack(
        [read(i, cv2.IMREAD_REDUCED_GRAYSCALE_8) for i in range(len(pictures))]
    )
    result = []
    for i, share, ratio in sudden_changes(small):
        before, after = (read(j, cv2.IMREAD_REDUCED_GRAYSCALE_4) for j in (i - 1, i))
        similarity: list[float | None] = []
        for p in range(observed.shape[1]):
            seen = np.flatnonzero(observed[max(0, i - 4) : i, p])
            box = boxes[max(0, i - 4) + seen[-1], p] / 4 if len(seen) else None
            similarity.append(None if box is None else same_player(before, after, box))
        lost = not bool(observed[i].all())
        result.append(
            dict(
                frame=i,
                changed=round(share, 4),
                ratio=round(ratio, 1),
                similarity=[None if v is None else round(v, 2) for v in similarity],
                tracker_lost=lost,
                cut=is_cut(similarity, lost),
            )
        )
    return result


def line_offsets(gray: NDArray[np.uint8], camera: PinholeCamera) -> Row:
    """Distance from the projected court lines to the painted ones, in native px."""
    reach, steps = 12, np.arange(-12, 12.5, 0.5)
    height, width = gray.shape
    offsets, samples = [np.empty(0)], 0
    for start, stop in COURT_LINES:
        count = int(np.linalg.norm(stop - start) / 0.1)
        xy = np.linspace(start, stop, count)
        uv, front = camera.project(np.column_stack((xy, np.zeros(count))))
        along = np.gradient(uv, axis=0)
        length = np.linalg.norm(along, axis=1)
        margin = reach + 8
        low, high = (margin, margin), (width - margin, height - margin)
        inside = front & (length > 0) & ((uv >= low) & (uv < high)).all(1)
        uv, along = uv[inside], along[inside] / length[inside, None]
        if not len(uv):
            continue
        normal = np.stack((-along[:, 1], along[:, 0]), -1)
        # A thin bright ridge against both sides, wider than the nearest 5 cm line.
        line, left, right = (
            across(gray, uv, normal, steps + shift) for shift in (0, -6, 6)
        )
        ridge = line - np.maximum(left, right)
        peak = ridge.max(1)
        found = peak >= 15
        # The middle of the painted line, not its first bright pixel.
        top = ridge[found] >= 0.8 * peak[found, None]
        offsets.append(np.abs((top * steps).sum(1) / top.sum(1)))
        samples += len(uv)
    values = np.concatenate(offsets)
    if not len(values):
        raise ValueError("No court line is visible")
    return dict(
        median_px=round(float(np.median(values)), 2),
        p90_px=round(float(np.percentile(values, 90)), 2),
        found=round(len(values) / samples, 3),
    )


def across(
    gray: NDArray[np.uint8],
    uv: NDArray[np.floating],
    normal: NDArray[np.floating],
    steps: NDArray[np.floating],
) -> NDArray[np.float32]:
    """Brightness [point, step] on short lines through the points."""
    at = (uv[:, None] + normal[:, None] * steps[:, None]).astype(np.float32)
    picked = cv2.remap(gray, at[..., 0], at[..., 1], cv2.INTER_LINEAR)
    return picked.astype(np.float32)
