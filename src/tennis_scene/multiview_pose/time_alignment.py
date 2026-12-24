"""Move each view's 2D joints to the reference camera's time before triangulation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.camera_clock import ClipClock
from src.tennis_scene.pipeline.observation_types import inside_image
from src.utils.geometry.bbox import pairwise_iou

_SAME_PERSON_IOU = 0.5


def _next_rows(
    boxes: NDArray[np.float32], offsets: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Detector row of the same person in the next frame, or -1."""
    following: NDArray[np.int64] = np.full(len(boxes), -1, np.int64)
    for start, middle, end in zip(
        offsets[:-2], offsets[1:-1], offsets[2:], strict=True
    ):
        if start == middle or middle == end:
            continue
        iou = pairwise_iou(boxes[start:middle], boxes[middle:end])
        best = iou.argmax(1)
        rows = np.arange(len(iou))
        mutual = (iou.argmax(0)[best] == rows) & (iou[rows, best] >= _SAME_PERSON_IOU)
        following[start:middle][mutual] = middle + best[mutual]
    return following


def align_keypoints(
    keypoints: NDArray[np.float32],
    boxes: NDArray[np.float32],
    offsets: NDArray[np.int64],
    positions: NDArray[np.float64],
    size: tuple[int, int],
) -> NDArray[np.float32]:
    """Interpolate every detector row along the same person's adjacent rows.

    Rows keep their frame and identity; only the joint pixels move in time. The
    confidence is the lowest of the rows involved, and 0 when the person is missing
    in a frame up to the sampled instant or the instant is outside the clip. A joint
    outside the image in one of these rows is not an observation: interpolation may
    not bring it back into the image.
    """
    keypoints = keypoints.copy()
    keypoints[~inside_image(keypoints[..., :2], size), 2] = 0
    frames: NDArray[np.int64] = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    known = np.isfinite(positions)
    target = np.where(known, positions, 0)[frames]
    low = np.floor(target).astype(np.int64)
    fraction = target - low
    high = np.where(fraction < 1e-6, low, low + 1)
    following = _next_rows(boxes, offsets)
    preceding: NDArray[np.int64] = np.full(len(boxes), -1, np.int64)
    linked = np.flatnonzero(following >= 0)
    preceding[following[linked]] = linked

    def rows_at(frame: NDArray[np.int64]) -> NDArray[np.int64]:
        steps = np.where(known[frames], frame - frames, 0)
        rows = np.arange(len(boxes))
        for step in range(int(np.abs(steps).max(initial=0))):
            for link, active in ((following, steps > step), (preceding, -steps > step)):
                move = active & (rows >= 0)
                rows[move] = link[rows[move]]
        return rows

    first, second = rows_at(low), rows_at(high)
    found = known[frames] & (first >= 0) & (second >= 0)
    result = keypoints.copy()
    result[~found, :, 2] = 0
    a, b = keypoints[first[found]], keypoints[second[found]]
    weight = np.where(fraction < 1e-6, 0.0, fraction)[found, None, None]
    result[found, :, :2] = a[..., :2] * (1 - weight) + b[..., :2] * weight
    result[found, :, 2] = np.minimum(
        result[found, :, 2], np.minimum(a[..., 2], b[..., 2])
    )
    return result


def align_views(
    clock: ClipClock,
    keypoints: tuple[NDArray[np.float32], ...],
    boxes: tuple[NDArray[np.float32], ...],
    offsets: tuple[NDArray[np.int64], ...],
    size: tuple[int, int],
) -> tuple[NDArray[np.float32], ...]:
    """Align all views, or return them unchanged when no clock was accepted."""
    if not clock.applied:
        return keypoints
    return tuple(
        align_keypoints(joints, rows, starts, positions, size)
        for joints, rows, starts, positions in zip(
            keypoints, boxes, offsets, clock.frame_positions(), strict=True
        )
    )
