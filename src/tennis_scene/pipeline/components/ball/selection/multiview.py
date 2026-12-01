"""Select pre-threshold ball peaks using fixed, synchronized camera geometry."""

from dataclasses import dataclass
from itertools import combinations
from math import hypot, isfinite

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.pipeline.components.ball.selection.contracts import (
    validate_timestamps,
)
from src.tennis_scene.pipeline.observation_types import (
    GroupedObservations,
    inside_image,
)
from src.utils.geometry.pair_triangulation import triangulate_point_pairs
from src.utils.geometry.triangulation import PinholeCamera

_FRAMES_PER_BATCH = 256
_TEMPORAL_HYPOTHESES = 6
_MAX_SPEED_MPS = 65.0


@dataclass(frozen=True, slots=True)
class MultiviewSelectionConfig:
    min_score: float
    min_views: int
    temporal_support: bool = False
    reprojection_fhd_px: float = 8.0

    def __post_init__(self) -> None:
        if (
            not 0 < self.min_score <= 1
            or type(self.min_views) is not int
            or self.min_views < 2
        ):
            raise ValueError(
                "Selection requires a positive score floor and at least two views"
            )
        if (
            type(self.temporal_support) is not bool
            or not isfinite(self.reprojection_fhd_px)
            or self.reprojection_fhd_px <= 0
        ):
            raise ValueError("Invalid temporal support or reprojection threshold")


@dataclass(frozen=True, slots=True)
class MultiviewCandidates:
    camera_ids: tuple[str, ...]
    image_size_wh: tuple[int, int]
    uv_px: NDArray[np.float32]  # (V,T,K,2), native source pixels
    scores: NDArray[np.float32]  # (V,T,K), saved candidate order
    valid: NDArray[np.bool_]

    def __post_init__(self) -> None:
        if (
            self.scores.ndim != 3
            or len(self.camera_ids) != self.scores.shape[0]
            or len(set(self.camera_ids)) != len(self.camera_ids)
            or len(self.camera_ids) < 2
            or not all(self.camera_ids)
            or not 1 <= self.scores.shape[2] <= 8
            or self.uv_px.shape != (*self.scores.shape, 2)
            or self.valid.shape != self.scores.shape
            or self.uv_px.dtype != np.float32
            or self.scores.dtype != np.float32
            or self.valid.dtype != bool
            or len(self.image_size_wh) != 2
            or min(self.image_size_wh) <= 0
        ):
            raise ValueError(
                "Expected distinct cameras and up to eight aligned source-coordinate peaks per view"
            )
        if (
            not np.isfinite(self.scores).all()
            or ((self.scores < 0) | (self.scores > 1)).any()
            or not inside_image(self.uv_px[self.valid], self.image_size_wh).all()
        ):
            raise ValueError(
                "Candidate scores must be finite and valid peaks must be in the source image"
            )

    def observations(self, slots: NDArray[np.int64]) -> GroupedObservations:
        """Gather selected native peaks on the full camera/time axis for reconstruction."""
        views, frames, candidates = self.scores.shape
        if (
            slots.shape != (views, frames)
            or slots.dtype != np.int64
            or np.any((slots < -1) | (slots >= candidates))
        ):
            raise ValueError("Selected slots do not match the candidate table")
        observed = slots >= 0
        picked = np.nonzero(observed)
        indices = (*picked, slots[picked])
        if not (self.valid[indices] & (self.scores[indices] > 0)).all():
            raise ValueError("Only valid scored slots can supply a real observation")
        uv = np.zeros((views, frames, 2), np.float32)
        scores = np.zeros((views, frames), np.float32)
        uv[picked], scores[picked] = self.uv_px[indices], self.scores[indices]
        return GroupedObservations(
            np.array([0], np.int64),
            uv[None, :, :, None],
            scores[None, :, :, None],
            observed[None, :, :, None],
            slots[None].copy(),
        )


@dataclass(frozen=True, slots=True)
class _Hypotheses:
    frames: NDArray[np.intp]
    xyz: NDArray[np.float64]
    slots: NDArray[np.int64]  # (hypotheses, V)
    cost: NDArray[np.float64]


def _pair_hypotheses(
    uv: NDArray[np.float32],
    scores: NDArray[np.float32],
    eligible: NDArray[np.bool_],
    cameras: tuple[PinholeCamera, ...],
    pair: tuple[int, int],
    radius_px: float,
    min_views: int,
) -> _Hypotheses:
    left, right = pair
    frame, left_slot, right_slot = np.nonzero(
        eligible[left, :, :, None] & eligible[right, :, None, :]
    )
    points, usable = triangulate_point_pairs(
        uv[left, frame, left_slot],
        uv[right, frame, right_slot],
        cameras[left],
        cameras[right],
        min_ray_angle_deg=1.0,
    )
    usable &= (
        (np.abs(points[:, :2]) <= 40).all(axis=1)
        & (points[:, 2] >= -0.2)
        & (points[:, 2] <= 20)
    )
    frame, points = frame[usable], points[usable]
    seeds = {left: left_slot[usable], right: right_slot[usable]}
    rows = np.arange(len(frame))
    slots: NDArray[np.int64] = np.full((len(frame), len(cameras)), -1, np.int64)
    cost: NDArray[np.float64] = np.zeros(len(frame), np.float64)
    for view, camera in enumerate(cameras):
        xy, front = camera.project(points)
        residual = np.linalg.norm(xy[:, None] - uv[view, frame], axis=-1)
        supported = eligible[view, frame] & front[:, None] & (residual <= radius_px)
        if view in seeds:
            selected = seeds[view]
        else:
            selected = np.argmin(np.where(supported, residual, np.inf), axis=1)
        picked = supported[rows, selected]
        slots[picked, view] = selected[picked]
        error = residual[picked, selected[picked]] / radius_px
        confidence = scores[view, frame[picked], selected[picked]].astype(np.float64)
        cost[picked] += error**2 - 2 * np.log(confidence)
    support = (slots >= 0).sum(axis=1)
    keep = (support >= min_views) & (slots[:, left] >= 0) & (slots[:, right] >= 0)
    return _Hypotheses(
        frame[keep], points[keep], slots[keep], cost[keep] / support[keep]
    )


def _rank_batch(
    hypotheses: list[_Hypotheses], top: int
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.int64], NDArray[np.float64]]:
    frame = np.concatenate([group.frames for group in hypotheses])
    slots = np.concatenate([group.slots for group in hypotheses])
    xyz = np.concatenate([group.xyz for group in hypotheses])
    cost = np.concatenate([group.cost for group in hypotheses])
    support = (slots >= 0).sum(axis=1)
    order = np.lexsort((np.arange(len(frame)), cost, -support, frame))
    if top > 1:
        rows = np.column_stack((frame[order], slots[order]))
        _, unique = np.unique(rows, axis=0, return_index=True)
        order = order[np.sort(unique)]
    frames = frame[order]
    rank = np.arange(len(frames)) - np.searchsorted(frames, frames)
    keep = rank < top
    selected = order[keep]
    return frames[keep], rank[keep], slots[selected], xyz[selected]


def _choose_with_temporal_support(
    slots: NDArray[np.int64],
    xyz: NDArray[np.float64],
    times: NDArray[np.float64],
) -> NDArray[np.int64]:
    valid = (slots >= 0).any(axis=2)
    before, after = np.zeros_like(valid), np.zeros_like(valid)
    for offset in (1, 2):
        if len(times) <= offset:
            continue
        distance = np.linalg.norm(xyz[:-offset, :, None] - xyz[offset:, None], axis=-1)
        dt = times[offset:] - times[:-offset]
        linked = (
            valid[:-offset, :, None]
            & valid[offset:, None]
            & (distance <= _MAX_SPEED_MPS * dt[:, None, None])
        )
        after[:-offset] |= linked.any(axis=2)
        before[offset:] |= linked.any(axis=1)
    sides = before.astype(np.uint8) + after
    frame = np.arange(len(times))
    choice = sides.argmax(axis=1)
    return np.where(sides[frame, choice, None] > 0, slots[frame, choice], -1)


def select_multiview_candidates(
    candidates: MultiviewCandidates,
    cameras: tuple[PinholeCamera, ...],
    times_s: NDArray[np.float64],
    config: MultiviewSelectionConfig,
) -> NDArray[np.int64]:
    """Return saved slot indices (V,T), or -1, for a continuous recording range."""
    views, frames, _ = candidates.scores.shape
    validate_timestamps(times_s, frames)
    if (
        candidates.camera_ids != tuple(camera.camera_id for camera in cameras)
        or config.min_views > views
    ):
        raise ValueError("Candidate and calibrated camera order/support disagree")

    radius = (
        config.reprojection_fhd_px
        * hypot(*candidates.image_size_wh)
        / hypot(1920, 1080)
    )
    eligible = candidates.valid & (candidates.scores >= config.min_score)
    top = _TEMPORAL_HYPOTHESES if config.temporal_support else 1
    slots = np.full((frames, top, views), -1, np.int64)
    xyz = np.zeros((frames, top, 3), np.float64)
    for start in range(0, frames, _FRAMES_PER_BATCH):
        part = slice(start, start + _FRAMES_PER_BATCH)
        hypotheses = [
            _pair_hypotheses(
                candidates.uv_px[:, part],
                candidates.scores[:, part],
                eligible[:, part],
                cameras,
                pair,
                radius,
                config.min_views,
            )
            for pair in combinations(range(views), 2)
        ]
        frame, rank, selected, points = _rank_batch(hypotheses, top)
        slots[start + frame, rank] = selected
        xyz[start + frame, rank] = points
    selected = (
        _choose_with_temporal_support(slots, xyz, times_s)
        if config.temporal_support
        else slots[:, 0]
    )
    return np.ascontiguousarray(selected.T)
