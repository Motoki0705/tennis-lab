"""Which views name the left and right joints of a player the wrong way round.

The 2D pose model often takes a small player for one seen from the other side. One
such view folds the triangulated body, or keeps the views from being matched at all.
For the teacher only, the agreement of the views, the way the knees bend and the
turning of the body over time decide which views to exchange. A time at which another
answer is almost as good, and would move the body, is undecided and leaves the teacher.
So is every time without all the views: two of them fit almost any naming.

Most undecided times hang on one view that sees the player from the side, where left and
right lie a few pixels apart. :func:`side_on` finds the times at which that view can say
where the middle of each pair is, instead of which one is left (:func:`without_sides`).

Only shoulders and hips are compared between views, so the reprojection of arms and
legs stays an open check. The single-view input of the scene model keeps its errors.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import product
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.utils.geometry.triangulation import PinholeCamera

if TYPE_CHECKING:
    from .players import Views

Rows: TypeAlias = NDArray[np.int64]
TORSO = (5, 6, 11, 12)  # COCO17: shoulders, hips, left first
OTHER = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15])
PAIRS = ((5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16))  # without the face
SAME_BOX = 0.5


@dataclass(frozen=True)
class Rule:
    """Costs are in units of one ``agree_torso`` of disagreement between the views."""

    agree_torso: float = 0.1  # torso heights
    most: float = 3.0  # limit of the disagreement cost
    exchange: float = 1.0  # exchanging every view, shared out by size in the picture
    turn: float = 4.0  # turning the body round between two frames
    change: float = 0.1  # changing one view between two frames
    knees: float = 1.0  # facing against knees that bend by ``bend_m`` or more
    bend_m: float = 0.06
    margin: float = 1.0  # another answer closer than this is a tie ...
    apart_m: float = 0.1  # ... if it moves a torso joint by more than this
    # Of the four torso joints, as for the 3D candidates. The scale is that of ViTPose.
    min_score: float = 0.25


@dataclass(frozen=True)
class SideOn:
    """When a view may lose its left and right instead of the time losing its pose.

    The middle lies between the two answers, so it is wrong by half of ``turn_deg`` at
    most, and by half of ``gap`` in the picture.
    """

    turn_deg: float = 30.0  # between the two answers
    gap: float = 0.3  # torso heights between left and right in that view


RULE = Rule()
SIDE_ON = SideOn()


def every_frame(
    rows: Rows, frame: Rows, offsets: Rows, boxes: NDArray[np.float32]
) -> Rows:
    """The choices at 30 Hz ``frame``, and the matching detections in between."""
    result: Rows = np.full(len(offsets) - 1, -1, np.int64)
    result[frame] = rows
    for before, after, a, b in zip(frame, frame[1:], rows, rows[1:], strict=False):
        if after - before != 2 or a < 0 or b < 0:
            continue
        found = np.arange(offsets[before + 1], offsets[before + 2])
        if not len(found):
            continue
        middle, others = (boxes[a] + boxes[b]) / 2, boxes[found]
        size = np.minimum(others[:, 2:], middle[2:]) - np.maximum(
            others[:, :2], middle[:2]
        )
        inter = size.clip(0).prod(1)
        union = (others[:, 2:] - others[:, :2]).prod(1) + (
            middle[2:] - middle[:2]
        ).prod()
        overlap = inter / (union - inter)
        if overlap.max() >= SAME_BOX:
            result[before + 1] = found[overlap.argmax()]
    return result


def triangulate(
    cameras: tuple[PinholeCamera, ...],
    uv: NDArray[np.float64],
    present: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """[view,time,joint,2] -> [time,joint,3] with every present view."""
    equations = []
    for camera, points, seen in zip(cameras, uv, present, strict=True):
        p = camera.matrix
        for axis in (0, 1):
            row = points[..., axis, None] * p[2] - p[axis]
            equations.append(row * seen[:, None, None])
    solution = np.linalg.svd(np.stack(equations, -2))[2][..., -1, :]
    scale = solution[..., 3:]
    result: NDArray[np.float64] = solution[..., :3] / np.where(scale == 0, 1, scale)
    return result


def bend(
    cameras: tuple[PinholeCamera, ...],
    keypoints: NDArray[np.float64],
    present: NDArray[np.bool_],
    min_score: float,
) -> NDArray[np.float64]:
    """[time,2] metres on the ground from the hip-ankle line to the knees.

    Knees bend forward. The middle of left and right does not depend on their names.
    """
    legs = keypoints[:, :, 11:17]
    middle = (legs[:, :, ::2, :2] + legs[:, :, 1::2, :2]) / 2
    seen = present & (legs[..., 2] >= min_score).all(2)
    hip, knee, ankle = triangulate(cameras, middle, seen).transpose(1, 0, 2)
    result: NDArray[np.float64] = np.where(
        (seen.sum(0) >= 2)[:, None], (knee - (hip + ankle) / 2)[:, :2], 0
    )
    return result


@dataclass(frozen=True)
class Decision:
    exchange: NDArray[np.bool_]  # [view,time]
    undecided: NDArray[np.bool_]  # [time]
    margin: NDArray[np.float64]  # [time] to the closest answer that moves the body
    # [time] The view whose exchange alone gives the only close answer, -1 without one,
    # and the angle between the two bodies.
    doubtful: Rows
    turn_deg: NDArray[np.float64]


def decide(
    cameras: tuple[PinholeCamera, ...],
    keypoints: NDArray[np.float64],
    present: NDArray[np.bool_],
    rule: Rule = RULE,
) -> Decision:
    """``keypoints`` [view,time,17,3] of one player on one clock.

    Exchanging all views gives the same agreement. The knees, the views in which the
    player is large and the frames around tell the two apart. Times with two views only
    carry the turning of the body on.
    """
    views, times = present.shape
    states = np.array(list(product((False, True), repeat=views)))
    uv = keypoints[:, :, TORSO, :2]
    height = np.linalg.norm(uv[:, :, :2].mean(2) - uv[:, :, 2:].mean(2), axis=-1)
    height = np.where(present, height, 0)
    share = height / np.maximum(height.sum(0), 1e-9)
    enough = present.sum(0) >= 2
    forward = bend(cameras, keypoints, present, rule.min_score)
    length = np.linalg.norm(forward, axis=1)
    cost: NDArray[np.float64] = np.zeros((len(states), times))
    side: NDArray[np.float64] = np.zeros((len(states), times, 2))
    points: NDArray[np.float64] = np.zeros((len(states), times, len(TORSO), 3))
    for s, state in enumerate(states):
        named = np.where(state[:, None, None, None], uv[:, :, [1, 0, 3, 2]], uv)
        points[s] = triangulate(cameras, named, present & enough)
        worst: NDArray[np.float64] = np.zeros(times)
        for camera, target, h in zip(cameras, named, height, strict=True):
            drawn = camera.project(points[s].reshape(-1, 3))[0].reshape(times, -1, 2)
            error = np.linalg.norm(drawn - target, axis=-1).mean(1)
            worst = np.maximum(worst, np.where(h > 0, error / np.maximum(h, 1e-9), 0))
        across = (points[s][:, [0, 2]] - points[s][:, [1, 3]]).mean(1)[:, :2]
        side[s] = across / np.maximum(np.linalg.norm(across, axis=1), 1e-9)[:, None]
        # A person whose left is +a faces a x z.
        facing = side[s][:, 1] * forward[:, 0] - side[s][:, 0] * forward[:, 1]
        against = (
            -facing / np.maximum(length, 1e-9) * np.minimum(length / rule.bend_m, 1)
        )
        cost[s] = np.minimum(worst / rule.agree_torso, rule.most)
        cost[s] += rule.knees * against.clip(0)
        cost[s] = np.where(enough, cost[s], 0)
        cost[s] += rule.exchange * (share * state[:, None]).sum(0)
    steps: NDArray[np.float64] = np.repeat(
        rule.change * (states[:, None] != states[None]).sum(-1)[None], times - 1, 0
    )
    turned = (1 - np.einsum("atx,btx->tab", side[:, :-1], side[:, 1:])) / 2
    steps += rule.turn * turned * (enough[1:] & enough[:-1])[:, None, None]
    before, after = cost.copy(), cost.copy()
    for t in range(1, times):
        before[:, t] += (before[:, t - 1, None] + steps[t - 1]).min(0)
    for t in range(times - 2, -1, -1):
        after[:, t] += (steps[t] + after[:, t + 1]).min(1)
    # The cost of the best course of the whole clip through every state at every time.
    through = before + after - cost
    best = through.argmin(0)
    now = np.arange(times)
    moved = np.linalg.norm(points - points[best, now], axis=-1).max(-1) > rule.apart_m
    margin = np.where(moved, through - through[best, now], np.inf).min(0)
    undecided = ~present.all(0) | (margin < rule.margin)
    close = moved & (through - through[best, now] < rule.margin)
    doubtful: Rows = np.full(times, -1, np.int64)
    turn: NDArray[np.float64] = np.zeros(times)
    for v in range(views):
        other = best ^ (1 << (views - 1 - v))  # the same state but for view v
        alone = close[other, now] & (close.sum(0) == 1) & present.all(0)
        cosine = (side[other, now] * side[best, now]).sum(-1).clip(-1, 1)
        doubtful[alone], turn[alone] = v, np.degrees(np.arccos(cosine[alone]))
    return Decision(states[best].T & present, undecided, margin, doubtful, turn)


def gaps(keypoints: NDArray[np.float64]) -> NDArray[np.float64]:
    """[...,17,3] -> [...,6] torso heights between left and right of each of ``PAIRS``."""
    uv = keypoints[..., :2]
    torso = uv[..., [5, 6], :].mean(-2) - uv[..., [11, 12], :].mean(-2)
    height = np.maximum(np.linalg.norm(torso, axis=-1), 1e-9)
    left, right = (list(side) for side in zip(*PAIRS, strict=True))
    apart = np.linalg.norm(uv[..., left, :] - uv[..., right, :], axis=-1)
    result: NDArray[np.float64] = apart / height[..., None]
    return result


def side_on(
    decision: Decision,
    keypoints: NDArray[np.float64],
    views: Sequence[int],
    rule: SideOn = SIDE_ON,
) -> tuple[Rows, NDArray[np.bool_]]:
    """Which of ``views`` has no left and right at each undecided time, -1 for none.

    Also [time,17] the joints that lie too far apart in it to share one middle. They
    stay unknown. ``views`` must leave a pair of cameras that fixes the depth.
    """
    times = np.arange(keypoints.shape[1])
    wide = gaps(keypoints[decision.doubtful, times]) > rule.gap
    torso = [PAIRS.index((5, 6)), PAIRS.index((11, 12))]
    found = (
        np.isin(decision.doubtful, list(views))
        & (decision.turn_deg <= rule.turn_deg)
        & ~wide[:, torso].any(1)
    )
    unknown: NDArray[np.bool_] = np.zeros((len(times), 17), bool)
    unknown[:, np.array(PAIRS)] = (wide & found[:, None])[..., None]
    return np.where(found, decision.doubtful, -1), unknown


def without_sides(keypoints: NDArray[np.float32]) -> NDArray[np.float32]:
    """[N,17,3] with both joints of every pair at their middle, and the lower score."""
    other = keypoints[:, OTHER]
    result: NDArray[np.float32] = (keypoints + other) / np.float32(2)
    result[..., 2] = np.minimum(keypoints[..., 2], other[..., 2])
    return result


@dataclass(frozen=True)
class Consistent:
    """``exchange`` [player,view,frame] and ``undecided`` [player,frame] on cam0's clock.

    ``side_on`` [player,frame] is the view that has no left and right there, or -1, and
    ``unknown`` [player,frame,17] the joints that stay unknown with it. ``row``
    [player,view,frame] are the detections that were compared.
    """

    views: Views
    exchange: NDArray[np.bool_]
    undecided: NDArray[np.bool_]
    side_on: Rows
    unknown: NDArray[np.bool_]
    row: Rows


def on_reference_frames(rows: Rows, shift: Rows) -> Rows:
    """[...,view,own frame] detections -> [...,view,frame of cam0], -1 outside."""
    frames = rows.shape[-1]
    own = np.arange(frames) + shift[:, None]
    inside = (own >= 0) & (own < frames)
    index = np.broadcast_to(np.where(inside, own, 0), rows.shape)
    result: Rows = np.where(inside, np.take_along_axis(rows, index, -1), -1)
    return result


def consistent(
    views: Views,
    chosen: Rows,
    shift: Rows,
    small: Sequence[Sequence[int]],
    rule: Rule = RULE,
) -> Consistent:
    """The same detections with consistent sides.

    ``chosen`` [player,view,own frame] comes from each camera alone. ``shift`` is the
    whole number of frames from cam0's clock to each view's. ``small`` names, for each
    player, the views that may be ``side_on``.
    """
    keypoints = [pose.keypoints.copy() for pose in views.poses]
    compared = on_reference_frames(chosen, shift)
    exchange, undecided, sideways, unknown = [], [], [], []
    for row, candidates in zip(compared, small, strict=True):
        points = np.stack(
            [
                np.where(r[:, None, None] >= 0, pose.keypoints[r], 0).astype(np.float64)
                for pose, r in zip(views.poses, row, strict=True)
            ]
        )
        present = (row >= 0) & (points[:, :, TORSO, 2] >= rule.min_score).all(-1)
        decision = decide(views.cameras, points, present, rule)
        for v, pose in enumerate(views.poses):
            index = row[v, decision.exchange[v]]
            keypoints[v][index] = pose.keypoints[index][:, OTHER]
        exchange.append(decision.exchange)
        undecided.append(decision.undecided)
        view, joints = side_on(decision, points, candidates)
        sideways.append(view)
        unknown.append(joints)
    poses = tuple(
        replace(pose, keypoints=k)
        for pose, k in zip(views.poses, keypoints, strict=True)
    )
    return Consistent(
        replace(views, poses=poses),
        np.stack(exchange),
        np.stack(undecided),
        np.stack(sideways),
        np.stack(unknown),
        compared,
    )
