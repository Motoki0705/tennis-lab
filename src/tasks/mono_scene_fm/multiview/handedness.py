"""Which views name the left and right joints of a player the wrong way round.

The 2D pose model often takes a small player for one seen from the other side. One
such view folds the triangulated body, or keeps the views from being matched at all.
For the teacher only, the agreement of the views, the way the knees bend and the
turning of the body over time decide which views to exchange. A time at which another
answer is almost as good, and would move the body, is undecided and leaves the teacher.
So is every time with less than three views: two of them fit almost any naming.

A body cannot turn its shoulders against its hips. A pose model that sees a player from
the side may still name them so within one skeleton, and exchanging the whole view does
not help. ``players`` finds such a time in its joints (:func:`folded`) and calls it
undecided too. The body model still reads the names of that time.

Only shoulders and hips are compared between views, so the reprojection of arms and
legs stays an open check. The single-view input of the scene model keeps its errors.
"""

from __future__ import annotations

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
SAME_BOX = 0.5
VIEWS = 3  # that have to show the torso, for names that can be told


@dataclass(frozen=True)
class Rule:
    """Costs are in units of one ``agree_torso`` of disagreement between the views.

    ``min_score`` of the four torso joints belongs to the pose model
    (:mod:`.pose_scores`).
    """

    min_score: float
    agree_torso: float = 0.1  # torso heights
    most: float = 3.0  # limit of the disagreement cost
    exchange: float = 1.0  # exchanging every view, shared out by size in the picture
    turn: float = 4.0  # turning the body round between two frames
    change: float = 0.1  # changing one view between two frames
    knees: float = 1.0  # facing against knees that bend by ``bend_m`` or more
    bend_m: float = 0.06
    margin: float = 1.0  # another answer closer than this is a tie ...
    apart_m: float = 0.1  # ... if it moves a torso joint by more than this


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


def folded(joints: NDArray[np.floating], valid: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """[...]: more than 90 degrees from the shoulders to the hips, seen from above.

    ``joints`` [...,17,3] in metres of the court and ``valid`` [...,17].
    """
    across = joints[..., [5, 11], :2] - joints[..., [6, 12], :2]
    told = valid[..., TORSO].all(-1)
    result: NDArray[np.bool_] = told & (across.prod(-2).sum(-1) < 0)
    return result


@dataclass(frozen=True)
class Decision:
    exchange: NDArray[np.bool_]  # [view,time]
    undecided: NDArray[np.bool_]  # [time]
    margin: NDArray[np.float64]  # [time] to the closest answer that moves the body
    worst: NDArray[np.float64]  # [time] torso heights, the view that fits worst


def decide(
    cameras: tuple[PinholeCamera, ...],
    keypoints: NDArray[np.float64],
    present: NDArray[np.bool_],
    rule: Rule,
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
    apart: NDArray[np.float64] = np.zeros((len(states), times))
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
        apart[s] = worst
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
    undecided = (present.sum(0) < VIEWS) | (margin < rule.margin)
    return Decision(states[best].T & present, undecided, margin, apart[best, now])


@dataclass(frozen=True)
class Consistent:
    """``exchange`` [player,view,frame] and ``undecided`` [player,frame] on cam0's clock."""

    views: Views
    exchange: NDArray[np.bool_]
    undecided: NDArray[np.bool_]


def on_reference_frames(rows: Rows, shift: Rows) -> Rows:
    """[...,view,own frame] detections -> [...,view,frame of cam0], -1 outside."""
    frames = rows.shape[-1]
    own = np.arange(frames) + shift
    inside = (own >= 0) & (own < frames)
    index = np.broadcast_to(np.where(inside, own, 0), rows.shape)
    result: Rows = np.where(inside, np.take_along_axis(rows, index, -1), -1)
    return result


def torsos(
    views: Views, row: Rows, rule: Rule
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """[view,time,17,3] of the detections ``row`` [view,time], and whether they count."""
    points = np.stack(
        [
            np.where(r[:, None, None] >= 0, pose.keypoints[r], 0).astype(np.float64)
            for pose, r in zip(views.poses, row, strict=True)
        ]
    )
    return points, (row >= 0) & (points[:, :, TORSO, 2] >= rule.min_score).all(-1)


def consistent(
    views: Views,
    chosen: Rows,
    shift: Rows,
    rule: Rule,
) -> Consistent:
    """The same detections with consistent sides.

    ``chosen`` [player,view,own frame] comes from each camera alone. ``shift``
    [view,frame] are the whole frames from cam0's clock to each view's.
    """
    keypoints = [pose.keypoints.copy() for pose in views.poses]
    exchange, undecided = [], []
    for row in on_reference_frames(chosen, shift):
        points, present = torsos(views, row, rule)
        decision = decide(views.cameras, points, present, rule)
        for v, pose in enumerate(views.poses):
            index = row[v, decision.exchange[v]]
            keypoints[v][index] = pose.keypoints[index][:, OTHER]
        exchange.append(decision.exchange)
        undecided.append(decision.undecided)
    poses = tuple(
        replace(pose, keypoints=k)
        for pose, k in zip(views.poses, keypoints, strict=True)
    )
    return Consistent(
        replace(views, poses=poses), np.stack(exchange), np.stack(undecided)
    )
