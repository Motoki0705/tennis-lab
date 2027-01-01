"""Where in the grids the ball, the hands and the players are, from the labels of a view.

A cell is 16 pixels wide and holds two frames. What the teacher does not know is in no
region but ``all``.
"""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from ..evaluation.body import Motion
from ..events.scores import hands
from ..selfcorrect.contacts import BOUNCE, RATE, SHOT, Known
from ..training.data import Example

Mask: TypeAlias = NDArray[np.bool_]
Vector: TypeAlias = NDArray[np.float64]
CELL, GRID = 16, (28, 48)
REGIONS = ("all", "ball", "hands", "shot", "bounce", "hidden", "background")
NEAR_CONTACT = 2 / 30 + 1e-3  # seconds
FAR = 3  # cells, from any player or the ball to the background


def spread(mask: Mask, cells: int) -> Mask:
    """Also all cells this far away, along the last two axes."""
    found = mask.copy()
    for axis, size in ((-2, GRID[0]), (-1, GRID[1])):
        source = np.moveaxis(found, axis, -1)
        out = source.copy()
        for step in range(1, min(cells, size - 1) + 1):
            out[..., step:] |= source[..., :-step]
            out[..., :-step] |= source[..., step:]
        found = np.moveaxis(out, -1, axis)
    return found


def points(uv: Vector, use: Mask) -> Mask:
    """[F,N,2] pixels to the cells [F,28,48] that hold one of them."""
    column, row = (np.floor((uv[..., i] + 0.5) / CELL).astype(int) for i in (0, 1))
    inside = use & (row >= 0) & (row < GRID[0]) & (column >= 0) & (column < GRID[1])
    found: Mask = np.zeros((len(uv), *GRID), bool)
    frame, which = np.nonzero(inside)
    found[frame, row[frame, which], column[frame, which]] = True
    return found


def boxes(uv: Vector) -> Mask:
    """[F,J,2] to the cells of the box around all joints."""
    low, high = (np.floor((f(uv, 1) + 0.5) / CELL) for f in (np.min, np.max))
    rows, columns = (np.arange(n) for n in GRID)
    down = (rows >= low[:, 1, None]) & (rows <= high[:, 1, None])
    right = (columns >= low[:, 0, None]) & (columns <= high[:, 0, None])
    found: Mask = down[:, :, None] & right[:, None]
    return found


def regions(e: Example, motion: Motion, known: Known) -> dict[str, Mask]:
    """[ceil(F/2),28,48] for each. ``motion`` is of the labels."""
    camera, t = e.camera(), e.teacher
    slots = np.array(e.player_slots or (True,) * 4)
    has_ball, posed = t["ball_weight"] > 0, (t["player_weight"] > 0) & slots

    def seen(xyz: Vector) -> tuple[Vector, Mask, Vector]:
        uv, front = camera.project(xyz)
        depth = (xyz.astype(np.float64) @ camera.rotation.T + camera.translation)[
            ..., 2
        ]
        return uv, front, depth

    ball_uv, front, ball_depth = seen(motion.ball)
    has_ball = has_ball & front
    joints_uv, front, _ = seen(motion.relative + motion.pelvis[..., None, :])
    posed = posed & front.all(-1)
    _, _, depth = seen(motion.pelvis)
    hands_uv, _, _ = seen(hands(motion))

    ball = spread(points(ball_uv[:, None], has_ball[:, None]), 1)
    grip = points(
        hands_uv.reshape(e.frames, -1, 2), np.repeat(posed, hands_uv.shape[2], 1)
    )
    bodies = np.stack([boxes(joints_uv[:, i]) for i in range(4)], 1)
    bodies &= posed[..., None, None]
    # Of the ball itself, not of its cell: is it in the box of the joints of a player?
    low, high = joints_uv.min(2), joints_uv.max(2)
    behind = posed & (ball_depth[:, None] > depth) & has_ball[:, None]
    behind &= ((ball_uv[:, None] >= low) & (ball_uv[:, None] <= high)).all(-1)
    hidden = (bodies.sum(1) >= 2) | (ball & behind.any(1)[:, None, None])

    time = t["cam0_frame"].astype(np.float64) / RATE
    found = dict(ball=ball, hands=spread(grip, 1), hidden=hidden)
    for name, kind in (("shot", SHOT), ("bounce", BOUNCE)):
        at = [c.seconds for c in known.contacts if c.kind == kind]
        near = np.zeros(e.frames, bool)
        for seconds in at:
            near |= np.abs(time - seconds) <= NEAR_CONTACT
        found[name] = ball & near[:, None, None]
    everything = has_ball & np.logical_and.reduce(posed | ~slots, 1)
    taken = spread(bodies.any(1) | ball, FAR - 1)
    found["background"] = ~taken & everything[:, None, None]

    def grids(mask: Mask, whole: bool = False) -> Mask:
        pairs = np.concatenate((mask, mask[-1:] if len(mask) % 2 else mask[:0]))
        pairs = pairs.reshape(-1, 2, *GRID)
        join = np.logical_and if whole else np.logical_or
        joined: Mask = join.reduce(pairs, 1)
        return joined

    result = {k: grids(v, k == "background") for k, v in found.items()}
    return {"all": np.ones_like(result["ball"])} | result
