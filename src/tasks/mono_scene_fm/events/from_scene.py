"""Contacts that are read from a 3D scene alone, in the form that a network says them.

The rule is the one of the diagnosis of 1 January 2027 (``scene_events.py`` there), number
for number. It was fixed before any result of condition D was seen, and no score changes it.
So what a network says of the contacts can be compared with what its scene shows anyway.

The size of a turn is the change of the velocity of the ball that gravity does not explain.
Its kind comes from the scene:

    bounce   lower than 0.35 m, upwards, and the ball keeps its way along the court
    net      within 0.5 m of the net, and lower than 1.2 m
    shot     any other turn with a wrist within 1.5 m; the nearest one is of the hitter
"""

from __future__ import annotations

import numpy as np

from .detections import Said, Vector

LOW, NET, TAPE, ARM = 0.35, 0.5, 1.2, 1.5  # metres
HALF = 10.0  # m/s: a turn that gets the probability 0.5. Only the order matters
NEVER = -20.0  # a logit
GRAVITY = np.array([0, 0, -9.81])


def read_scene(
    seconds: Vector, ball: Vector, wrists: Vector, present: np.ndarray
) -> Said:
    """``ball`` [F,3] and ``wrists`` [F,4,2,3] on the court, ``present`` [F,4]."""
    step = np.gradient(seconds)[:, None]
    bend = np.zeros_like(ball)
    bend[1:-1] = np.diff(ball, 2, axis=0) / step[1:-1] - GRAVITY * step[1:-1]
    # A contact between two frames bends the path at both of them.
    change = bend.copy()
    change[1:-1] += (bend[:-2] + bend[2:]) / 2
    size = np.linalg.norm(change, axis=-1)
    before, after = np.zeros(len(ball)), np.zeros(len(ball))
    before[2:] = ball[1:-1, 1] - ball[:-2, 1]
    after[:-2] = ball[2:, 1] - ball[1:-1, 1]
    apart = np.linalg.norm(wrists - ball[:, None, None], axis=-1).min(2)
    apart = np.where(present, apart, np.inf)
    bounce = (ball[:, 2] <= LOW) & (change[:, 2] > 0) & (before * after > 0)
    net = ~bounce & (np.abs(ball[:, 1]) <= NET) & (ball[:, 2] <= TAPE)
    shot = ~bounce & ~net & (apart.min(1) <= ARM)
    logits = np.full((len(ball), 3), NEVER)
    for kind, here in enumerate((shot, bounce, net)):
        logits[here, kind] = np.log(np.maximum(size[here], 1e-6) / HALF)
    return Said(seconds, logits, -apart)
