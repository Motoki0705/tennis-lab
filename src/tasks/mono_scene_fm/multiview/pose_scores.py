"""The lowest scores of 2D joints that count, for every pose model of the 3D teacher.

A score means something else in every pose model. A model without values here stops the
run, so register one only after its values were decided on data. The input of one camera
alone has its own rules (``skeletons.py``).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class JointScores:
    torso: float  # each of shoulders and hips, before the views are compared
    joint: float  # one joint in the triangulation
    strong: float  # a joint that may stand for a view while the views are matched


# ``model_identity`` of the stored poses: ViTPose-H, FP16, flip test.
VITPOSE_H = "aec5ddd8eb522473d4937965efdd606f917405b31b79de236fb2814f8999da17"
REGISTERED = {VITPOSE_H: JointScores(torso=0.25, joint=0.15, strong=0.55)}


def joint_scores(identities: Iterable[str]) -> tuple[str, JointScores]:
    """The one pose model of all the views and its scores."""
    found = set(identities)
    if len(found) != 1:
        raise ValueError(f"Expected one pose model for all the views: {sorted(found)}")
    (identity,) = found
    if identity not in REGISTERED:
        raise ValueError(f"No joint scores are registered for pose model {identity}")
    return identity, REGISTERED[identity]
