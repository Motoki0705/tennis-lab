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
# The same weights, crop, FP16 and flip test in a TensorRT engine: the stored skeletons of
# match_001. On the same pictures (clip_063, 157,964 joints) the two scores differ by 0.009
# at the median and 0.042 at the 95th percentile, without a bias. The shares of the joints
# above 0.15, 0.25 and 0.55 agree within 0.1 points, so the values are the same.
VITPOSE_H_TENSORRT = "4ce7d2966081937aa2f95f5ca082b0d5e1b76f26f5d0b98921a8b0481e4c6763"
# RTMPose-X in TensorRT, the pose model of ``match_pipeline``. As many joints are wrong
# at 0.34 as at 0.55 of ViTPose-H, on the even clips of match_007. There the players that
# were found are the same for every value from 0.34 to 0.55.
RTMPOSE_X = "2758d98c05063e5115a2feac9f530c1f50a40bfd072e8039fb2799c3c105a401"
REGISTERED = {
    VITPOSE_H: JointScores(torso=0.25, joint=0.15, strong=0.55),
    VITPOSE_H_TENSORRT: JointScores(torso=0.25, joint=0.15, strong=0.55),
    RTMPOSE_X: JointScores(torso=0.25, joint=0.15, strong=0.34),
}


def joint_scores(identities: Iterable[str]) -> tuple[str, JointScores]:
    """The one pose model of all the views and its scores."""
    found = set(identities)
    if len(found) != 1:
        raise ValueError(f"Expected one pose model for all the views: {sorted(found)}")
    (identity,) = found
    if identity not in REGISTERED:
        raise ValueError(f"No joint scores are registered for pose model {identity}")
    return identity, REGISTERED[identity]
