"""Where the observations of a clip leave room for an unseen serve or score."""

from __future__ import annotations

import numpy as np
import pytest

from src.tennis_scene.analytics.geometry import BallTrajectory, GeometryEvent
from src.tennis_scene.analytics.point_outcome.sequence.hypotheses import (
    _gaps_after_contacts,
    _has_gap,
)
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    ClipObservation,
)

_FRAMES = 60
_SERVE = GeometryEvent("serve", 20, "shot", "serve_overhead", 1.0, 1, "certain")


@pytest.mark.parametrize(
    ("missing_from", "shared", "slot"),
    [(57, 57, None), (57, None, 57), (55, 57, 55), (60, None, None)],
    ids=["footage-ends", "ball-lost", "ball-lost-before-the-end", "observed"],
)
def test_only_a_ball_lost_within_the_shared_footage_leaves_room_for_an_unseen_score(
    missing_from: int, shared: int | None, slot: int | None
) -> None:
    valid = np.arange(_FRAMES) < missing_from
    track = BallTrajectory(np.zeros((_FRAMES, 3)), valid, 30.0, valid, shared_frames=shared)
    clip = ClipObservation("match/clip", 0, 1.0, track, (_SERVE,))
    assert _gaps_after_contacts(clip, (0, _FRAMES)) == ({} if slot is None else {_FRAMES: slot})
    assert _has_gap(clip, 0, _FRAMES) == (slot is not None)
    # Nothing shows what happened in the last frames themselves.
    assert _has_gap(clip, 58, _FRAMES) == _has_gap(clip, 0, _FRAMES - 1) == (missing_from < 60)
