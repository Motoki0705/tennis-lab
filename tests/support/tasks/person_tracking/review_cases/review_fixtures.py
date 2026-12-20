from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from src.tasks.person_tracking.review.model import ReviewSequence
from tests.support.tasks.person_tracking.review import (
    campaign_fixture as campaign_fixture,
)


class SolidFrames:
    def read(self, frame: int) -> NDArray[np.uint8]:
        return np.full((48, 64, 3), frame * 30, np.uint8)


def sample(*, synthetic: bool = False) -> ReviewSequence:
    observed = np.array([[True, True, False, True]], bool)
    # Garbage outside the real-observation mask must never become a visible box.
    boxes = np.tile(np.array([1, 2, 13, 27], np.float32), (1, 4, 1))
    selected = observed.copy()
    interval = {
        "raw_track_id": 3,
        "start_frame": 0,
        "stop_frame": 4,
        "role": "player",
        "player_id": "player_1",
        "evidence_frames": [0, 3],
        "reason": "A reviewed interval spanning a saved observation gap",
    }
    return ReviewSequence(
        "sample",
        "clip",
        "cam0",
        64,
        48,
        np.arange(4, dtype=np.int32),
        np.array([100, 110, 140, 150], np.int64),
        "1/1000",
        np.array([3], np.int64),
        boxes,
        observed,
        np.array([[0, 1, -1, 2]], np.int64),
        ((3,),),
        boxes.copy() if synthetic else None,
        ~observed if synthetic else None,
        selected,
        None,
        (interval,),
        None,
        {},
        SolidFrames(),
    )
