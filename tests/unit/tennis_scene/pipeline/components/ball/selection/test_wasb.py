from dataclasses import replace

import numpy as np

from src.tennis_scene.pipeline.components.ball.selection.contracts import (
    SelectionReason,
)
from src.tennis_scene.pipeline.components.ball.selection.wasb import select_wasb
from tests.support.tennis_scene.ball_selection import (
    selector_config,
    synthetic_candidates,
)


def test_wasb_initializes_and_uses_real_time_across_one_missing_frame() -> None:
    times = np.array([0., .01, .05, .06, .07, .4])
    # Earlier and latest velocities are 100 and 200 px/s, and their midpoints
    # are 25ms apart. The next estimate advances 8px over 20ms from x=13.
    xy = np.zeros((6, 8, 2))
    xy[:, 0] = [[4, 32], [5, 32], [13, 32], [0, 0], [17, 32], [55, 46]]
    xy[4, 1] = [21, 32]
    scores = np.zeros((6, 8))
    scores[:, 0] = [.91, .91, .91, 0, .98, .99]
    scores[4, 1] = .71
    config = replace(selector_config("wasb", 8).wasb, radius_diagonal=.001)
    for k, selected_at_four, fourth_reason in (
        (1, -1, SelectionReason.WASB_GATE_REJECTED),
        (8, 1, SelectionReason.WASB_GATE_ACCEPTED),
    ):
        result = select_wasb(synthetic_candidates(xy[:, :k], scores[:, :k]), times, (640, 480), config)
        assert result.indices.tolist() == [0, 0, 0, -1, selected_at_four, 0]
        assert result.reason.tolist() == [
            SelectionReason.WASB_INITIALIZED, SelectionReason.WASB_INITIALIZED, SelectionReason.WASB_INITIALIZED,
            SelectionReason.NO_CANDIDATE, fourth_reason, SelectionReason.WASB_REACQUIRED,
        ]
        assert result.track_start is not None
        assert np.flatnonzero(result.track_start).tolist() == [0, 5]
