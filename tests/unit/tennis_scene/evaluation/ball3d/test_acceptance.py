import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.evaluation.ball3d.acceptance import (
    AcceptanceStage,
    first_acceptance_losses,
)


def test_view_and_frame_losses_follow_different_first_failures() -> None:
    top, score, gate, consensus, loess = np.ones((5, 3, 7), bool)
    top[0, :2] = False
    top[1, 0] = score[0, 1] = False
    score[1, 1] = score[0, 2] = gate[1, 2] = False
    gate[0, 3] = consensus[1, 3] = False
    consensus[0, 4] = loess[1, 4] = loess[1, 5] = False
    candidate: NDArray[np.bool_] = np.ones((3, 7), bool)
    candidate[[0, 2], 5] = False
    candidate[1, 6] = False
    result = first_acceptance_losses(
        candidate,
        top_score=top,
        score_threshold=score,
        linear_gate=gate,
        consensus=consensus,
        loess=loess,
    )

    a = AcceptanceStage
    np.testing.assert_array_equal(
        result.pair_stage,
        [
            a.TOP_SCORE,
            a.SCORE_THRESHOLD,
            a.LINEAR_GATE,
            a.CONSENSUS,
            a.LOESS,
            a.NONE,
            a.NONE,
        ],
    )
    np.testing.assert_array_equal(
        result.view_stage,
        [
            [
                a.TOP_SCORE,
                a.TOP_SCORE,
                a.SCORE_THRESHOLD,
                a.LINEAR_GATE,
                a.CONSENSUS,
                a.NONE,
                a.NONE,
            ],
            [
                a.TOP_SCORE,
                a.SCORE_THRESHOLD,
                a.LINEAR_GATE,
                a.CONSENSUS,
                a.LOESS,
                a.LOESS,
                a.NONE,
            ],
            [a.NONE, a.NONE, a.NONE, a.NONE, a.NONE, a.NONE, a.NONE],
        ],
    )
    np.testing.assert_array_equal(
        result.accepted,
        [
            [0, 0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 0, 1],
        ],
    )
