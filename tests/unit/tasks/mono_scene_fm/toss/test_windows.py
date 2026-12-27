"""Hand identity, absolute timeline, crossing, visibility and rise boundaries."""

import numpy as np
import pytest

from src.tasks.mono_scene_fm.configuration.generation import TossSettings
from src.tasks.mono_scene_fm.generate_dataset.inputs import Arrays
from src.tasks.mono_scene_fm.toss.windows import estimate, window


def _motion(hand: int) -> Arrays:
    ball = np.zeros((12, 3))
    ball[:, 2] = np.arange(12) * 0.06
    wrists = np.zeros((2, 12, 17, 3))
    wrists[1, :, 9:11, 2] = ball[:, 2, None]
    wrists[1, :, 9:11, 0] = 0.7
    wrists[1, :, hand, 0] = [
        0.1,
        0.1,
        0.1,
        0.28,
        0.29,
        0.22,
        0.34,
        0.41,
        0.46,
        0.47,
        0.5,
        0.6,
    ]
    return dict(
        ball_3d=ball,
        ball_3d_valid=np.ones(12, bool),
        player_kp_3d=wrists,
        player_kp_3d_vis=np.ones((2, 12, 17), bool),
    )


@pytest.mark.parametrize("hand", [9, 10])
def test_first_strict_crossing_in_original_frames(hand: int) -> None:
    a = _motion(hand)
    hit = estimate(a, 1, 2, 11)
    assert (hit.frame, hit.wrist) == (4, hand)
    a["player_kp_3d_vis"][1, 4, hand] = False
    assert estimate(a, 1, 2, 11).frame == 6
    assert estimate(a, 1, 2, 10).frame is None  # f10 is the serve, not evidence


def test_no_gap_from_missing_or_ambiguous_observations() -> None:
    a = _motion(9)
    a["player_kp_3d_vis"][1, :, 10] = False
    assert estimate(a, 1, 2, 11).frame is None
    a = _motion(9)
    a["player_kp_3d"][1, :, 10, 0] = a["player_kp_3d"][1, :, 9, 0] + 0.09
    assert estimate(a, 1, 2, 11).wrist is None
    a = _motion(9)
    a["ball_3d_valid"][8] = False
    assert estimate(a, 1, 2, 11).frame is None
    a = _motion(9)
    a["ball_3d"][7, 2] = a["ball_3d"][6, 2]
    assert estimate(a, 1, 2, 11).frame is None
    a = _motion(9)
    a["ball_3d"][:, 2] = np.arange(12) * 0.039
    assert estimate(a, 1, 2, 11).frame is None


def test_windows_stay_inside_original_pre_serve_video() -> None:
    cfg = TossSettings()
    assert window(12, 132, 60, cfg) == list(range(52, 69))
    assert window(0, 8, 3, cfg) == list(range(8))
    assert window(12, 132, None, cfg) == list(range(12, 130, 3))
    assert window(12, 132, 60, cfg, retry=True) == list(range(12, 131, 2))
    with pytest.raises(ValueError):
        window(0, 0, None, cfg)
