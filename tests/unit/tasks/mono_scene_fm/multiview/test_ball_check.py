"""The projected 3D ball as the judge of the 2D ball inputs."""

import numpy as np
import pytest

from src.tasks.mono_scene_fm.multiview.ball_check import count, projected


def test_each_counted_time_falls_into_one_class() -> None:
    uv: np.ndarray = np.full((6, 2), 100.0)
    # On the edge of a hit, just past it, on the edge of near, far, missing, not counted.
    found = np.array(
        [
            [108, 100, 0.9, 1],
            [108.5, 100, 0.9, 1],
            [100, 116, 0.9, 1],
            [300, 100, 0.9, 1],
            [0, 0, 0, 0],
            [100, 100, 0.9, 1],
        ]
    )
    result = count(found, uv, np.array([1, 1, 1, 1, 1, 0], bool))
    assert result == dict(times=5, hit=1, near=2, far=1, missing=1)


@pytest.mark.parametrize(("camera", "half_turn"), [("cam0", False), ("cam2", True)])
def test_times_count_in_play_with_a_valid_ball_inside_the_picture(
    camera: str, half_turn: bool
) -> None:
    v = int(camera[-1])
    frames = 12
    # The camera looks along +Y from 20 m behind the middle, in its own court frame.
    table = dict(
        frame=np.arange(0, frames, 2),
        K=np.array([[400.0, 0, 384], [0, 400, 224], [0, 0, 1]]),
        R=np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]),
        t=np.array([0.0, 2, 20]),
        half_turn=np.array(half_turn),
    )
    ball = dict(
        ball_3d=np.full((3, frames, 3), np.nan, np.float32),
        valid=np.zeros((3, frames), bool),
        observed=np.zeros((3, 3, frames), bool),
        view_frame=np.zeros((3, 3, frames)),
    )
    ball["ball_3d"][v] = [1.0, 0.0, 2.0]
    ball["ball_3d"][v, 6] = [40.0, 0.0, 2.0]  # Outside the picture.
    ball["valid"][v] = True
    ball["valid"][v, 4] = False
    ball["observed"][v, v, 8] = True
    # This view runs three frames of cam0 late: frames 0 and 10 fall outside the point.
    ball["view_frame"][v, 0] = np.arange(frames) + 3
    points = [dict(release=dict(frame=5), end_frame=11)]
    result = projected(dict(camera=camera), table, ball, points)
    assert result["counted"].tolist() == [False, True, False, False, True, False]
    assert result["annotated"].tolist() == [False] * 4 + [True, False]
    # 1 m to the right of the middle, 20 m away. The opposite camera sees it on the left.
    x = 384 + (-20 if half_turn else 20)
    assert result["uv"][1].tolist() == pytest.approx([x, 224])
