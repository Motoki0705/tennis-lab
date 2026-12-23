"""The position-only answer comes from training counts of the same camera."""

import numpy as np
import pytest

from src.tasks.ball_detection.evaluation.top_point import position_prior
from src.tasks.ball_detection.evaluation.top_point.cases import Case


def case(clip: str, camera: str, xy) -> Case:
    points = np.array(xy, float)
    return Case(clip, camera, np.arange(len(points)) * 2, points, "0" * 64, 2 * len(points), 60.0)


NAN = [np.nan, np.nan]


def test_each_camera_answers_the_centre_of_its_most_frequent_cell():
    train = (
        case("t0", "cam0", [[45, 5], [79.4, 38], [500, 500], NAN]),  # column 1, row 0 twice
        case("t1", "cam0", [[79.6, 5], [60, -3]]),  # column 2; the last one is outside
        case("t0", "cam1", [[1919, 1079], NAN]),
    )
    answers = dict((c.camera, p) for c, p in position_prior.predict(
        train, (case("v", "cam0", [NAN, [1, 1]]), case("v", "cam1", [[1, 1]]))
    ))
    # 48 columns of 40 px and 28 rows of 1080/28 px, with pixel centres at integers.
    np.testing.assert_allclose(answers["cam0"].xy, [[59.5, 1080 / 56 - 0.5]] * 2)
    np.testing.assert_allclose(answers["cam1"].xy, [[1899.5, 1080 - 1080 / 56 - 0.5]])
    assert answers["cam0"].score[0] == pytest.approx(2 / 4)
    described = position_prior.describe(train)
    assert (described["train_points"], described["train_points_outside_image"]) == (5, 1)


def test_first_cell_wins_a_tie_and_an_empty_camera_stops():
    centre, _ = position_prior.most_frequent_cell([case("t", "cam0", [[1000, 1000], [5, 5]])])
    np.testing.assert_allclose(centre, [19.5, 1080 / 56 - 0.5])
    with pytest.raises(ValueError, match="No observed"):
        position_prior.most_frequent_cell([case("t", "cam0", [NAN])])
