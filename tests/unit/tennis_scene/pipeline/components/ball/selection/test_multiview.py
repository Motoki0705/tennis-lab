from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.pipeline.components.ball.selection.multiview import (
    MultiviewCandidates,
    MultiviewSelectionConfig,
    _Hypotheses,
    _pair_hypotheses,
    _rank_batch,
    select_multiview_candidates,
)
from src.utils.geometry.triangulation import PinholeCamera

SIZE = (320, 180)
K = np.array([[100.0, 0.0, 160.0], [0.0, 80.0, 90.0], [0.0, 0.0, 1.0]])
CAMERAS = tuple(
    PinholeCamera(name, K, np.eye(3), np.array(translation))
    for name, translation in (
        ("a", (1.0, 0.0, 0.0)),
        ("b", (-1.0, 0.0, 0.0)),
        ("c", (0.0, 1.0, 0.0)),
    )
)
SEED_UV_PX = np.array(
    [[[[180, 92.8]], [[180, 93]]], [[[140, 87.2]], [[140, 87]]]], np.float32
)


def _candidates(
    cameras: tuple[PinholeCamera, ...],
    uv_px: NDArray[np.float32],
    *,
    size: tuple[int, int] = SIZE,
    scores: NDArray[np.float32] | None = None,
    valid: NDArray[np.bool_] | None = None,
) -> MultiviewCandidates:
    shape = uv_px.shape[:-1]
    return MultiviewCandidates(
        tuple(camera.camera_id for camera in cameras),
        size,
        uv_px,
        np.full(shape, 0.8, np.float32) if scores is None else scores,
        np.ones(shape, bool) if valid is None else valid,
    )


def _project(
    cameras: tuple[PinholeCamera, ...],
    positions: NDArray[np.float64],
) -> NDArray[np.float32]:
    return np.stack([camera.project(positions)[0] for camera in cameras]).astype(
        np.float32
    )


def test_multiview_support_prefers_a_lower_rank_and_enforces_the_view_axis() -> None:
    candidate = MultiviewCandidates(
        ("a", "b", "c"),
        SIZE,
        np.array(
            [
                [[[60, 50], [190, 74]]],
                [[[90, 110], [150, 74]]],
                [[[170, 20], [170, 90]]],
            ],
            np.float32,
        ),
        np.tile(np.array([0.85, 0.35], np.float32), (3, 1, 1)),
        np.ones((3, 1, 2), bool),
    )
    cfg = MultiviewSelectionConfig(0.35, 3)
    time = np.array([3.5])
    chosen = select_multiview_candidates(candidate, CAMERAS, time, cfg)
    np.testing.assert_array_equal(chosen[:, 0], [1, 1, 1])
    partial = candidate.valid.copy()
    partial[2, 0, 1] = False
    np.testing.assert_array_equal(
        select_multiview_candidates(
            replace(candidate, valid=partial), CAMERAS, time, cfg
        )[:, 0],
        [-1, -1, -1],
    )
    with pytest.raises(ValueError, match="camera order"):
        select_multiview_candidates(candidate, CAMERAS[::-1], time, cfg)


def test_temporal_support_uses_elapsed_seconds_and_rejects_isolated_peaks() -> None:
    positions = np.array(
        [
            [[4.0, 0.0, 6.0], [0.2, 0.0, 5.0]],
            [[4.0, 0.0, 6.0], [0.5, 0.0, 5.0]],
            [[4.0, 0.0, 6.0], [0.9, 0.0, 5.0]],
        ]
    )
    valid: NDArray[np.bool_] = np.ones((3, 3, 2), bool)
    valid[:, [0, 2], 0] = False
    candidates = MultiviewCandidates(
        ("a", "b", "c"),
        SIZE,
        np.stack([camera.project(positions)[0] for camera in CAMERAS]).astype(
            np.float32
        ),
        np.tile(np.array([0.90, 0.30], np.float32), (3, 3, 1)),
        valid,
    )
    config = MultiviewSelectionConfig(0.2, 3, temporal_support=True)
    times = np.array([9.0, 9.02, 9.04])
    independent = select_multiview_candidates(
        candidates, CAMERAS, times, replace(config, temporal_support=False)
    )
    np.testing.assert_array_equal(independent, np.tile([1, 0, 1], (3, 1)))
    temporal = select_multiview_candidates(candidates, CAMERAS, times, config)
    np.testing.assert_array_equal(temporal, np.ones((3, 3), np.int64))
    fast = select_multiview_candidates(
        candidates, CAMERAS, np.array([9.0, 9.001, 9.002]), config
    )
    np.testing.assert_array_equal(fast, np.full((3, 3), -1, np.int64))


def test_selects_only_seeds_with_at_least_one_degree_between_rays() -> None:
    # A 10 cm baseline gives about 1.15° at 5 m and 0.95° at 6 m.
    # Both intersections lie inside the court and in front of both cameras.
    cameras = (
        PinholeCamera("left", K, np.eye(3), np.array([0.05, 0.0, 0.0])),
        PinholeCamera("right", K, np.eye(3), np.array([-0.05, 0.0, 0.0])),
    )
    positions = np.array([[[0.0, 0.0, 5.0]], [[0.0, 0.0, 6.0]]])
    candidates = _candidates(cameras, _project(cameras, positions))

    selected = select_multiview_candidates(
        candidates,
        cameras,
        np.array([0.0, 1.0]),
        MultiviewSelectionConfig(0.2, 2),
    )

    np.testing.assert_array_equal(selected, [[0, -1], [0, -1]])


@pytest.mark.parametrize(
    ("axis", "coordinates"),
    [
        pytest.param(0, [-40.01, -39.99, 39.99, 40.01], id="court-x"),
        pytest.param(1, [-40.01, -39.99, 39.99, 40.01], id="court-y"),
        pytest.param(2, [-0.21, -0.19, 19.99, 20.01], id="height"),
    ],
)
def test_selects_only_points_inside_court_bounds(
    axis: int, coordinates: list[float]
) -> None:
    # A wide baseline preserves the view angle at the court edges. The cameras
    # translate world z by +5 m, so even the below-court points are in front.
    k = np.array([[25.0, 0.0, 160.0], [0.0, 25.0, 90.0], [0.0, 0.0, 1.0]])
    cameras = (
        PinholeCamera("left", k, np.eye(3), np.array([4.0, 0.0, 5.0])),
        PinholeCamera("right", k, np.eye(3), np.array([-4.0, 0.0, 5.0])),
    )
    positions = np.tile([0.3, -0.7, 10.0], (4, 1))
    positions[:, axis] = coordinates
    candidates = _candidates(cameras, _project(cameras, positions[:, None]))

    selected = select_multiview_candidates(
        candidates,
        cameras,
        np.arange(4, dtype=np.float64),
        MultiviewSelectionConfig(0.2, 2),
    )

    np.testing.assert_array_equal(selected, [[-1, 0, 0, -1], [-1, 0, 0, -1]])


def test_seed_reprojection_limits_use_the_source_image_diagonal() -> None:
    # 640x480 has an 800 px diagonal and an FHD-equivalent 8 px radius of
    # about 2.91 px. The symmetric seed rows are 2.8 px and 3.0 px from y=90.
    cameras = CAMERAS[:2]
    candidates = _candidates(cameras, SEED_UV_PX, size=(640, 480))

    selected = select_multiview_candidates(
        candidates,
        cameras,
        np.array([0.0, 1.0]),
        MultiviewSelectionConfig(0.2, 2),
    )

    np.testing.assert_array_equal(selected, [[0, -1], [0, -1]])


def test_extra_support_cannot_replace_rejected_seed_views() -> None:
    cameras = (*CAMERAS, PinholeCamera("d", K, np.eye(3), np.array([0.0, -1.0, 0.0])))
    # Both extra views agree with the triangulated point near (0, 0, 5) m.
    # On the second frame those two views alone meet the radius and view count.
    extra_px = np.array(
        [[[[160, 106]], [[160, 106]]], [[[160, 74]], [[160, 74]]]], np.float32
    )
    candidates = _candidates(cameras, np.concatenate((SEED_UV_PX, extra_px)))

    hypotheses = _pair_hypotheses(
        candidates.uv_px,
        candidates.scores,
        candidates.valid,
        cameras,
        (0, 1),
        2.9,
        2,
    )

    np.testing.assert_array_equal(hypotheses.frames, [0])
    np.testing.assert_array_equal(hypotheses.slots, [[0, 0, 0, 0]])


@pytest.mark.parametrize(
    ("first_x", "slot"),
    [pytest.param(170.8, 1, id="nearest"), pytest.param(170.0, 0, id="earliest-tie")],
)
def test_extra_view_chooses_nearest_peak_then_saved_order(
    first_x: float, slot: int
) -> None:
    # The two seeds intersect at (0.5, -1, 5) m, or (170, 90) in view c.
    uv = np.array(
        [[[190, 74], [0, 0]], [[150, 74], [0, 0]], [[first_x, 90], [170, 90]]],
        np.float32,
    )[:, None]
    scores = np.array([[0.9, 0], [0.9, 0], [0.85, 0.4]], np.float32)[:, None]
    candidates = _candidates(CAMERAS, uv, scores=scores, valid=scores > 0)

    hypotheses = _pair_hypotheses(
        candidates.uv_px,
        candidates.scores,
        candidates.valid,
        CAMERAS,
        (0, 1),
        1.33,
        3,
    )

    np.testing.assert_array_equal(hypotheses.slots, [[0, 0, slot]])


def test_ranks_more_supporting_views_ahead_of_lower_cost() -> None:
    # Peak 0 agrees in a and b with a high score. Peak 1 has a lower score
    # and exact geometric support in all three views.
    positions = np.array([[[-1.0, 3.0, 5.0], [0.5, -1.0, 5.0]]])
    scores = np.array([[0.95, 0.3], [0.95, 0.3], [0.0, 0.3]], np.float32)[:, None]
    candidates = _candidates(
        CAMERAS, _project(CAMERAS, positions), scores=scores, valid=scores > 0
    )

    selected = select_multiview_candidates(
        candidates,
        CAMERAS,
        np.array([0.0]),
        MultiviewSelectionConfig(0.2, 2),
    )

    np.testing.assert_array_equal(selected, [[1], [1], [1]])


@pytest.mark.parametrize(
    ("residual", "slot"),
    [
        pytest.param(0.25, 0, id="score-wins"),
        pytest.param(1.1, 1, id="reprojection-wins"),
    ],
)
def test_equal_view_support_is_ranked_by_reprojection_and_score(
    residual: float, slot: int
) -> None:
    # Both pairs have two supporting views. The 0.80-score pair has this
    # vertical residual on each side, and the 0.70-score pair projects exactly.
    # At a 4/3 px radius the first cost is about 0.48 or 1.13, against 0.71.
    cameras = CAMERAS[:2]
    uv = np.array(
        [[[180, 90 + residual], [190, 74]], [[140, 90 - residual], [150, 74]]],
        np.float32,
    )[:, None]
    scores = np.tile(np.array([0.8, 0.7], np.float32), (2, 1, 1))
    candidates = _candidates(cameras, uv, scores=scores)

    selected = select_multiview_candidates(
        candidates,
        cameras,
        np.array([0.0]),
        MultiviewSelectionConfig(0.2, 2),
    )

    np.testing.assert_array_equal(selected, [[slot], [slot]])


def test_equal_support_and_cost_preserve_hypothesis_enumeration_order() -> None:
    first = _Hypotheses(
        np.array([0]),
        np.array([[1.0, 0.0, 5.0]]),
        np.array([[2, 1, -1]]),
        np.array([0.5]),
    )
    second = _Hypotheses(
        np.array([0]),
        np.array([[0.0, 1.0, 5.0]]),
        np.array([[0, -1, 0]]),
        np.array([0.5]),
    )

    _, _, slots, _ = _rank_batch([first, second], top=1)

    np.testing.assert_array_equal(slots, [[2, 1, -1]])


@pytest.mark.parametrize(
    ("distance_m", "slot"),
    [pytest.param(1.29, 0, id="64.5-mps"), pytest.param(1.31, -1, id="65.5-mps")],
)
def test_temporal_support_has_a_65_mps_limit(distance_m: float, slot: int) -> None:
    cameras = CAMERAS[:2]
    positions = np.array([[[0.0, 0.0, 5.0]], [[distance_m, 0.0, 5.0]]])
    candidates = _candidates(cameras, _project(cameras, positions))

    selected = select_multiview_candidates(
        candidates,
        cameras,
        np.array([0.0, 0.02]),
        MultiviewSelectionConfig(0.2, 2, temporal_support=True),
    )

    np.testing.assert_array_equal(selected, [[slot, slot], [slot, slot]])


def test_temporal_support_from_both_sides_beats_higher_scoring_one_sided_support() -> (
    None
):
    cameras = CAMERAS[:2]
    positions = np.array(
        [
            [[0.0, 3.8, 5.0], [0.0, 0.0, 5.0]],
            [[0.2, 3.8, 5.0], [0.2, 0.0, 5.0]],
            [[0.4, 3.8, 5.0], [0.4, 0.0, 5.0]],
        ]
    )
    scores = np.tile(np.array([0.9, 0.4], np.float32), (2, 3, 1))
    scores[:, 2, 0] = 0
    candidates = _candidates(
        cameras, _project(cameras, positions), scores=scores, valid=scores > 0
    )

    selected = select_multiview_candidates(
        candidates,
        cameras,
        np.array([0.0, 0.02, 0.04]),
        MultiviewSelectionConfig(0.2, 2, temporal_support=True),
    )

    np.testing.assert_array_equal(selected, [[0, 1, 1], [0, 1, 1]])


def test_duplicate_slot_combinations_do_not_fill_the_temporal_hypothesis_budget() -> (
    None
):
    hypotheses = _Hypotheses(
        np.array([0, 0, 0, 0, 0, 0, 0, 1]),
        np.column_stack((np.arange(8), np.zeros(8), np.full(8, 5.0))),
        np.array([[3, 4, 5]] * 6 + [[0, 1, 2], [3, 4, 5]]),
        np.array([0.2, 0.1, 0.3, 0.4, 0.5, 0.6, 1.1, 0.7]),
    )

    frames, ranks, slots, xyz = _rank_batch([hypotheses], top=6)

    np.testing.assert_array_equal(frames, [0, 0, 1])
    np.testing.assert_array_equal(ranks, [0, 1, 0])
    np.testing.assert_array_equal(slots, [[3, 4, 5], [0, 1, 2], [3, 4, 5]])
    np.testing.assert_array_equal(xyz[:, 0], [1, 6, 7])
