"""Classification, strict retained-input validation and real CPU video export."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tasks.ball_detection.data.datasets.contracts import (
    WebFrame as BallFrameAnnotation,
)
from src.tasks.ball_detection.visualization.presentation.annotation_correction import (
    comparison_layout,
    draw_comparison_frame,
    playback_frames,
)
from src.tasks.ball_detection.visualization.presentation.annotation_correction_inputs import (
    Candidate,
    Correction,
    classify_frame,
)
from tests.support.tasks.ball_detection.correction import (
    _ball,
    _frame,
    _peak,
)
from tests.support.tasks.ball_detection.correction import inputs as inputs


@pytest.mark.parametrize(
    "peaks,frame,expected",
    [
        ([_peak(10, 10)], _frame(_ball([10, 10])), "agree"),
        ([_peak(10, 10)], _frame(_ball([18, 10])), "agree"),
        ([_peak(10, 10)], _frame(_ball([18.001, 10])), "moved"),
        ([_peak(10, 10), _peak(50, 50, 0.5)], _frame(_ball([58, 50])), "rerank"),
        ([_peak(10, 10)], _frame(_ball([50, 50])), "moved"),
        ([], _frame(_ball([50, 50])), "added"),
        ([], _frame(_ball([50, 50], status="occluded")), "added"),
        ([], _frame(_ball([50, 50], status="interpolated")), "added"),
        ([_peak(10, 10)], _frame(), "removed"),
        ([_peak(10, 10)], _frame(_ball(None, status="out_of_frame")), "removed"),
        ([_peak(10, 10)], _frame(_ball(None, status="unresolved")), "removed"),
        ([], _frame(_ball(None, status="occluded")), "both_none"),
        ([], _frame(), "both_none"),
        ([_peak(10, 10)], _frame(_ball([50, 50]), reviewed=False), "unreviewed"),
        ([], _frame(reviewed=False), "unreviewed"),
    ],
)
def test_classify_every_class_and_inclusive_radius(
    peaks: list[Candidate], frame: BallFrameAnnotation, expected: str
) -> None:
    assert classify_frame(peaks, frame, 8) == expected


@pytest.mark.parametrize(
    "positions,expected",
    [
        ([[10, 10], [50, 50]], "rerank"),
        ([[50, 50], [90, 90]], "moved"),
        ([[10, 10], None], "removed"),
        ([[90, 90], None], "removed"),
    ],
)
def test_multiple_tracks_take_strongest_class(
    positions: list[list[float] | None], expected: str
) -> None:
    frame = _frame(
        *[
            _ball(
                position,
                status="unresolved" if position is None else "visible",
                track_id=f"b{i}",
            )
            for i, position in enumerate(positions)
        ]
    )
    peaks = [_peak(10, 10), _peak(50, 50, 0.5)]
    assert classify_frame(peaks, frame, 8) == expected
    # No proposals: a located track outranks a null-position track.
    assert classify_frame([], frame, 8) == Correction.ADDED
    assert (
        classify_frame(peaks, frame.model_copy(update={"reviewed": False}), 8)
        == Correction.UNREVIEWED
    )


@pytest.mark.parametrize("radius", [0, -1, float("nan"), float("inf"), True])
def test_invalid_radius_is_rejected(radius: float) -> None:
    with pytest.raises(ValueError, match="radius"):
        classify_frame([], _frame(), radius)


def test_layout_and_strip_are_exact_and_panels_are_synchronized() -> None:
    layout = comparison_layout(1920, 1080)
    assert layout.left == (0, 274, 944, 531)
    assert layout.right == (976, 274, 944, 531)
    assert layout.strip == (0, 837, 1920, 36)
    image: NDArray[np.uint8] = np.full((90, 160, 3), (40, 60, 80), dtype=np.uint8)
    kinds = list(Correction)
    result = draw_comparison_frame(
        image,
        [],
        _frame(),
        kinds,
        source_frame=1,
        event_seconds=1,
        layout=layout,
        source_size=(160, 90),
    )
    assert result.shape == (1080, 1920, 3)
    np.testing.assert_array_equal(result[274:805, :944], result[274:805, 976:])
    # Moved occupies cell 3 in the full-clip strip, regardless of current frame.
    np.testing.assert_array_equal(result[850, 960], [244, 162, 97])
    cursor = int(1.5 * 1920 / len(kinds))
    np.testing.assert_array_equal(result[850, cursor], [255, 255, 255])
    np.testing.assert_array_equal(result[836, 960], [18, 18, 18])
    np.testing.assert_array_equal(result[873, 960], [18, 18, 18])


def test_unreviewed_draws_no_right_annotation_or_proposal() -> None:
    image: NDArray[np.uint8] = np.full((90, 160, 3), 50, dtype=np.uint8)
    layout = comparison_layout(960, 540)
    result = draw_comparison_frame(
        image,
        [_peak(10, 10)],
        _frame(_ball([80, 40]), reviewed=False),
        [Correction.UNREVIEWED],
        source_frame=0,
        event_seconds=1,
        layout=layout,
        source_size=(160, 90),
    )
    x, y, w, h = layout.right
    np.testing.assert_array_equal(result[y : y + h, x : x + w], np.full((h, w, 3), 50))


@pytest.mark.parametrize(
    "status,center_filled",
    [("visible", True), ("occluded", False), ("interpolated", False)],
)
def test_annotation_marker_distinguishes_status(
    status: str, center_filled: bool
) -> None:
    layout = comparison_layout(1920, 1080)
    result = draw_comparison_frame(
        np.zeros((90, 160, 3), dtype=np.uint8),
        [],
        _frame(_ball([80, 40], status=status)),
        [Correction.ADDED],
        source_frame=0,
        event_seconds=1,
        layout=layout,
        source_size=(160, 90),
    )
    point = (976 + round(80 * 944 / 160), 274 + round(40 * 531 / 90))
    assert bool(result[point[1], point[0], 1] > 100) is center_filled
    assert np.any(
        result[point[1] - 12 : point[1] + 12, point[0] - 12 : point[0] + 12, 1] > 100
    )


def test_hold_repeats_only_change_frames() -> None:
    kinds = [
        Correction.AGREE,
        Correction.MOVED,
        Correction.BOTH_NONE,
        Correction.UNREVIEWED,
    ]
    assert playback_frames(kinds, 0, 4, 0) == (0, 1, 2, 3)
    assert playback_frames(kinds, 0, 4, 2) == (0, 1, 1, 1, 2, 3)
    with pytest.raises(ValueError):
        playback_frames(kinds, 0, 5, 0)


def test_arrow_grows_for_point_three_seconds_and_border_expires_at_point_four() -> None:
    layout = comparison_layout(1920, 1080)
    image: NDArray[np.uint8] = np.zeros((90, 160, 3), dtype=np.uint8)

    def draw(seconds: float) -> NDArray[np.uint8]:
        return draw_comparison_frame(
            image,
            [_peak(20, 30)],
            _frame(_ball([120, 30])),
            [Correction.MOVED],
            source_frame=0,
            event_seconds=seconds,
            layout=layout,
            source_size=(160, 90),
        )

    halfway, complete, expired = draw(0.15), draw(0.3), draw(0.4)
    y, x = 274 + round(30 * 531 / 90), 976 + 550
    assert halfway[y, x, 1] == 0
    assert complete[y, x, 1] > 100
    np.testing.assert_array_equal(complete[274, 976], [244, 162, 97])
    np.testing.assert_array_equal(expired[274, 976], [0, 0, 0])


def test_lower_candidate_opacity_tracks_score() -> None:
    layout = comparison_layout(960, 540)
    image: NDArray[np.uint8] = np.zeros((90, 160, 3), dtype=np.uint8)
    result = draw_comparison_frame(
        image,
        [_peak(10, 10), _peak(80, 40, 0.75), _peak(120, 40, 0.25)],
        _frame(),
        [Correction.REMOVED],
        source_frame=0,
        event_seconds=1,
        layout=layout,
        source_size=(160, 90),
    )
    _, y, w, h = layout.left
    high = result[y + round(40 * h / 90), round(80 * w / 160), 0]
    low = result[y + round(40 * h / 90), round(120 * w / 160), 0]
    assert high == pytest.approx(3 * int(low), abs=3)
