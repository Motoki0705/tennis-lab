import numpy as np
import pytest

from src.tennis_scene.unsegmented.windows import (
    BallTrack,
    Flight,
    Window,
    WindowConfig,
    cut_windows,
    flight_spans,
    speeds,
)


def test_speed_uses_neighbor_timestamps_and_skips_chunk_boundary() -> None:
    track = BallTrack(
        np.array([10.0, 10.1, 10.18, 10.28, 10.38, 10.48, 10.58]),
        np.array(
            [
                [0, 0, 1],
                [0, 1, 1],
                [0, 8, 1],
                [0, 10, 1],
                [0, 0, 0],
                [0, 0, 1],
                [0, 1, 1],
            ],
            dtype=np.float32,
        ),
        np.array([True, True, True, True, False, True, True]),
        10.0,
        (0, 2),
    )
    np.testing.assert_allclose(speeds(track), [10, 10, 20, 20, np.nan, 10, 10])


def test_ground_motion_remains_weak_and_short_spikes_are_not_flights() -> None:
    positions = np.column_stack([np.zeros(14), np.arange(14), np.full(14, 1.5)]).astype(
        np.float32
    )
    positions[:5, 2] = 0.0
    valid = np.array([True] * 5 + [False] + [True] * 5 + [False, True, True])
    track = BallTrack(np.arange(14) / 20, positions, valid, 20.0)
    config = WindowConfig(
        flight_min_frames=4, flight_bridge_frames=0, anchor_speed_mps=15
    )
    flights = flight_spans(track, config)
    assert [f.anchored for f in flights] == [False, True]
    assert [f.end_sec for f in flights] == pytest.approx([0.25, 0.55])


def test_edges_trim_weak_flight_but_the_internal_gap_stays_in_a_window() -> None:
    flights = [
        Flight(3, 4, False),
        Flight(8, 10, True),
        Flight(12, 13, False),
        Flight(18, 19, True),
        Flight(23, 24, False),
    ]
    config = WindowConfig(merge_gap_s=5, edge_support_s=1, lead_s=1.5, tail_s=2)
    assert cut_windows(flights, 0, 28, config) == [Window(6.5, 21)]


def test_tail_padding_can_include_a_flight_that_cannot_seed_a_window() -> None:
    strong, weak = Flight(10, 11, True), Flight(12, 13, False)
    config = WindowConfig(lead_s=0, tail_s=3, anchor_speed_mps=12)
    assert cut_windows([weak], 0, 20, config) == []
    assert cut_windows([strong, weak], 0, 20, config) == [Window(10, 14)]


def test_padding_overlap_is_assigned_at_the_gap_and_limit_is_hard() -> None:
    flights = [Flight(1, 50, True), Flight(52, 55, True)]
    config = WindowConfig(merge_gap_s=1.0, lead_s=2, tail_s=2, max_window_s=30)
    assert cut_windows(flights, 0, 60, config) == [
        Window(0, 25.5),
        Window(25.5, 51),
        Window(51, 57),
    ]
