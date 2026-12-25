from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.analytics.geometry import BallTrajectory, GeometryEvent
from src.tennis_scene.analytics.point_outcome.flight_bounds import (
    GAP_BOUNDARY_UNCERTAIN,
    GAP_CONTACT_POSSIBLE,
    GAP_MISSING_ANCHORS,
    FlightEnvelope,
    FlightGaps,
    continuous_motion,
    measured_frames,
)
from src.tennis_scene.analytics.profiles import SOFT_TENNIS_STANDARD


def test_interpolation_and_extrapolation_enclose_extreme_acceleration() -> None:
    # A parabola with 800 m/s² along X and gravity along Z. Move both
    # measured anchors 4 cm to the right to maximize the error at the midpoint.
    fitted = FlightEnvelope(
        0,
        2,
        np.array([0.04, 3.0, 2.0]),
        np.array([1.04, 3.0, 2.0]),
        60.0,
        0.04,
    )
    centers, radii = fitted.positions(np.array([-1.0, 1.0, 3.0]))
    assert centers[:, 0] == pytest.approx([-0.46, 0.54, 1.54])
    assert centers[:, 2] == pytest.approx([1.9959125, 2.0013625, 1.9959125])
    assert radii == pytest.approx([0.4133333333, 0.1511111111, 0.4133333333])
    assert centers[1, 0] - radii[1] == pytest.approx(0.3888888889)
    low, high = fitted.sweep(0, 2)
    fractional_centers, fractional_radii = fitted.positions(np.array([0.35, 1.7]))
    assert (low <= fractional_centers - fractional_radii[:, None]).all()
    assert (high >= fractional_centers + fractional_radii[:, None]).all()


@pytest.mark.parametrize(
    ("scenario", "expected"),
    [
        ("measured_edges", None),
        ("interior_estimate", None),
        ("timing_window", GAP_CONTACT_POSSIBLE),
        ("unlabelable", GAP_CONTACT_POSSIBLE),
        ("ground", GAP_CONTACT_POSSIBLE),
        ("net", GAP_CONTACT_POSSIBLE),
        ("boundary", GAP_BOUNDARY_UNCERTAIN),
        ("one_anchor", GAP_MISSING_ANCHORS),
        ("extrapolation", None),
    ],
)
def test_only_observed_free_flight_can_bound_a_gap(
    scenario: str,
    expected: str | None,
) -> None:
    # The reconstructed point in the missing frame is outside the arena.
    # The two measured neighbors determine the enclosure.
    xyz = np.array([[0.0, -2.0, 2.0]] * 6)
    xyz[2] = 900
    valid = np.array([True, True, False, True, True, True])
    coverage: NDArray[np.bool_] = np.ones(6, dtype=bool)
    estimated: NDArray[np.bool_] = np.zeros(6, dtype=bool)
    contacts: tuple[GeometryEvent, ...] = ()
    limit = None
    if scenario == "interior_estimate":
        valid[2] = estimated[2] = True
    elif scenario == "timing_window":
        contacts = (GeometryEvent("bounce", 4, "bounce", frame_uncertainty=1),)
    elif scenario == "unlabelable":
        coverage[2] = False
    elif scenario == "ground":
        xyz[[1, 3], 2] = 0.10
    elif scenario == "net":
        # Even though both anchors are above tape and away from the plane,
        # the gap can contain a crossing below it.
        xyz[1] = (0, -0.20, 1.16)
        xyz[3] = (0, 0.20, 1.16)
    elif scenario == "boundary":
        limit = (1, -1.90)
    elif scenario == "one_anchor":
        valid[:] = [False, True, False, False, False, False]
    elif scenario == "extrapolation":
        valid[2:] = False
    track = BallTrajectory(xyz, valid, 60, coverage, estimated)
    gaps = FlightGaps(
        track, measured_frames(track), contacts, SOFT_TENNIS_STANDARD, 0.04
    )
    envelope, hold = gaps.certify(2, 2, y_limit=limit)
    assert hold == expected
    if expected is None:
        assert envelope is not None
        assert (envelope.first, envelope.last) == (
            (0, 1) if scenario == "extrapolation" else (1, 3)
        )
        assert envelope.positions(np.array([2.0]))[0][0, 1] == pytest.approx(-2)
    else:
        assert envelope is None


def test_crossing_is_proven_above_in_span_tape() -> None:
    xyz = np.array([[0.0, -1.0, 2.0], [0.0, 0.0, 0.0], [0.0, 1.0, 2.0]])
    mask = np.array([True, False, True])
    track = BallTrajectory(xyz, mask, 60, np.ones(3, dtype=bool))
    gaps = FlightGaps(track, mask, (), SOFT_TENNIS_STANDARD, 0.04)
    envelope, reason = gaps.certify(1, 1)
    assert reason is None
    assert envelope is not None
    assert gaps.crosses_above_net(envelope, -1)
    assert not gaps.crosses_above_net(envelope, 1)


def test_continuous_motion_uses_no_sample_after_the_shared_footage() -> None:
    frames = np.arange(40.0)
    xyz = np.column_stack((0.1 * frames, 0.2 * frames, np.full(40, 2.0)))
    xyz[37:] = 0  # Nothing was triangulated there.
    track = BallTrajectory(xyz, frames < 37, 30.0)

    def continuous(ball: BallTrajectory) -> bool:
        return continuous_motion(
            ball, 20, 39, window=2, measurement_error_m=0.12, ball_radius_m=0.033,
            allow_ground=False,
        )

    assert continuous(replace(track, shared_frames=37))
    assert not continuous(track)
