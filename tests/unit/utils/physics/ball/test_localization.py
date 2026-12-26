from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from src.utils.physics.ball.localization import EventFit, fit_ball_event

FPS = 60.0
FRAME = 12.35
DRAG = 0.035
BEFORE = (2.1, 18.0, -4.5)
GRAVITY = np.array([0.0, 0.0, -9.81])
SERVE_CONTACT = (2.0, 11.8, 2.7)
SERVE = (4.0, -38.0, -3.0)


def _samples(
    center: tuple[float, float, float], after: tuple[float, float, float], *,
    before: tuple[float, float, float] = BEFORE,
    frame: float = FRAME,
    fps: float = FPS,
    noise_m: float = 0.008,
) -> NDArray[np.float64]:
    """Integrate the ODE independently on both sides of the true contact."""
    times = (np.arange(28) - frame) / fps
    states = []
    for mask, velocity in ((times < 0, before), (times > 0, after)):
        side = times[mask]

        def ode(_: float, state: NDArray[np.float64]) -> NDArray[np.float64]:
            speed = state[3:]
            return np.concatenate((speed, GRAVITY - DRAG * np.linalg.norm(speed) * speed))

        solution = solve_ivp(
            ode, (0, float(max(side, key=abs))), (*center, *velocity),
            dense_output=True, rtol=1e-10, atol=1e-12,
        )
        assert solution.success and solution.sol is not None
        states.extend(solution.sol(side)[:3].T)
    # Deterministic, anisotropic observation errors below one ball radius.
    perturbation = noise_m * np.sin(0.8 * np.arange(84).reshape(28, 3)) * [1, 0.8, 0.4]
    return np.asarray(states, dtype=np.float64) + perturbation


def _fit(
    samples: NDArray[np.float64], valid: NDArray[np.bool_] | None = None, *,
    ground: float | None = None, first: int = 0, last: int = 27,
    covered: NDArray[np.bool_] | None = None,
) -> EventFit:
    return fit_ball_event(
        samples, np.ones(len(samples), dtype=bool) if valid is None else valid,
        fps=FPS, center_frame=13, frame_uncertainty=2, first_frame=first, last_frame=last,
        drag_per_m=DRAG, bounce_height_m=ground, covered=covered,
    )


@pytest.mark.parametrize("bounce", [False, True])
def test_subframe_fit_contains_contact_and_uses_both_flights(bounce: bool) -> None:
    expected = (-2.4, 7.1, 0.033 if bounce else 1.27)
    velocity_after = (1.8, 12.5, 3.6) if bounce else (-3.8, -25.5, 2.2)
    fit = _fit(_samples(expected, velocity_after), ground=0.033 if bounce else None)
    estimate = fit.estimate
    assert estimate is not None and fit.missing_reason is None
    assert estimate.fractional_frame == pytest.approx(FRAME, abs=0.15)
    assert abs(estimate.fractional_frame - FRAME) / FPS <= estimate.time_error_s
    assert np.all(np.abs(np.subtract(estimate.position_xyz_m, expected)) <= estimate.error_xyz_m)
    assert max(estimate.error_xyz_m) < 0.08
    assert estimate.before.frames[-1] < FRAME < estimate.after.frames[0]
    assert estimate.before.velocity_xyz_mps == pytest.approx(BEFORE, abs=0.25)
    assert estimate.after.velocity_xyz_mps == pytest.approx(velocity_after, abs=0.25)
    assert 0 < estimate.before.extrapolation_s < 1 / FPS
    assert 0 < estimate.after.extrapolation_s < 1 / FPS
    assert 0 < estimate.flight_disagreement_m < 0.03
    if bounce:
        assert estimate.position_xyz_m[2] == 0.033
        assert estimate.ground_height_error_m == pytest.approx(0.0, abs=0.015)
        assert estimate.ground_disagreement_m is not None
        assert estimate.ground_disagreement_m < 0.06


def test_fit_reports_missing_support_and_does_not_use_raw_event_sample() -> None:
    samples = _samples((-2.4, 7.1, 1.27), (-3.8, -25.5, 2.2))
    assert _fit(samples, first=14).missing_reason == "trajectory_insufficient_samples"
    valid: NDArray[np.bool_] = np.ones(len(samples), dtype=bool)
    valid[:17] = False
    samples[~valid] = np.nan
    missing = _fit(samples, valid)
    assert missing.estimate is None
    assert missing.missing_reason == "trajectory_missing_3d"
    # An unobserved annotation interval could hide another contact.
    assert _fit(samples, covered=valid).missing_reason == "trajectory_coverage_gap"


def _fit_with_missing(first: int, count: int, *, bounce: bool) -> EventFit:
    """Remove samples around the contact at frame 12.35."""
    ground = 0.033 if bounce else None
    samples = _samples(
        (-2.4, 7.1, 0.033 if bounce else 1.27),
        (1.8, 12.5, 3.6) if bounce else (-3.8, -25.5, 2.2),
    )
    valid: NDArray[np.bool_] = np.ones(len(samples), dtype=bool)
    valid[first : first + count] = False
    samples[~valid] = np.nan
    return _fit(samples, valid, ground=ground)


@pytest.mark.parametrize("bounce", [False, True])
@pytest.mark.parametrize("first", [11, 12, 13])
def test_contact_is_located_across_two_missing_samples(first: int, bounce: bool) -> None:
    estimate = _fit_with_missing(first, 2, bounce=bounce).estimate
    assert estimate is not None
    assert estimate.fractional_frame == pytest.approx(FRAME, abs=0.15)
    expected = (-2.4, 7.1, 0.033 if bounce else 1.27)
    assert estimate.position_xyz_m == pytest.approx(expected, abs=0.05)


@pytest.mark.parametrize("bounce", [False, True])
@pytest.mark.parametrize("first", [11, 12])
def test_contact_hidden_by_three_missing_samples_does_not_pass_to_a_neighbour(
    first: int, bounce: bool
) -> None:
    # The nearest splits with observations on both sides pass every check at
    # frame 11 or 14. They misplace the contact by 0.35 to 0.69 m, and the hit
    # then leaves at 46 km/h instead of 93.
    fit = _fit_with_missing(first, 3, bounce=bounce)
    assert fit.estimate is None
    assert fit.missing_reason == "trajectory_missing_3d"


def test_smooth_flight_cannot_verify_a_contact() -> None:
    fit = _fit(_samples((-2.4, 7.1, 1.27), BEFORE))
    assert fit.estimate is None
    assert fit.missing_reason == "trajectory_time_unresolved"
    assert fit.candidate is not None and fit.candidate.time_error_s == pytest.approx(0.0458333)
    timing = fit.timing_comparison
    assert timing is not None
    assert timing.time_sigma_s == pytest.approx(0.16916, rel=0.005)
    assert timing.normalized_velocity_change == pytest.approx(0.34366, rel=0.005)


def test_fit_rejects_large_residual_and_returns_diagnostics() -> None:
    samples = _samples((-2.4, 7.1, 1.27), (-3.8, -25.5, 2.2))
    samples[9:18, 0] += np.tile([1.0, -1.0, 0.0], 3)
    fit = _fit(samples)
    assert fit.estimate is None
    assert fit.missing_reason == "trajectory_residual_too_large"
    assert fit.candidate is not None
    assert max(fit.candidate.before.max_residual_m, fit.candidate.after.max_residual_m) > 0.30


def _wide_label_serve(label: int, lag: tuple[float, float, float]) -> EventFit:
    """A 138 km/h serve after a slow toss. Its reconstruction lags just after the
    hit and wavers once during the toss, as real tracks do."""
    samples = _samples(SERVE_CONTACT, SERVE, before=(0.3, 0.1, -3.5))
    samples[[13, 14]] += lag
    samples[8, 1] += 0.06
    return fit_ball_event(
        samples, np.ones(len(samples), dtype=bool), fps=FPS, center_frame=label, frame_uncertainty=4,
        first_frame=0, last_frame=27, drag_per_m=DRAG,
    )


@pytest.mark.parametrize("label", [11, 14])
def test_smoother_samples_inside_a_wide_label_do_not_replace_the_contact(label: int) -> None:
    # Judged on its own neighbours, frame 8 of the toss gives a 14 km/h serve,
    # and frame 18 of the flight gives a contact 3.4 m inside the court.
    estimate = _wide_label_serve(label, (0.18, 0.24, 0.0)).estimate
    assert estimate is not None
    assert estimate.fractional_frame == pytest.approx(FRAME, abs=0.5)
    assert estimate.position_xyz_m == pytest.approx(SERVE_CONTACT, abs=0.15)
    speed = np.linalg.norm(estimate.after.velocity_xyz_mps)
    assert speed == pytest.approx(np.linalg.norm(SERVE), rel=0.1)


def test_a_rejected_contact_is_not_replaced_by_a_worse_split() -> None:
    fit = _wide_label_serve(15, (0.36, 0.48, 0.0))
    assert fit.estimate is None and fit.missing_reason == "trajectory_flights_disagree"
    assert fit.candidate is not None
    assert fit.candidate.fractional_frame == pytest.approx(FRAME, abs=1.0)


def test_bounce_bounds_cover_the_shift_from_vertical_calibration_error() -> None:
    center = (-2.4, 7.1, 0.033)
    samples = _samples(center, (1.8, 12.5, 3.6))
    samples[:, 2] += 0.10
    estimate = _fit(samples, ground=0.033).estimate
    assert estimate is not None
    assert estimate.ground_height_error_m == pytest.approx(0.10, abs=0.015)
    assert estimate.ground_disagreement_m is not None
    assert estimate.ground_disagreement_m > 0.5
    for flight in (estimate.before, estimate.after):
        assert flight.ground_xy_m is not None
        assert np.all(
            abs(np.subtract(flight.ground_xy_m, estimate.position_xyz_m[:2]))
            <= estimate.error_xyz_m[:2]
        )


@pytest.mark.parametrize(("detected", "actual"), [(10.0, 11.9), (14.0, 12.1)])
def test_clipped_bounce_time_contributes_to_landing_error(detected: float, actual: float) -> None:
    samples = _samples(
        (-0.5, 12.0, 0.033), (0.0, 20.0, 4.0), before=(0.0, 20.0, -4.0),
        frame=actual, fps=30.0, noise_m=0.0,
    )
    fit = fit_ball_event(
        samples, np.ones(len(samples), dtype=bool), fps=30.0,
        center_frame=detected, frame_uncertainty=0, first_frame=0,
        last_frame=len(samples) - 1, drag_per_m=DRAG, bounce_height_m=0.033,
    )
    estimate = fit.estimate
    assert estimate is not None and estimate.at_search_limit
    assert estimate.before.ground_fractional_frame is None
    assert estimate.after.ground_fractional_frame is None
    assert abs(estimate.position_xyz_m[1] - 12.0) <= estimate.error_xyz_m[1]
