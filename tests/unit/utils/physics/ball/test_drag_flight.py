"""Closed-form and corrupted tracks for the fixed-field flight fit."""

import numpy as np
import pytest

from src.utils.physics.ball.drag_flight import fit_drag_flight


def test_drag_flight_measures_vertical_drag_over_the_full_interval() -> None:
    fps, drag, gravity = 60.0, 0.035, 9.81
    initial_z, initial_vz = 2.7, 17.0
    times = np.arange(58) / fps
    phase = np.arctan(initial_vz * np.sqrt(drag / gravity))
    phase_over_time = phase - np.sqrt(gravity * drag) * times
    # Upward motion before the apex has the closed-form solution for -g-k*v².
    heights = initial_z + np.log(np.cos(phase_over_time) / np.cos(phase)) / drag
    expected_vz = np.sqrt(gravity / drag) * np.tan(phase_over_time[-1])
    samples = np.column_stack(
        (np.full(len(times), 1.3), np.full(len(times), -3.4), heights)
    )
    fit = fit_drag_flight(samples, fps, drag_per_m=drag)
    assert fit is not None
    assert fit.rms_m < 1e-5
    assert fit.initial_velocity_mps == pytest.approx((0.0, 0.0, initial_vz), abs=1e-4)
    assert fit.final_velocity_mps == pytest.approx((0.0, 0.0, expected_vz), abs=1e-4)
    without_drag = fit_drag_flight(samples, fps, drag_per_m=0.0)
    assert without_drag is not None and without_drag.rms_m > 0.10


def test_drag_flight_exposes_an_outlier_and_rejects_missing_rows() -> None:
    fps = 60.0
    t = np.arange(37) / fps
    samples = np.column_stack(
        (1.4 + 3.0 * t, -2.1 - 9.0 * t, 0.7 + 4.0 * t - 4.905 * t**2)
    )
    fit = fit_drag_flight(samples, fps, drag_per_m=0.0)
    assert fit is not None and fit.rms_m < 1e-6
    assert fit.initial_velocity_mps == pytest.approx((3.0, -9.0, 4.0))
    corrupted = samples.copy()
    corrupted[18, 1] += 1.8
    outlier = fit_drag_flight(corrupted, fps, drag_per_m=0.0)
    assert outlier is not None and outlier.max_error_m > 1.7
    corrupted[18] = np.nan
    with pytest.raises(ValueError, match="finite XYZ samples"):
        fit_drag_flight(corrupted, fps, drag_per_m=0.0)
