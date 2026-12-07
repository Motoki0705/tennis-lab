"""Fit a contiguous, spin-free flight under gravity and quadratic air drag."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from src.utils.physics.ball.dynamics import DRAG_SPEED_EPSILON

Vector = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class DragFlight:
    """Residuals in metres and fitted endpoint velocities in metres/second."""

    rms_m: float
    max_error_m: float
    initial_velocity_mps: Vector
    final_velocity_mps: Vector


def fit_drag_flight(
    samples: NDArray[np.floating],
    fps: float,
    *,
    drag_per_m: float,
    gravity: float = 9.81,
) -> DragFlight | None:
    """Fit equally spaced observations without adding or dropping any samples.

    The field is translation invariant. For each trial initial velocity, use
    the mean difference between observed positions and integrated displacements
    as the optimal initial position. Only the three velocity components need
    numerical optimization. A numerical failure returns no fit.
    """
    if (
        samples.ndim != 2
        or samples.shape[1] != 3
        or len(samples) < 3
        or not np.isfinite(samples).all()
        or not (isfinite(fps) and fps > 0)
        or not (isfinite(drag_per_m) and drag_per_m >= 0)
        or not (isfinite(gravity) and gravity > 0)
    ):
        raise ValueError(
            "Require at least three finite XYZ samples at positive fps and a valid field"
        )
    xyz = samples.astype(np.float64, copy=False)
    times = np.arange(len(xyz), dtype=np.float64) / fps
    gravity_vector = np.array((0.0, 0.0, -gravity))
    identity = np.eye(3)

    def acceleration(velocity: NDArray[np.float64]) -> NDArray[np.float64]:
        speed = float(np.linalg.norm(velocity))
        scale = drag_per_m * speed if speed > DRAG_SPEED_EPSILON else 0.0
        return gravity_vector - scale * velocity

    def derivative(_time: float, state: NDArray[np.float64]) -> NDArray[np.float64]:
        velocity = state[3:6]
        speed = float(np.linalg.norm(velocity))
        # Integrate the derivatives w.r.t. initial velocity alongside the path.
        # Centering those derivatives eliminates the initial position in the Jacobian too.
        dv = state[15:].reshape(3, 3)
        gradient = (
            -drag_per_m * (speed * identity + np.outer(velocity, velocity) / speed)
            if speed > DRAG_SPEED_EPSILON
            else np.zeros((3, 3))
        )
        return np.concatenate(
            (velocity, acceleration(velocity), dv.ravel(), (gradient @ dv).ravel())
        )

    def simulate(velocity: NDArray[np.float64]) -> NDArray[np.float64]:
        solution = solve_ivp(
            derivative,
            (0.0, float(times[-1])),
            np.r_[np.zeros(3), velocity, np.zeros(9), identity.ravel()],
            t_eval=times,
            method="DOP853",
            rtol=2e-6,
            atol=1e-8,
        )
        if not solution.success:
            raise ArithmeticError(solution.message)
        return np.asarray(solution.y, dtype=np.float64)

    last_velocity: NDArray[np.float64] | None = None
    last_solution: NDArray[np.float64] | None = None

    def evaluate(velocity: NDArray[np.float64]) -> NDArray[np.float64]:
        nonlocal last_velocity, last_solution
        if last_solution is None or not np.array_equal(velocity, last_velocity):
            last_solution = simulate(velocity)
            last_velocity = velocity.copy()
        return last_solution

    def residuals(velocity: NDArray[np.float64]) -> NDArray[np.float64]:
        offsets = evaluate(velocity)[:3].T - xyz
        return (offsets - offsets.mean(axis=0)).ravel()

    def jacobian(velocity: NDArray[np.float64]) -> NDArray[np.float64]:
        sensitivity = evaluate(velocity)[6:15].T.reshape(-1, 3, 3)
        return (sensitivity - sensitivity.mean(axis=0)).reshape(-1, 3)

    seed_stop = min(len(times) - 1, max(2, round(0.07 * fps)))
    duration = float(times[seed_stop])
    secant = (xyz[seed_stop] - xyz[0]) / duration
    seed = secant - 0.5 * duration * acceleration(secant)
    try:
        fit = least_squares(residuals, seed, jac=jacobian, max_nfev=18, ftol=1e-5)
        if not fit.success or not np.isfinite(fit.fun).all():
            return None
        velocities = evaluate(fit.x)[3:6]
    except ArithmeticError:
        return None
    errors = np.linalg.norm(fit.fun.reshape(-1, 3), axis=1)
    return DragFlight(
        float(np.sqrt(np.mean(errors**2))),
        float(np.max(errors)),
        (float(fit.x[0]), float(fit.x[1]), float(fit.x[2])),
        (float(velocities[0, -1]), float(velocities[1, -1]), float(velocities[2, -1])),
    )
