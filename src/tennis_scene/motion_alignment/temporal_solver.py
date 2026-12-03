"""Whole-interval least squares and overlapping block initialization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix

from .temporal_objective import (
    NEAR_PI_RAD,
    FloatArray,
    PlacementObjective,
    rotation_steps,
)

_TOLERANCES = {"ftol": 1e-7, "xtol": 1e-7, "gtol": 1e-7}


def _finite(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _cost(residual: FloatArray) -> float | None:
    return _finite(0.5 * float(np.dot(residual, residual)))


class WindowObjective:
    """Vary one block and include every temporal row that depends on it."""

    def __init__(
        self,
        full: PlacementObjective,
        source: FloatArray,
        target: FloatArray,
        weights: FloatArray,
        state: FloatArray,
        start: int,
        stop: int,
    ) -> None:
        self.halo_start, self.halo_stop = max(0, start - 2), min(full.count, stop + 2)
        halo = slice(self.halo_start, self.halo_stop)
        left, right = start - self.halo_start, stop - self.halo_start
        local_weights = weights[halo].copy()
        local_weights[:left] = 0
        local_weights[right:] = 0
        self.objective = PlacementObjective(
            source[halo],
            target[halo],
            local_weights,
            full.fps,
            full.config,
            source_rotations=None
            if full.source_rotations is None
            else full.source_rotations[halo],
            normalization=full.normalization,
            yaw_excess=full.yaw_excess,
        )
        self.state = state.reshape(-1, 4)[halo].ravel().copy()
        self.variables = slice(4 * left, 4 * right)
        self.count = self.objective.count
        self.residual_count = self.objective.residual_count

    def residual(self, parameters: FloatArray) -> FloatArray:
        self.state[self.variables] = parameters
        return self.objective.residual(self.state)

    def jacobian(self, parameters: FloatArray) -> csr_matrix:
        self.state[self.variables] = parameters
        return self.objective.jacobian(self.state)[:, self.variables]


@dataclass(frozen=True)
class _Solve:
    parameters: FloatArray | None
    diagnostics: dict[str, Any]

    @property
    def success(self) -> bool:
        return bool(self.diagnostics["success"])


def _solve(
    objective: PlacementObjective | WindowObjective,
    initial: FloatArray,
    max_nfev: int,
) -> _Solve:
    started = perf_counter()
    residual_calls = jacobian_calls = residual_values = 0
    nonfinite = False

    def residual(parameters: FloatArray) -> FloatArray:
        nonlocal residual_calls, residual_values, nonfinite
        residual_calls += 1
        if not np.isfinite(parameters).all():
            nonfinite = True
            return np.full(objective.residual_count, np.nan)
        values = objective.residual(parameters)
        residual_values += values.size
        nonfinite |= not np.isfinite(values).all()
        return values

    def jacobian(parameters: FloatArray) -> csr_matrix:
        nonlocal jacobian_calls, nonfinite
        jacobian_calls += 1
        jac = objective.jacobian(parameters)
        if not np.isfinite(jac.data).all():
            nonfinite = True
            raise FloatingPointError("Nonfinite placement Jacobian")
        return jac

    initial_cost = _cost(residual(initial))
    nonfinite |= initial_cost is None
    fit = None
    message = "Nonfinite initial placement parameters or cost"
    if initial_cost is not None:
        try:
            fit = least_squares(
                residual,
                initial,
                jac=jacobian,
                method="trf",
                tr_solver="lsmr",
                x_scale="jac",
                max_nfev=max_nfev,
                **_TOLERANCES,
            )
        except (FloatingPointError, np.linalg.LinAlgError) as exc:
            message = str(exc)
        else:
            message = str(fit.message)

    parameters = None
    final_cost = optimality = status = None
    success = False
    nfev, njev = residual_calls - 1, jacobian_calls  # exclude the initial cost probe
    if fit is not None:
        final_cost = _finite(fit.cost)
        optimality = _finite(fit.optimality)
        status, nfev, njev = int(fit.status), int(fit.nfev), fit.njev
        final_finite = (
            np.isfinite(fit.x).all()
            and np.isfinite(fit.fun).all()
            and final_cost is not None
            and optimality is not None
        )
        nonfinite |= not final_finite
        if final_finite:
            parameters = np.asarray(fit.x, np.float64)
            success = bool(fit.success)
        else:
            message = f"Nonfinite final placement parameters, residual or optimality ({message})"
    return _Solve(
        parameters,
        {
            "success": success,
            "status": status,
            "message": message,
            "initial_cost": initial_cost,
            "final_cost": final_cost,
            "optimality": optimality,
            "nonfinite": nonfinite,
            "nfev": nfev,
            "njev": None if njev is None else int(njev),
            "max_nfev": max_nfev,
            "residual_count": objective.residual_count,
            "variable_count": len(initial),
            "frame_count": objective.count,  # includes halo for a window
            "residual_calls": residual_calls,
            "residual_values": residual_values,
            "wall_seconds": perf_counter() - started,
        },
    )


def _rotation_diagnostics(
    objective: PlacementObjective, parameters: FloatArray | None
) -> dict[str, int | float | None] | None:
    if (
        objective.source_rotations is None
        or parameters is None
        or not np.isfinite(parameters).all()
    ):
        return None
    steps = rotation_steps(parameters[::4], objective.source_rotations)
    angle = np.linalg.norm(steps, axis=-1)
    acceleration = np.diff(steps, axis=0) * objective.fps**2
    return {
        "near_pi_steps": int(np.count_nonzero(angle >= math.pi - NEAR_PI_RAD)),
        "step_count": len(steps),
        "z_acceleration_rms_rad_s2": _finite(np.sqrt(np.mean(acceleration[:, 2] ** 2)))
        if len(acceleration)
        else None,
        "horizontal_acceleration_rms_rad_s2": (
            _finite(np.sqrt(np.mean(np.sum(acceleration[:, :2] ** 2, axis=1))))
            if len(acceleration)
            else None
        ),
    }


def _boundary_diagnostics(
    objective: PlacementObjective,
    boundaries: list[int],
    initial: FloatArray,
    warmed: FloatArray,
    final: FloatArray | None,
) -> dict[str, Any]:
    started = perf_counter()
    triplets = sorted(
        {
            start
            for boundary in boundaries
            for start in range(max(0, boundary - 2), min(objective.count - 2, boundary))
        }
    )
    phases: dict[str, dict[str, float | None] | None] = {}
    evaluated_values = 0
    for name, parameters in (
        ("initial", initial),
        ("warmed", warmed),
        ("final", final),
    ):
        if parameters is None or not np.isfinite(parameters).all():
            phases[name] = None
            continue
        smooth = objective.smooth_residual(parameters)
        evaluated_values += smooth.size
        residual = smooth[triplets]
        phases[name] = {
            "orientation_cost": _cost(residual[:, :-3].ravel()),
            "position_cost": _cost(residual[:, -3:].ravel()),
        }
    return {
        "frames": boundaries,
        "triplets": len(triplets),
        "residual_values": evaluated_values,
        **phases,
        "wall_seconds": perf_counter() - started,
    }


def _window_attempt(
    objective: PlacementObjective,
    source: FloatArray,
    target: FloatArray,
    weights: FloatArray,
    initial: FloatArray,
) -> tuple[_Solve, dict[str, Any]]:
    started = perf_counter()
    config = objective.config
    window, overlap = config.window_frames(objective.fps)
    stride = window - overlap
    count = objective.count
    windows = [
        (start, min(count, start + window))
        for start in range(0, max(1, count - overlap), stride)
    ]
    schedule = [("forward", start, stop) for start, stop in windows]
    schedule += [("backward", start, stop) for start, stop in reversed(windows[:-1])]
    state = initial.copy()
    reports = []
    for direction, start, stop in schedule:
        block = WindowObjective(objective, source, target, weights, state, start, stop)
        active = slice(4 * start, 4 * stop)
        update = _solve(block, state[active], config.window_max_nfev)
        previous, current = (
            update.diagnostics["initial_cost"],
            update.diagnostics["final_cost"],
        )
        # A finite improvement can initialize the next block. Acceptance is
        # assessed only by the final whole-interval solve below.
        applied = (
            update.parameters is not None
            and previous is not None
            and current is not None
            and current < previous
        )
        if applied:
            assert update.parameters is not None
            state[active] = update.parameters
        reports.append(
            {
                "direction": direction,
                "start_frame": start,
                "end_frame": stop,
                "halo_start_frame": block.halo_start,
                "halo_end_frame": block.halo_stop,
                "applied": applied,
                **update.diagnostics,
            }
        )

    window_seconds = perf_counter() - started
    final = _solve(objective, state, config.max_nfev)
    boundaries = sorted(
        {edge for window in windows for edge in window if 0 < edge < count}
    )
    return final, {
        "method": "window_then_whole",
        "window_frames": window,
        "overlap_frames": overlap,
        "window_initialization_seconds": window_seconds,
        "windows": reports,
        "final_solve": final.diagnostics,
        "final_rotation": _rotation_diagnostics(objective, final.parameters),
        "boundary": _boundary_diagnostics(
            objective, boundaries, initial, state, final.parameters
        ),
    }


def solve_fixed_endpoint(
    objective: PlacementObjective,
    source: FloatArray,
    target: FloatArray,
    weights: FloatArray,
    endpoint: FloatArray,
) -> tuple[FloatArray | None, dict[str, Any]]:
    """Fit the last frame of a triplet whose first two states are the endpoint."""
    state = np.tile(endpoint, (3, 1))
    return solve_fixed_window(objective, source, target, weights, state, 2, 3)


def solve_fixed_window(
    objective: PlacementObjective,
    source: FloatArray,
    target: FloatArray,
    weights: FloatArray,
    state: FloatArray,
    start: int,
    stop: int,
) -> tuple[FloatArray | None, dict[str, Any]]:
    """Vary only the given window and use the neighboring states as fixed halo."""
    block = WindowObjective(objective, source, target, weights, state, start, stop)
    initial = state.reshape(-1, 4)[start:stop].ravel()
    result = _solve(block, initial, objective.config.max_nfev)
    return result.parameters if result.success else None, result.diagnostics


def solve_placement(
    objective: PlacementObjective,
    source: FloatArray,
    target: FloatArray,
    weights: FloatArray,
    initial: FloatArray,
) -> tuple[FloatArray | None, dict[str, Any]]:
    """Return parameters only after convergence on the full support interval."""
    started = perf_counter()
    config = objective.config
    attempts: list[dict[str, Any]] = []
    if config.solver_method != "window_then_whole":
        final = _solve(objective, initial, config.max_nfev)
        attempts.append(
            {
                "method": "whole",
                "windows": [],
                "final_solve": final.diagnostics,
                "final_rotation": _rotation_diagnostics(objective, final.parameters),
            }
        )
    if not attempts or (
        config.solver_method == "whole_then_window" and not final.success
    ):
        final, attempt = _window_attempt(objective, source, target, weights, initial)
        attempt["trigger"] = "after_whole_failure" if attempts else "initial"
        attempts.append(attempt)

    solves = [
        solve
        for attempt in attempts
        for solve in [*attempt["windows"], attempt["final_solve"]]
    ]
    initial_cost = attempts[0]["final_solve"]["initial_cost"]
    diagnostic_residual_values = sum(
        attempt["boundary"]["residual_values"]
        for attempt in attempts
        if "boundary" in attempt
    )
    if config.solver_method == "window_then_whole":
        initial_cost = None
        if np.isfinite(initial).all():
            residual = objective.residual(initial)
            initial_cost = _cost(residual)
            diagnostic_residual_values += residual.size
    solve_residual_values = sum(solve["residual_values"] for solve in solves)
    joint_counts = np.count_nonzero(weights, axis=1)
    diagnostics = {
        "method": config.solver_method,
        "orientation_mode": config.orientation_mode,
        "frame_count": objective.count,
        "variable_count": len(initial),
        "joint_support_histogram": np.bincount(joint_counts, minlength=18).tolist(),
        "initial_cost": initial_cost,
        "final_cost": final.diagnostics["final_cost"],
        "nonfinite": initial_cost is None
        or any(solve["nonfinite"] for solve in solves),
        "solver_settings": {
            "method": "trf",
            "tr_solver": "lsmr",
            "x_scale": "jac",
            **_TOLERANCES,
        },
        "normalization": {
            key: _finite(value) if isinstance(value, float) else value
            for key, value in objective.normalization_info().items()
        },
        "near_pi_threshold_rad": NEAR_PI_RAD,
        "initial_rotation": _rotation_diagnostics(objective, initial),
        "attempts": attempts,
        "work": {
            "nfev": sum(solve["nfev"] for solve in solves),
            "njev": sum(solve["njev"] or 0 for solve in solves),
            "frame_evaluations": sum(
                solve["frame_count"] * solve["nfev"] for solve in solves
            ),
            "solve_residual_values": solve_residual_values,
            "diagnostic_residual_values": diagnostic_residual_values,
            "residual_values": solve_residual_values + diagnostic_residual_values,
            "wall_seconds": perf_counter() - started,
        },
    }
    return final.parameters if final.success else None, diagnostics
