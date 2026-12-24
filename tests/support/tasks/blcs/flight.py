"""Ball flight integrated independently of the simulator."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from src.tasks.blcs.generate_dataset.simulation.ball_physics import PhysicsConfig


def fly_to_ground(
    position: np.ndarray, velocity: np.ndarray, spin: np.ndarray, physics: PhysicsConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Points where the ball crosses the net plane and where it lands.

    Solves gravity, drag and Magnus force written out here with an adaptive
    integrator, so neither the force model nor the step of the simulator is reused.
    """

    def slope(_time: float, state: np.ndarray) -> np.ndarray:
        relative = state[3:] - np.asarray(physics.wind)
        drag = -physics.k_drag * np.linalg.norm(relative) * relative
        magnus = physics.k_magnus * np.cross(spin, relative)
        return np.concatenate([state[3:], drag + magnus - [0.0, 0.0, physics.gravity]])

    def net(_time: float, state: np.ndarray) -> float:
        return float(state[1])

    def ground(_time: float, state: np.ndarray) -> float:
        return float(state[2])

    ground.terminal = True  # type: ignore[attr-defined]
    start = np.concatenate([position, velocity]).astype(np.float64)
    flight = solve_ivp(slope, (0.0, 3.0), start, events=(net, ground), rtol=1e-8)
    (crossing,), (landing,) = flight.y_events
    return crossing[:3], landing[:3]
