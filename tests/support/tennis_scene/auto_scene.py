"""Build a synthetic observed rally that the automatic point rule can decide."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

FPS, GRAVITY = 30.0, 9.81
FRAMES = 120
SERVE, LANDING, SECOND_BOUNCE = 30, 56, 80
# Track 12 serves from +Y. Track 19 waits on the far half, away from the ball.
TRACK_IDS = (12, 19)
PLAYER_ROOTS = ((2.2, 11.7, 1.6), (1.5, -11.0, 0.9))


def ace_ball() -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Toss, serve into the diagonal box, then an untouched second bounce."""
    xyz: NDArray[np.float64] = np.zeros((FRAMES, 3), np.float64)
    valid: NDArray[np.bool_] = np.zeros(FRAMES, bool)

    def fly(start: int, stop: int, origin: Any, velocity: Any) -> None:
        t = (np.arange(start, stop) - (start - 1))[:, None] / FPS
        xyz[start:stop] = origin + velocity * t - [0, 0, GRAVITY / 2] * t**2
        valid[start:stop] = True

    toss = np.arange(8, SERVE + 1) / FPS
    xyz[8 : SERVE + 1] = np.column_stack(
        (2.0 + 0 * toss, 11.5 + 0 * toss, 2.8 - GRAVITY / 2 * (toss - 0.8) ** 2)
    )
    valid[8 : SERVE + 1] = True
    flight = (LANDING - SERVE) / FPS
    landing = np.array([-1.5, -4.0, 0.03])
    start = xyz[SERVE]
    velocity = (landing - start + [0, 0, GRAVITY / 2 * flight**2]) / flight
    fly(SERVE + 1, LANDING + 1, start, velocity)
    rebound = velocity * [0.8, 0.8, 0] + [0, 0, -0.55 * (velocity[2] - GRAVITY * flight)]
    fly(LANDING + 1, SECOND_BOUNCE + 1, landing, rebound)
    second = xyz[SECOND_BOUNCE].copy()
    up = 0.55 * (GRAVITY * (SECOND_BOUNCE - LANDING) / FPS - rebound[2])
    fly(SECOND_BOUNCE + 1, 95, second, rebound * [0.8, 0.8, 0] + [0, 0, up])
    return xyz.astype(np.float32), valid


def player_roots() -> NDArray[np.float32]:
    return np.broadcast_to(
        np.array(PLAYER_ROOTS, np.float32)[:, None], (2, FRAMES, 3)
    ).copy()


def ace_arrays() -> dict[str, Any]:
    """Return the scene-assembly arrays that point inference reads."""
    ball, valid = ace_ball()
    roots = player_roots()
    return {
        "ball_3d": ball,
        "ball_3d_valid": valid,
        "player_position": roots,
        "player_valid": np.ones((2, FRAMES), bool),
        "player_kp_3d": np.broadcast_to(roots[:, :, None], (2, FRAMES, 17, 3)).copy(),
        "player_kp_3d_vis": np.ones((2, FRAMES, 17), bool),
        "player_track_ids": np.array(TRACK_IDS, np.int32),
    }
