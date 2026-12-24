"""Batched, differentiable in-flight tennis-ball dynamics.

The force model is the single source of truth for every consumer that simulates,
integrates or fits a ball trajectory::

    a = (0, 0, -g) - k_drag * |v - w| * (v - w) + k_magnus * omega x (v - w)

``w`` is the wind velocity.  Drag and Magnus act on the wind-relative velocity.
Spin is constant during free flight.  Steps use semi-implicit Euler, which is the
integrator of the dataset simulator, so integrating recorded states reproduces the
recorded trajectory.

All functions broadcast over leading dimensions: vectors are ``(..., 3)`` and
scalar parameters are tensors broadcastable to ``(...)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

# Below this relative speed the drag direction is undefined and drag is zero.
DRAG_SPEED_EPSILON = 1e-6


@dataclass(frozen=True)
class BallField:
    """Field parameters shared by every flight segment of one rally.

    ``k_drag`` and ``k_magnus`` are ``(...)`` tensors, ``wind`` is ``(..., 3)``.
    Disabled terms are expressed by a zero coefficient, never by a flag.
    """

    gravity: float
    k_drag: Tensor
    k_magnus: Tensor
    wind: Tensor

    def __post_init__(self) -> None:
        if not self.gravity > 0:
            raise ValueError(f"gravity must be positive, got {self.gravity}")
        if self.wind.shape[-1:] != (3,):
            raise ValueError(f"wind must end with 3 components, got {self.wind.shape}")


def acceleration(velocity: Tensor, spin: Tensor, field: BallField) -> Tensor:
    """Acceleration ``(..., 3)`` for velocity and spin ``(..., 3)``."""
    gravity = torch.zeros_like(velocity)
    gravity[..., 2] = -field.gravity
    relative = velocity - field.wind
    speed = relative.norm(dim=-1, keepdim=True)
    drag = -field.k_drag[..., None] * speed * relative
    drag = torch.where(speed > DRAG_SPEED_EPSILON, drag, torch.zeros_like(drag))
    magnus = field.k_magnus[..., None] * torch.linalg.cross(spin, relative, dim=-1)
    result: Tensor = gravity + drag + magnus
    return result


def acceleration_jvp(
    velocity: Tensor,
    spin: Tensor,
    field: BallField,
    *,
    velocity_t: Tensor,
    spin_t: Tensor,
    k_drag_t: Tensor,
    k_magnus_t: Tensor,
    wind_t: Tensor,
) -> Tensor:
    """Directional derivatives of :func:`acceleration`, evaluated in one batch.

    The ``*_t`` tangents have extra leading dimensions over the directions and
    otherwise broadcast like their primal. Forward-mode autodiff of the same
    formula gives equal values but dispatches every elementary operation
    through several Python layers, once per integration step.
    """
    relative = velocity - field.wind
    relative_t = velocity_t - wind_t
    speed = relative.norm(dim=-1, keepdim=True)
    speed_t = (relative * relative_t).sum(dim=-1, keepdim=True) / speed
    k_drag = field.k_drag[..., None]
    drag_t = -(
        k_drag_t[..., None] * speed * relative
        + k_drag * (speed_t * relative + speed * relative_t)
    )
    # Drag is constantly zero below the threshold, where speed_t may be 0 / 0.
    drag_t = torch.where(speed > DRAG_SPEED_EPSILON, drag_t, torch.zeros_like(drag_t))
    magnus_t = k_magnus_t[..., None] * torch.linalg.cross(
        spin, relative, dim=-1
    ) + field.k_magnus[..., None] * (
        torch.linalg.cross(spin_t, relative.expand_as(relative_t), dim=-1)
        + torch.linalg.cross(spin.expand_as(relative_t), relative_t, dim=-1)
    )
    result: Tensor = drag_t + magnus_t
    return result


def semi_implicit_euler_step(
    position: Tensor, velocity: Tensor, spin: Tensor, field: BallField, dt: float
) -> tuple[Tensor, Tensor]:
    """One free-flight step: ``v += a(v) dt`` then ``p += v dt``."""
    velocity = velocity + acceleration(velocity, spin, field) * dt
    return position + velocity * dt, velocity
