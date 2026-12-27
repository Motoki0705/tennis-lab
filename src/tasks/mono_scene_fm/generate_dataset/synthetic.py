"""E021. Generate batched 240 Hz rallies from contact patterns, never real XYZ."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import Tensor

from src.tasks.blcs.generate_dataset.simulation.ball_physics import (
    BallPhysics,
    BallState,
    PhysicsConfig,
)
from src.tasks.blcs.generate_dataset.simulation.net_contact import swept_net_contact
from src.utils.physics.ball.integrate import integrate_flight
from src.utils.schema.court import (
    HALF_DOUBLES_WIDTH,
    HALF_LENGTH,
    HALF_SINGLES_WIDTH,
    SERVICE_LINE_DISTANCE,
    net_height_at_x,
)

HZ = 240
STRIDE = HZ // 30
LIMIT = 64
SHOT, BOUNCE, NET = 1, 2, 3


@dataclass(frozen=True)
class Pattern:
    underhand: bool
    flights: tuple[str, ...]


def pattern(kinds: list[str], labels: list[str]) -> Pattern:
    """One entry per racket hit. Keep service lets and terminal contacts."""
    if not labels or labels[0] not in ("serve_overhead", "serve_underhand"):
        raise ValueError("Expected a serve")
    shots = [j for j, k in enumerate(kinds) if k == "shot"]
    ends = {
        (): "stop",
        ("bounce",): "last",
        ("bounce", "bounce"): "double",
        ("net_fault",): "fault",
        ("service_let",): "let",
        ("net_in", "bounce", "bounce"): "in",
    }
    plan = []
    for i, j in enumerate(shots):
        if i + 1 < len(shots):
            between = kinds[j + 1 : shots[i + 1]]
            if between == ["bounce"]:
                plan.append("ground")
            elif not between and i > 0:
                plan.append("volley")
            else:
                raise ValueError("Illegal rally continuation")
        else:
            plan.append(ends[tuple(labels[j + 1 :])])
    return Pattern(labels[0] == "serve_underhand", tuple(plan))


@dataclass
class Rally:
    plan: Pattern
    path: Tensor
    events: list[tuple[int, int]] = field(default_factory=list)
    rejects: Counter[str] = field(default_factory=Counter)

    def append(self, segment: Tensor, kind: int) -> None:
        self.path = torch.cat((self.path, segment[1:]))
        self.events.append((len(self.path) - 1, kind))

    def reject(self, reason: str) -> None:
        self.rejects[reason] += 1
        if self.rejects.total() >= LIMIT:
            raise RuntimeError(
                f"Exhausted {LIMIT} proposals for {self.plan}: {self.rejects}"
            )

    def samples(self) -> tuple[np.ndarray, np.ndarray]:
        # The toss is step zero. No post-contact sample is appended to round up.
        return self.path[::STRIDE].numpy(), np.array(self.events, np.int32)


def _physics() -> BallPhysics:
    path = Path(__file__).resolve().parents[2] / "blcs/configs/physics/default.yaml"
    settings = yaml.safe_load(path.read_text())
    settings["dt"] = 1 / HZ
    settings["k_drag"] = 0.018
    return BallPhysics(PhysicsConfig(**settings))


def _aim(
    physics: BallPhysics,
    start: Tensor,
    target: Tensor,
    steps: Tensor,
    spin: Tensor,
    *,
    refine: int,
) -> tuple[Tensor, Tensor]:
    """Solve for three initial velocity components at prescribed times of flight."""
    dt = physics.config.dt
    duration = steps[:, None] * dt
    v = (target - start) / duration
    v[:, 2] += 0.5 * physics.config.gravity * (duration[:, 0] + dt)
    batch = torch.arange(len(start))
    n = int(steps.max()) + 1
    for _ in range(refine):
        points, _ = integrate_flight(
            start, v, spin, physics.field, dt=dt, substeps=1, frames=n
        )
        v += (target - points[batch, steps]) / duration
    points, velocities = integrate_flight(
        start, v, spin, physics.field, dt=dt, substeps=1, frames=n + 8
    )
    return points, velocities


def _toss(
    plans: list[Pattern], physics: BallPhysics, rng: np.random.Generator
) -> list[Rally]:
    """Sample the two service motions separately, including low descending contact."""
    n = len(plans)
    low = np.array([p.underhand for p in plans])
    sign = rng.choice([-1, 1], (n, 2))
    x = np.where(low, rng.uniform(3.25, 4, n), rng.uniform(1.45, 4.25, n))
    y = rng.uniform(11.9, 12.25, n)
    release = np.where(low, rng.uniform(0.48, 0.65, n), rng.uniform(1.55, 2.0, n))
    height = np.where(low, rng.uniform(0.31, 0.46, n), rng.uniform(2.42, 2.77, n))
    time = np.where(low, rng.uniform(0.29, 0.4, n), rng.uniform(1.03, 1.255, n))
    start = np.column_stack((x, y, release))
    hit = np.column_stack(
        (x + rng.uniform(-0.38, 0.38, n), y - rng.uniform(0.15, 1.25, n), height)
    )
    start[:, :2] *= sign
    hit[:, :2] *= sign
    steps = torch.tensor(np.rint(time * HZ), dtype=torch.long)
    pos, vel = _aim(
        physics,
        torch.Tensor(start),
        torch.Tensor(hit),
        steps,
        torch.zeros(n, 3),
        refine=2,
    )
    if (vel[torch.arange(n), steps, 2] >= 0).any() or (vel[:, 0, 2] <= 0).any():
        raise RuntimeError("Invalid release or ascending service contact")
    return [
        Rally(p, pos[i, : int(s) + 1].clone(), [(int(s), SHOT)])
        for i, (p, s) in enumerate(zip(plans, steps, strict=True))
    ]


def _targets(
    rallies: list[Rally], index: int, rng: np.random.Generator
) -> tuple[Tensor, Tensor, Tensor]:
    """Select a landing (or net point), speed and spin together before integration."""
    goals = []
    for r in rallies:
        action = r.plan.flights[index]
        x, y, _ = r.path[-1].tolist()
        side = -np.sign(y)
        if index == 0:
            tx = -np.sign(x) * rng.uniform(0.95, 3.48)
            ty = side * rng.uniform(3.6, 6.14)
            speed = rng.uniform(13, 17) if r.plan.underhand else rng.uniform(23, 34)
        else:
            tx = rng.uniform(-5.36, 5.36)
            ty = side * rng.uniform(5.05, 11.65)
            speed = rng.uniform(21, 38)
        z = 0.0
        lob = index > 0 and rng.random() < 0.12
        if action in ("fault", "let", "in"):
            tx = (
                -np.sign(x) * rng.uniform(0.8, 3.0)
                if action == "let"
                else rng.uniform(-3.6, 3.6)
            )
            ty = 0.0
            z = net_height_at_x(tx) - (
                rng.uniform(0.12, 0.65)
                if action == "fault"
                else rng.uniform(0.0004, 0.0019)
            )
            lob = False
        length = np.hypot(tx - x, ty - y)
        duration = rng.uniform(1.45, 1.92) if lob else length / speed
        if index and ty and not lob:
            duration = max(duration, rng.uniform(0.71, 1.05))
        goals.append((tx, ty, z, max(12, round(HZ * duration))))
    target = torch.tensor(goals, dtype=torch.float32)
    spin = torch.Tensor(rng.uniform([-135, -65, -75], [135, 65, 75], (len(rallies), 3)))
    spin[:, 0] -= 110 * target[:, 1].sign()
    return target[:, :3], target[:, 3].long(), spin


def _contact(path: Tensor, physics: BallPhysics) -> tuple[int, Tensor] | None:
    y = path[:, 1].numpy()
    slab = physics.config.net_half_thickness
    for j in np.flatnonzero(
        (np.minimum(y[:-1], y[1:]) <= slab) & (np.maximum(y[:-1], y[1:]) >= -slab)
    ):
        point = swept_net_contact(path[j], path[j + 1], physics)
        if point is not None:
            return int(j + 1), point
    return None


def _ground(path: Tensor) -> int | None:
    crossed = np.flatnonzero(path[1:, 2].numpy() <= 0)
    return int(crossed[0] + 1) if len(crossed) else None


def _return(path: Tensor, side: float, rng: np.random.Generator) -> int | None:
    """Only before ground contact, on the receiving side and within reach."""
    x, y, z = path.numpy().T
    choices = np.flatnonzero(
        (side * y > 1.25)
        & (side * y < 15.8)
        & (np.abs(x) < 6.9)
        & (z > 0.28)
        & (z < 2.8)
    )
    if not len(choices):
        return None
    height = rng.uniform(0.52, 1.76)
    return int(
        choices[np.argmin(abs(z[choices] - height) + 1.45 * abs(choices / HZ - 0.53))]
    )


def _shot(
    r: Rally,
    index: int,
    physics: BallPhysics,
    path: Tensor,
    vel: Tensor,
    spin: Tensor,
    rng: np.random.Generator,
) -> tuple[BallState, int] | str | None:
    """Validate the first contact, then either finish or request a rebound flight."""
    action = r.plan.flights[index]
    side = -float(path[0, 1].sign())
    hit = _contact(path, physics)
    b = _ground(path)
    if hit is not None:
        j, p = hit
        if b is not None and b <= j:
            return "ground_before_net"
        if action not in ("fault", "let", "in"):
            return "blocked"
        after = physics.apply_net_collision(BallState(path[j], vel[j], spin), net_pos=p)
        if (float(after.velocity[1]) * side > 0) != (action != "fault"):
            return "net_outcome"
        path[j] = p
        if action == "fault":
            r.append(path[: j + 1], NET)
            return None
        return after, j
    if action in ("fault", "let", "in"):
        return "missed_net"
    if b is None:
        return "no_bounce"
    pos = path[b]
    if abs(pos[0]) > HALF_DOUBLES_WIDTH or not 0 < side * pos[1] <= HALF_LENGTH:
        return "out"
    if index == 0 and (
        abs(pos[0]) > HALF_SINGLES_WIDTH
        or pos[0] * path[0, 0] >= 0
        or abs(pos[1]) > SERVICE_LINE_DISTANCE
    ):
        return "service_box"
    if action == "volley":
        k = _return(path[:b], side, rng)
        if k is None:
            return "unreachable"
        r.append(path[: k + 1], SHOT)
        return None
    after, ok = physics.handle_bounce(BallState(pos, vel[b], spin))
    if not ok:
        raise RuntimeError("Invalid first bounce")
    path[b] = after.position
    if action == "last":
        r.append(path[: b + 1], BOUNCE)
        return None
    return after, b


def _stage(
    active: list[Rally], index: int, physics: BallPhysics, rng: np.random.Generator
) -> None:
    # Keep each pattern fixed through retries, including rare long rallies.
    while active:
        target, steps, spin = _targets(active, index, rng)
        start = torch.stack([r.path[-1] for r in active])
        paths, velocities = _aim(physics, start, target, steps, spin, refine=6)
        retry = []
        pending = []
        for i, r in enumerate(active):
            n = int(steps[i]) + 8
            result = _shot(
                r, index, physics, paths[i, :n], velocities[i, :n], spin[i], rng
            )
            if isinstance(result, str):
                r.reject(result)
                retry.append(r)
            elif result is not None:
                state, contact = result
                pending.append((r, state, paths[i, : contact + 1]))
        if pending:
            states = [item[1] for item in pending]
            rebounds, rebound_v = integrate_flight(
                torch.stack([s.position for s in states]),
                torch.stack([s.velocity for s in states]),
                torch.stack([s.spin for s in states]),
                physics.field,
                dt=1 / HZ,
                substeps=1,
                frames=2 * HZ,
            )
            for row, ((r, state, first), path) in enumerate(
                zip(pending, rebounds, strict=True)
            ):
                action = r.plan.flights[index]
                b = _ground(path)
                if b is None:
                    raise RuntimeError("Unbounded rebound")
                if action == "ground":
                    j = _return(path[:b], float(state.velocity[1].sign()), rng)
                    if j is None:
                        r.reject("unreachable")
                        retry.append(r)
                        continue
                    r.append(first, BOUNCE)
                    r.append(path[: j + 1], SHOT)
                elif action == "double":
                    if physics.check_fence_collision(path[0], path[b])[0]:
                        r.reject("fence")
                        retry.append(r)
                        continue
                    r.append(first, BOUNCE)
                    path[b, 2] = 0.0
                    r.append(path[: b + 1], BOUNCE)
                elif action == "let":
                    # Validate the service box using the post-cord flight. The
                    # reviewed supervision interval ends at the cord itself.
                    x, y, _ = path[b].tolist()
                    if (
                        abs(x) > HALF_SINGLES_WIDTH
                        or x * first[0, 0] >= 0
                        or abs(y) > SERVICE_LINE_DISTANCE
                        or y * first[0, 1] >= 0
                    ):
                        r.reject("let_box")
                        retry.append(r)
                        continue
                    r.append(first, NET)
                elif action == "in":
                    if (
                        path[b, 1] * first[0, 1] >= 0
                        or abs(path[b, 0]) > HALF_DOUBLES_WIDTH
                        or abs(path[b, 1]) > HALF_LENGTH
                    ):
                        r.reject("net_in")
                        retry.append(r)
                        continue
                    r.append(first, NET)
                    after, ok = physics.handle_bounce(
                        BallState(path[b], rebound_v[row, b], state.spin)
                    )
                    if not ok:
                        raise RuntimeError("Invalid cord rebound")
                    path[b] = after.position
                    r.append(path[: b + 1], BOUNCE)
                    last, _ = integrate_flight(
                        after.position,
                        after.velocity,
                        after.spin,
                        physics.field,
                        dt=1 / HZ,
                        substeps=1,
                        frames=2 * HZ,
                    )
                    end = _ground(last)
                    if end is None:
                        raise RuntimeError("Unbounded cord rebound")
                    last[end, 2] = 0.0
                    r.append(last[: end + 1], BOUNCE)
                else:
                    raise ValueError(action)
        active = retry


def simulate(plans: list[Pattern], rng: np.random.Generator) -> list[Rally]:
    if not plans or any(
        not p.flights
        or len(p.flights) > 8
        or p.flights[-1] not in {"stop", "last", "double", "fault", "let", "in"}
        or any(k not in {"volley", "ground"} for k in p.flights[:-1])
        or p.flights[0] in {"volley", "stop", "in"}
        or ("let" in p.flights and len(p.flights) != 1)
        for p in plans
    ):
        raise ValueError("Illegal rally plan")
    physics = _physics()
    rallies = _toss(plans, physics, rng)
    for i in range(max(len(p.flights) for p in plans)):
        _stage(
            [
                r
                for r in rallies
                if i < len(r.plan.flights) and r.plan.flights[i] != "stop"
            ],
            i,
            physics,
            rng,
        )
    return rallies
