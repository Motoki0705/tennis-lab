"""When an estimate is drawn, the same for the sampler and for training.

Step k of K begins at the flow time (k - 1) / K. A drawing made after step k is seen in
step k + 1 and by no other.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Literal, NamedTuple, Protocol

from .config import Common, Config
from .network import SUBLAYERS, Kept

Frequency = Literal["none", "middle", "every-4", "every", "last"]
FREQUENCIES: tuple[Frequency, ...] = ("none", "middle", "every-4", "every")
# ``undrawn`` stands for ``redrawn`` where no estimate is ever drawn: at the same times,
# and with the displacements that a drawing just made would give, but without the drawing.
Kind = Literal["alone", "projected", "redrawn", "undrawn"]
SMALLEST = 2.0**-24


def every(steps: int, interval: int) -> tuple[int, ...]:
    """The steps whose estimates are drawn. The last one is never drawn."""
    return tuple(range(interval, steps, interval))


def drawing_steps(steps: int, frequency: Frequency) -> tuple[int, ...]:
    """Few steps leave nothing to draw. Then this is the sampler of ``none``."""
    if steps < 1:
        raise ValueError("Expected at least one step")
    if frequency == "none":
        return ()
    if frequency == "middle":
        return (steps // 2,) if steps > 1 else ()
    if frequency == "last":
        return (steps - 1,) if steps > 1 else ()
    return every(steps, 1 if frequency == "every" else 4)


def last_drawing(s: float, cfg: Config) -> float | None:
    """Where the step began that was drawn last before ``s``, with the usual sampler."""
    before = [k for k in every(cfg.steps, cfg.redraw_every) if k / cfg.steps <= s]
    return (before[-1] - 1) / cfg.steps if before else None


def drawn_kind(cfg: Config) -> Kind:
    return "redrawn" if cfg.visual else "undrawn"


class Draw(NamedTuple):
    """One of the states that an update trains on."""

    s: float
    kind: Kind
    first: Kept
    second: Kept

    @property
    def redrawn(self) -> bool:
        return self.kind == "redrawn"


def residuals(cfg: Common, rng: random.Random) -> Kept:
    """Stochastic depth: a residual is left out, or grows by what others lose."""
    rows = []
    for layer in range(1, cfg.layers + 1):
        out = cfg.stochastic_depth * layer / cfg.layers
        rows.append(
            tuple(0.0 if rng.random() < out else 1 / (1 - out) for _ in SUBLAYERS)
        )
    return tuple(rows)


def draws(cfg: Config, key: str) -> list[Draw]:
    """From the seed and ``key`` alone, so a restart and a look ahead find the same, and
    so do all runs that name the same one in ``draws_of``.

    The kind does not depend on the time, except that pure noise is always alone.
    """
    rng = random.Random(f"{cfg.draws_of}:{cfg.seed}:{key}")
    found = []
    for _ in range(cfg.draws):
        s = 0.0
        kind: Kind = "alone"
        if rng.random() >= cfg.pure_noise:
            uniform = rng.random() < 0.5
            s = rng.random() if uniform else 1 / (1 + math.exp(-rng.gauss(0.0, 1.0)))
            s = min(max(s, SMALLEST), 1 - SMALLEST)
            due = rng.random() < cfg.redrawn
            kind = drawn_kind(cfg) if due else "projected"
        found.append(Draw(s, kind, residuals(cfg, rng), residuals(cfg, rng)))
    return found


def of_update(cfg: Config, done: int) -> list[Draw]:
    """Those of the update after ``done`` updates."""
    return draws(cfg, f"update:{done}")


def under(cfg: Config, found: Sequence[Draw]) -> list[Draw]:
    """The same draws for a condition that trains beside the one they were made for."""
    kind = drawn_kind(cfg)
    return [
        d._replace(kind=kind) if d.kind in ("redrawn", "undrawn") else d for d in found
    ]


class Planned(Protocol):
    """A draw of any training, as far as the supply of its frames has to know it."""

    @property
    def redrawn(self) -> bool: ...


def draws_a_picture(found: Sequence[Planned]) -> bool:
    return any(d.redrawn for d in found)
