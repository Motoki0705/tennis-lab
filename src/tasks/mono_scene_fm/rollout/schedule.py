"""What every draw of an update is, and which of its predictions have a loss.

Step t of K begins at the flow time (t - 1) / K, in training as in the sampler.

    first     step 1 from pure noise, as the sampler begins. It reads the video alone
    basic     a step on the straight path to the teacher, and some read an earlier estimate
    rollout   its head at step t makes the state and the estimate for the one after it,
              and has no loss itself. Up to two steps with a loss follow
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Literal, NamedTuple

from ..selfcorrect.network import Kept
from ..selfcorrect.schedule import residuals
from .config import Config

Kind = Literal["first", "basic", "rollout"]
KINDS: tuple[Kind, ...] = ("first", "basic", "rollout")
# Each has random numbers of its own, and takes equally many for every draw. So another
# share of one of them moves none of the others.
STREAMS = ("kind", "step", "history", "visual", "residuals")


class Draw(NamedTuple):
    """One of the states that an update begins with."""

    kind: Kind
    step: int  # of a rollout that of its head, else the one with the loss
    history: bool  # the first state is read with an estimate that was made for it
    visual: bool  # the estimate of the head is drawn for the step after it
    kept: tuple[Kept, Kept]  # of the predictions with a loss

    @property
    def redrawn(self) -> bool:
        """The update needs the frames of its video."""
        return self.visual


def flow_time(step: int, cfg: Config) -> float:
    return float((step - 1) / cfg.steps)


def scored(draw: Draw, cfg: Config) -> tuple[int, ...]:
    """Its steps with a loss. They share a weight of one."""
    if draw.kind != "rollout":
        return (draw.step,)
    return tuple(t for t in (draw.step + 1, draw.step + 2) if t <= cfg.steps)


def rolled(cfg: Config, number: int) -> float:
    """The share of the rollouts among the draws that are not the first step, at the
    update with this number. The first one is 1."""
    begin, end = cfg.rollout_rise
    return float(cfg.rollout * min(max((number - begin) / (end - begin), 0.0), 1.0))


def draws(cfg: Config, key: str, rollout: float, visual: float) -> list[Draw]:
    """From the seed and ``key`` alone, so a restart and a look ahead find the same.

    ``rollout`` is the share that ``rolled`` tells, and ``visual`` that among them.
    """
    rngs = {s: random.Random(f"{cfg.draws_of}:{cfg.seed}:{key}:{s}") for s in STREAMS}

    def step(between: tuple[int, int], uniform: float) -> int:
        low, high = between
        return low + int(uniform * (high - low + 1))

    found = []
    for _ in range(cfg.draws):
        kind, place, read, drawn = (rngs[s].random() for s in STREAMS[:-1])
        kept = residuals(cfg, rngs["residuals"]), residuals(cfg, rngs["residuals"])
        if kind < cfg.first:
            found.append(Draw("first", 1, False, False, kept))
        elif kind < cfg.first + (1 - cfg.first) * rollout:
            t = step(cfg.rollout_steps, place)
            earlier = cfg.rollout_history == "before" and t > 1
            found.append(Draw("rollout", t, earlier, drawn < visual, kept))
        else:
            t = step(cfg.basic_steps, place)
            found.append(Draw("basic", t, read < cfg.basic_history, False, kept))
    return found


def update_key(done: int) -> str:
    return f"update:{done}"


def of_update(cfg: Config, done: int) -> list[Draw]:
    """Those of the update after ``done`` updates."""
    number = done + 1
    visual = cfg.visual if number > cfg.visual_after else 0.0
    return draws(cfg, update_key(done), rolled(cfg, number), visual)


def watched(cfg: Config, name: str) -> list[Draw]:
    """Of a view of the validation, the same after any number of updates: with as many
    rollouts as at the end of the rise, and without a drawing, so no frames are read."""
    return draws(cfg, f"validation:{name}", cfg.rollout, 0.0)


def counted(found: Sequence[Draw]) -> dict[str, int]:
    """How many draws there are of every kind, and with a history and a drawing."""
    kinds = [d.kind for d in found]
    return {kind: kinds.count(kind) for kind in KINDS} | dict(
        basic_with_history=sum(d.history for d in found if d.kind == "basic"),
        visual=sum(d.visual for d in found),
    )
