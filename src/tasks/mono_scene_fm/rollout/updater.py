"""One update of E038, and its optimizer.

The rate of the body falls until the drawings begin, and is even from there on. What only a
drawing reaches learns at a rate of its own. Until the first drawing it has no gradient, so
neither a step nor the weight decay touches it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from torch import Tensor

from ..features.inputs import Row
from ..selfcorrect.optimizer import KINDS, Groups, Optimizer, Part, split
from ..selfcorrect.updater import BaseUpdater
from ..training.data import Example
from .config import Config
from .network import SceneNetwork
from .objective import Losses, described, losses
from .schedule import Draw, counted, of_update, update_key
from .terms import NEAR_LIMITS

BEHIND_A_DRAWING = {"change", "redrawn", "modulate_redrawn"}


def body_rate(cfg: Config, done: int) -> float:
    """Of the update after ``done`` updates: up, down in half a cosine, and even."""
    step, begun = done + 1, cfg.warmup_updates
    highest, lowest = cfg.learning_rate, cfg.tuned_learning_rate
    if step <= begun:
        return float(highest * step / begun)
    progress = min((step - begun) / (cfg.visual_after - begun), 1.0)
    return float(lowest + (highest - lowest) * (1 + math.cos(math.pi * progress)) / 2)


def visual_rate(cfg: Config, done: int) -> float:
    return float(cfg.visual_learning_rate * (done >= cfg.visual_after))


def parts_of(network: SceneNetwork) -> list[Part]:
    """Every parameter once: the body, and then what only a drawing reaches."""
    cfg, every = network.cfg, split(network)

    def chosen(visual: bool) -> Groups:
        return {
            kind: {
                name: value
                for name, value in every[kind].items()
                if visual != BEHIND_A_DRAWING.isdisjoint(name.split("."))
            }
            for kind in KINDS
        }

    return [
        Part(chosen(False), lambda done: body_rate(cfg, done)),
        Part(chosen(True), lambda done: visual_rate(cfg, done)),
    ]


class Updater(BaseUpdater[SceneNetwork]):
    def optimizes(self) -> Optimizer:
        return Optimizer(self.network, parts_of(self.network))

    def draws(self) -> list[Draw]:
        found: list[Draw] = of_update(self.network.cfg, self.done)
        return found

    def losses(
        self,
        example: Example,
        draws: Sequence[Draw],
        frames: Tensor | None,
        mark: Callable[[str], None],
    ) -> Losses:
        if self.events is None:
            raise ValueError("The tables of the contacts and the feet are missing")
        return losses(
            self.network,
            self.fk,
            example,
            self.stats,
            draws,
            self.rng,
            self.redraw,
            frames,
            self.events,
            key=update_key(self.done),
            mark=mark,
        )

    def described(self, found: Losses) -> dict[str, Tensor]:
        return described(found)

    def about(self, draws: Sequence[Draw], found: Losses) -> Row:
        return dict(
            # Of the update just made, which ``done`` counts by now.
            visual_learning_rate=visual_rate(self.network.cfg, self.done - 1),
            draws=[
                dict(kind=d.kind, step=d.step, history=d.history, visual=d.visual)
                for d in draws
            ],
            kinds=counted(draws),
            calls=found.calls,
            # What ``lowest_fraction`` and ``highest_fraction`` count in the losses.
            near_limits_share_of_range=NEAR_LIMITS,
        )
