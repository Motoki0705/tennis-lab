"""One update of E038, and its optimizer.

What only a drawing reaches learns at a rate of its own. Until the first drawing it has no
gradient, so neither a step nor the weight decay touches it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from torch import Tensor

from ..features.inputs import Row
from ..selfcorrect.optimizer import KINDS, Groups, Optimizer, Part, factor, split
from ..selfcorrect.updater import BaseUpdater
from ..training.data import Example
from .config import Config
from .network import SceneNetwork
from .objective import Losses, described, losses
from .schedule import Draw, counted, of_update, update_key

BEHIND_A_DRAWING = {"change", "redrawn", "modulate_redrawn"}


def visual_rate(cfg: Config, done: int) -> float:
    """Of the update after ``done`` updates."""
    step = done + 1 - cfg.visual_after
    highest: float = cfg.visual_learning_rate
    if step <= cfg.visual_warmup_updates:
        return float(highest * max(step, 0) / cfg.visual_warmup_updates)
    left = cfg.total - cfg.visual_after - cfg.visual_warmup_updates
    progress = min((step - cfg.visual_warmup_updates) / left, 1.0)
    return highest * 0.5 * (1 + math.cos(math.pi * progress))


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
        Part(chosen(False), lambda done: cfg.learning_rate * factor(cfg, done)),
        Part(chosen(True), lambda done: visual_rate(cfg, done)),
    ]


class Updater(BaseUpdater[SceneNetwork]):
    def optimizes(self) -> Optimizer:
        return Optimizer(self.network, parts_of(self.network))

    def draws(self) -> list[Draw]:
        return of_update(self.network.cfg, self.done)

    def losses(
        self,
        example: Example,
        draws: Sequence[Draw],
        frames: Tensor | None,
        mark: Callable[[str], None],
    ) -> Losses:
        if self.events is None:
            raise ValueError("The contacts are missing")
        return losses(
            self.network,
            self.fk,
            example,
            self.stats,
            draws,
            self.rng,
            self.redraw,
            frames,
            self.events.of(example),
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
        )
