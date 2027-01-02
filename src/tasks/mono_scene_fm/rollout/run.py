"""E038 in the run that E035 and E036 have, see ``selfcorrect.run.train``."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
from torch import Tensor

from ..selfcorrect.order import Step, steps
from ..selfcorrect.run import BaseLearner
from ..training.data import Example
from .config import Config
from .network import SceneNetwork
from .objective import described, losses
from .schedule import of_update, watched
from .updater import Updater


class Learner(BaseLearner[Config]):
    def new_network(self) -> SceneNetwork:
        return SceneNetwork(self.cfg)

    def new_updater(self, network: SceneNetwork, *args: Any) -> Updater:
        return Updater(network, *args)

    def order(self, views: int, start: int) -> Iterator[Step]:
        found: Iterator[Step] = steps(self.cfg, views, start, of_update)
        return found

    def watch(self, example: Example, rng: torch.Generator) -> dict[str, Tensor]:
        updater = self.updater
        if updater.events is None:
            raise ValueError("The tables of the contacts and the feet are missing")
        found = losses(
            updater.network,
            updater.fk,
            example,
            updater.stats,
            watched(self.cfg, example.name),
            rng,
            updater.redraw,
            None,
            updater.events,
            key=None,
        )
        return described(found)
