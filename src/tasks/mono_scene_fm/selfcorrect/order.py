"""Which view every update takes, and which updates need its original frames.

Everything follows from the configuration and the number of the update. Whoever reads the
features and the frames can therefore look ahead as far as there is room for them.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import islice
from typing import NamedTuple

import torch

from .config import Config
from .schedule import Draw, draws_a_picture, of_update


class Step(NamedTuple):
    """One update. An epoch has every view twice, as it is and mirrored."""

    done: int  # the updates before it
    view: int  # position in the training rows of ``allmatch.data.AllMatch``
    mirrored: bool
    draws: list[Draw]

    @property
    def redrawn(self) -> bool:
        return bool(draws_a_picture(self.draws))


def steps(cfg: Config, views: int, start: int = 0) -> Iterator[Step]:
    """The updates after ``start`` ones, without an end: ``cfg.updates`` may be open."""
    epoch, first = divmod(start, 2 * views)
    done = start
    while True:
        # The permutation of ``training.runner.order_at``, drawn once for an epoch.
        rng = torch.Generator().manual_seed(cfg.seed + epoch)
        order = torch.randperm(2 * views, generator=rng).tolist()
        for index in islice(order, first, None):
            mirrored, view = divmod(index, views)
            yield Step(done, view, bool(mirrored), of_update(cfg, done))
            done += 1
        epoch, first = epoch + 1, 0


def films(cfg: Config, views: int, start: int, end: int) -> Iterator[Step]:
    """Those of the updates ``start`` to ``end`` - 1 that draw, in their order.

    Their frames are needed in this order and once each, mirrored where the step says so.
    """
    return (
        step for step in islice(steps(cfg, views, start), end - start) if step.redrawn
    )
