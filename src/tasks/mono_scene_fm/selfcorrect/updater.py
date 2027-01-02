"""One synchronized update from one view, for training, its check and the timing."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any, Generic, TypeVar

import torch
from torch import Tensor

from ..features.inputs import Row
from ..models.feedback import LimbFK
from ..models.state import Statistics
from ..training.data import Example
from ..training.runner import numbers
from .contacts import EventTable
from .network import SceneNetwork, Tokens
from .objective import Losses, described, losses
from .optimizer import Averages, Optimizer, without_gradient
from .schedule import Draw, draws_a_picture, of_update

Network = TypeVar("Network", bound=Tokens)


class BaseUpdater(ABC, Generic[Network]):
    """What every training does with its network, its draws and its losses."""

    def __init__(
        self,
        network: Network,
        fk: LimbFK,
        stats: Statistics,
        rng: torch.Generator,
        redraw: Any,
        events: EventTable | None = None,
        done: int = 0,
    ):
        self.network, self.fk, self.stats = network, fk, stats
        self.rng, self.redraw, self.events = rng, redraw, events
        self.optimizer = self.optimizes()
        self.averages = Averages(network)
        self.done = done
        self.previous: str | None = None  # example of the last completed update

    def optimizes(self) -> Optimizer:
        return Optimizer(self.network)

    @abstractmethod
    def draws(self) -> Sequence[Any]:
        """Those of the next update, see ``schedule.Planned``."""

    @abstractmethod
    def losses(
        self,
        example: Example,
        draws: Sequence[Any],
        frames: Tensor | None,
        mark: Callable[[str], None],
    ) -> Any:
        """With ``total`` and, if there are contacts, the ``counts`` of their targets."""

    @abstractmethod
    def described(self, found: Any) -> dict[str, Tensor]:
        """The losses for the log."""

    @abstractmethod
    def about(self, draws: Sequence[Any], found: Any) -> Row:
        """The ``draws`` of the update just made and what it ``found``, for the log."""

    def step(
        self,
        example: Example,
        frames: Callable[[], Tensor],
        *,
        plan: Sequence[Any] | None = None,
        mark: Callable[[str], None] = lambda part: None,
    ) -> Row:
        """``frames`` is asked if and only if a draw of this update is redrawn.

        Only a timing or a test gives another ``plan`` than the draws of the update.
        """
        device = self.rng.device
        cuda = device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        start = time.monotonic()
        draws = self.draws() if plan is None else plan
        pictures = draws_a_picture(draws)
        self.optimizer.zero_grad()
        found = self.losses(example, draws, frames() if pictures else None, mark)
        found.total.backward()
        mark("backward")
        try:
            loss = numbers(self.described(found))
            rate, norm = self.optimizer.step(self.done)
        except (FloatingPointError, RuntimeError) as exc:
            name = self.network.cfg.name
            exc.add_note(f"Update {self.done + 1} of {name}: {example.name}")
            exc.add_note(f"The update before it: {self.previous}")
            raise
        untouched = sum(1 for _ in without_gradient(self.network))
        self.averages.step()
        if cuda:
            # Not the whole device: the next grid is on its way on another stream.
            torch.cuda.current_stream(device).synchronize()
        mark("optimizer")
        self.done += 1
        self.previous = example.name
        row: Row = dict(
            step=self.done,
            name=example.name,
            flipped=bool(example.row.get("flipped")),
            frames=example.frames,
            learning_rate=rate,
            grad_norm_before_clip=norm,
            **self.about(draws, found),
            redrawn=pictures,  # else the weights behind a drawing stay as they are
            tensors_without_gradient=untouched,
            seconds=time.monotonic() - start,
            train=loss,
        )
        if found.counts is not None:
            row["targets"] = found.counts
        if cuda:
            row.update(
                peak_allocated=torch.cuda.max_memory_allocated(device),
                peak_reserved=torch.cuda.max_memory_reserved(device),
            )
        return row


class Updater(BaseUpdater[SceneNetwork]):
    """Of the conditions in ``config``."""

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
        return losses(
            self.network,
            self.fk,
            example,
            self.stats,
            draws,
            self.rng,
            self.redraw,
            frames,
            None if self.events is None else self.events.of(example),
            mark=mark,
        )

    def described(self, found: Losses) -> dict[str, Tensor]:
        result: dict[str, Tensor] = described(found)
        return result

    def about(self, draws: Sequence[Draw], found: Losses) -> Row:
        return dict(draws=[dict(s=d.s, kind=d.kind) for d in draws])
