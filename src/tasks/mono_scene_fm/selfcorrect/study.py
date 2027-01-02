"""What a job has to know of a training, beside the settings of its conditions.

``job`` is the same for all of them: it checks a training, runs it and lets it go on. It
asks a ``Study`` for the rest. This one is for E035 and E036, and ``rollout.study`` has that
of E038.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

from torch import nn

from ..features.inputs import Row
from ..models.feedback import LimbFK
from ..training.data import Example
from ..training.saving import Saver
from .config import NAME, SMOKE, TOGETHER, Common, conditions_of
from .contacts import EventTable, all_views
from .network import SceneNetwork
from .order import Step
from .run import BaseLearner, Learner
from .schedule import Draw
from .scope import Scope, largest, scope_of
from .timing import USUAL, WORST, plan_of, players_of, work


class Study:
    """Its processes get it from each other, so it is its name and nothing else."""

    learner: ClassVar[type[BaseLearner[Any]]] = Learner
    # If the kinds of the draws change along the run, the check times updates of all of it.
    # Else these are the first ones.
    changes: ClassVar[bool] = False
    # Of the short runs that tell whether a restart works, beside ``short_settings``.
    shortened: ClassVar[Row] = {}
    saving: type[Saver] = Saver
    kept: int = 0  # checkpoints that stay beside those that ``saving`` replaces

    def __init__(self, name: str):
        self.name = name

    def scopes(self) -> list[Scope[Any]]:
        """Of its conditions. The first one leads, see ``config.leading``."""
        return [scope_of(name) for name in conditions_of(self.name)]

    def cfgs(self) -> list[Common]:
        return [scope.cfg for scope in self.scopes()]

    def outputs(self) -> str:
        """The directory of the outputs of such trainings, see ``submit.sh``."""
        return "e035-train" if self.name in (NAME, SMOKE) else f"{self.name}-train"

    def places(self) -> dict[str, str]:
        """Where these outputs have the files of each condition."""
        names = conditions_of(self.name)
        return {name: name if self.name in TOGETHER else "" for name in names}

    def network(self, cfg: Any) -> nn.Module:
        return SceneNetwork(cfg)

    def targets(self, cfg: Any, identity: Row, root: Path) -> Any:
        """What teaches beside the labels of a view, of the version that the settings name.
        ``root`` has its files. None if there is nothing of that kind."""
        if cfg.events is None:
            return None
        if cfg.events.table_sha256 is None:
            raise ValueError(f"{cfg.name}: no table of the contacts has been chosen")
        path = root / "events.json"
        return EventTable(path, cfg.events.table_sha256, identity["inputs_sha256"])

    def taught(self, targets: Any, checkpoints: Path, fk: LimbFK) -> Any:
        """The same as the losses need it, see ``run.Parts.events``."""
        return targets

    def counts(self, targets: Any, views: Sequence[Example], cfg: Any) -> Row:
        found: Row = all_views(targets, views, cfg)
        return found

    def hardest(self, cfg: Any, views: Sequence[Example]) -> list[Step]:
        """The largest updates, with all draws redrawn and with a usual mix of them."""
        found = largest([(e.frames, players_of(e)) for e in views])
        return [
            Step(0, view, mirrored, plan_of(cfg, kinds))
            for view in found
            for mirrored, kinds in ((False, WORST), (True, USUAL))
        ]

    def logged(self, draw: Row) -> Any:
        """A draw as the log has it, for ``work``."""
        return Draw(draw["s"], draw["kind"], (), ())

    def work(self, cfg: Any, frames: float, draws: Sequence[Any]) -> list[float]:
        """What the seconds of an update are a sum of."""
        found: list[float] = work(cfg, frames, draws)
        return found
