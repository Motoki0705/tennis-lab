"""What a job has to know of the trainings of E038, see ``config`` for their names."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

from torch import nn

from src.utils.artifact_store import RcloneArtifactStore

from ..features.inputs import Row
from ..models.feedback import LimbFK
from ..selfcorrect import study
from ..selfcorrect.contacts import all_views
from ..selfcorrect.data import Views
from ..selfcorrect.order import Step
from ..selfcorrect.scope import FewViews, RecordsOnly, Scope, largest
from ..selfcorrect.timing import players_of
from ..training.data import Example
from ..training.pinned import GB
from ..training.saving import Saver
from .config import NAME, PATHS, PILOT, TRIAL, Config, load
from .network import SceneNetwork
from .run import Learner
from .schedule import Draw
from .tables import Files, Tables, open_files, states_of, with_soles
from .timing import plan_of, work

# Codes take half of the room of a BF16 grid. With this much, 10 of the 28 grids of the
# trial are in RAM, and the buffers read the other ones from the disk.
TRIAL_RAM = 27 * GB + 300_000_000
# Every kind of draw comes within a few updates, and the drawings before and after the
# checkpoint that a restart is tried from.
SHORT: Row = dict(rollout_rise=(4, 8), visual_after=10)
KEPT = "kept"  # the directory beside the outputs of a run


def kept_file(run: Path, step: int) -> Path:
    """Of the run in the directory ``run``, after so many updates."""
    return run / KEPT / f"step-{step}.ckpt"


def kept_steps(cfg: Row) -> list[int]:
    """The checkpoints that stay: all of the pilot, and of the run those where its draws
    begin to change, and its last one."""
    saved = range(cfg["checkpoint_every"], cfg["updates"] + 1, cfg["checkpoint_every"])
    if cfg["name"] == PILOT:
        return list(saved)
    wanted = {*cfg["rollout_rise"], cfg["visual_after"], cfg["updates"]}
    return [step for step in saved if step in wanted]


def carry(before: Path, run: Path) -> None:
    """To the run that goes on from the run ``before``."""
    (run / KEPT).mkdir()
    for path in (before / KEPT).glob("*"):
        os.link(path, run / KEPT / path.name)


def trial() -> Config:
    """The run with few updates, and all of its kinds of draws among them."""
    small = dict(
        name=TRIAL,
        draws_of=TRIAL,
        updates=80,
        warmup_updates=8,
        rollout_rise=(16, 32),
        visual_after=48,
        checkpoint_every=40,
        validate_every=40,
    )
    found: Config = Config.model_validate(load().model_dump() | small)
    return found


class Keeping(Saver):
    """Those of ``kept_steps`` stay on the server, also after the next ones have replaced
    them in the outputs and on Drive."""

    def _write(self, states: Sequence[Row], *, last: bool) -> list[Path]:
        written: list[Path] = super()._write(states, last=last)
        (state,) = states
        if state["step"] not in kept_steps(state["config"]):
            return written
        kept = kept_file(self.store.local_root.parent, state["step"])
        kept.parent.mkdir(exist_ok=True)
        kept.unlink(missing_ok=True)  # a restart may make an update once more
        os.link(written[0], kept)
        return written


class Study(study.Study):
    learner = Learner
    changes = True
    shortened: ClassVar[Row] = SHORT

    def __init__(self, name: str):
        if name not in (*PATHS, TRIAL):
            raise ValueError(f"Expected a training of {NAME}, not {name}")
        super().__init__(name)
        if name != TRIAL:
            (cfg,) = self.cfgs()
            self.saving, self.kept = Keeping, len(kept_steps(cfg.record()))

    def scopes(self) -> list[Scope[Config]]:
        if self.name == TRIAL:
            return [Scope(trial(), FewViews, TRIAL_RAM, (), RecordsOnly, True)]
        cfg = load(self.name)
        return [Scope(cfg, Views, None, (), RcloneArtifactStore, False)]

    def network(self, cfg: Config) -> nn.Module:
        return SceneNetwork(cfg)

    def targets(self, cfg: Config, identity: Row, root: Path) -> Files:
        where = root / "events.json", root / "feet.json"
        return open_files(cfg, *where, identity["inputs_sha256"])

    def taught(self, targets: Files, checkpoints: Path, fk: LimbFK) -> Tables:
        return with_soles(targets, checkpoints, fk)

    def counts(self, targets: Files, views: Sequence[Example], cfg: Config) -> Row:
        contacts: Row = all_views(targets.contacts, views, cfg)
        return contacts | states_of(targets, views)

    def hardest(self, cfg: Config, views: Sequence[Example]) -> list[Step]:
        """The largest views, with four drawings and with a usual mix of the draws."""
        drawn = plan_of(cfg, "rollout_with_drawing", cfg.draws)
        cases = "first", "basic_with_history", "rollout", "rollout_with_drawing"
        mixed = [d for case in cases for d in plan_of(cfg, case, 1)]
        return [
            Step(0, view, mirrored, plan)
            for view in largest([(e.frames, players_of(e)) for e in views])
            for mirrored, plan in ((False, drawn), (True, mixed))
        ]

    def logged(self, draw: Row) -> Draw:
        return Draw(**draw, kept=((), ()))

    def work(self, cfg: Config, frames: float, draws: Sequence[Any]) -> list[float]:
        found: list[float] = work(cfg, frames, draws)
        return found
