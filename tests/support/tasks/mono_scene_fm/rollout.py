"""A small E038, with the clip, the body and the contacts of the small E035."""

from __future__ import annotations

from collections.abc import Generator, Iterable, Iterator, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
from torch import Tensor, nn

from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.models.transformer import PlayerSlots
from src.tasks.mono_scene_fm.redraw.marks import Marks
from src.tasks.mono_scene_fm.rollout.config import Config, load
from src.tasks.mono_scene_fm.rollout.feet import POINTS
from src.tasks.mono_scene_fm.rollout.foot_teacher import (
    STATES,
    UNKNOWN,
    Feet,
    FootTable,
)
from src.tasks.mono_scene_fm.rollout.geometry import History
from src.tasks.mono_scene_fm.rollout.network import Prediction, SceneNetwork
from src.tasks.mono_scene_fm.rollout.objective import Losses, losses
from src.tasks.mono_scene_fm.rollout.run import Learner
from src.tasks.mono_scene_fm.rollout.schedule import Draw, Kind
from src.tasks.mono_scene_fm.rollout.tables import Files, Tables
from src.tasks.mono_scene_fm.selfcorrect.data import FLIPPED
from src.tasks.mono_scene_fm.selfcorrect.geometry import Camera, PhysicalScene, joints
from src.tasks.mono_scene_fm.selfcorrect.order import Step
from src.tasks.mono_scene_fm.selfcorrect.run import Condition, Parts, train
from src.tasks.mono_scene_fm.training.data import Dataset, Example
from src.utils.artifact_store import LocalArtifactStore
from tests.support.tasks.mono_scene_fm.rally import EveryClip
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    CHANNELS,
    CPU,
    GRID,
    Renderer,
    Sticks,
    awake,
    example,
    film,
    statistics_of,
)

K = len(POINTS)


def tiny(**changes: Any) -> Config:
    """Twelve heads of eight channels, and short: the drawings begin after update 14."""
    cfg = load()
    spec = cfg.features.model_copy(update=dict(dim=CHANNELS, grid=GRID))
    small: dict[str, Any] = dict(
        features=spec.model_dump(),
        width=96,
        layers=2,
        redraw_layers=(2,),
        ffn_width=32,
        warmup_updates=2,
        updates=20,
        rollout_rise=(4, 8),
        visual_after=14,
    )
    return Config.model_validate(cfg.model_dump() | small | changes)


def decided(cfg: Config, table_sha256: str = "0" * 64) -> Config:
    """As if the values had been chosen, so that a training may begin."""
    events = cfg.events.model_copy(update=dict(table_sha256=table_sha256))
    feet = cfg.feet.model_copy(update=dict(table_sha256=table_sha256))
    return cfg.model_copy(update=dict(undecided=(), events=events, feet=feet))


def lively(cfg: Config | None = None, seed: int = 3) -> SceneNetwork:
    """As after some training: no gate and no output is zero."""
    torch.manual_seed(seed)
    found: SceneNetwork = awake(SceneNetwork(cfg or tiny()), seed)
    return found


def draw(kind: Kind, step: int, *, history: bool = False, visual: bool = False) -> Draw:
    full = ((1.0,) * 4,) * 2
    return Draw(kind, step, history, visual, (full, full))


class StickSoles(nn.Module):
    """Between two joints of each leg of ``Sticks``."""

    def forward(self, scene: Scene) -> Tensor:
        device = scene.ball.device
        body = joints(Sticks().to(device), Scene(*(x[None] for x in scene)))[0]
        heel, toe = body[:, :, [7, 8], None], body[:, :, [10, 11], None]
        along = torch.linspace(0, 1, K, device=device)[:, None]
        found: Tensor = heel + along * (toe - heel)
        return found


class EveryFoot(FootTable):
    """No file: every left foot stands on its heel, and every right one is in the air, then
    unknown and then slides. The floor is in the middle of the players."""

    def __init__(self) -> None:
        self.sha256 = "f" * 64

    def require(self, rows: Iterable[dict[str, Any]]) -> None:
        pass

    def of(self, example: Example) -> Feet:
        frames = example.frames
        states = np.full((frames, 4, 2), UNKNOWN)
        states[:, :, 0] = STATES.index("still")
        states[: frames // 3, :, 1] = STATES.index("air")
        states[-(frames // 3) :, :, 1] = STATES.index("sliding")
        still = np.zeros((frames - 1, 4, 2, K), bool)
        still[:, :, 0, :2] = True
        return Feet(states, still, np.full(4, 1.0))


def tables() -> Tables:
    return Tables(Files(EveryClip(), EveryFoot()), StickSoles())


class MarkedRenderer(Renderer):
    """Also keeps the marks."""

    def __init__(self) -> None:
        super().__init__()
        self.marks: list[Marks] = []

    def __call__(
        self,
        scene: PhysicalScene,
        camera: Camera,
        frames: Tensor,
        slots: PlayerSlots,
        marks: Marks | None = None,
    ) -> Tensor:
        assert marks is not None
        marks.check(scene.ball, scene.pelvis.shape[1])
        self.marks.append(marks)
        scene, camera = (type(x)(*(v.cpu() for v in x)) for x in (scene, camera))
        found = super().__call__(scene, camera, frames.cpu(), slots)
        return found.to(frames.device)


def one_update(
    network: SceneNetwork,
    draws: list[Draw],
    *,
    view: Example | None = None,
    key: str | None = None,
    seed: int = 0,
    redraw: MarkedRenderer | None = None,
    device: torch.device = CPU,
    **changes: Any,
) -> Losses:
    view = view or example(7)
    return losses(
        network,
        Sticks().to(device),
        view,
        statistics_of(view).to(device),
        draws,
        torch.Generator(device).manual_seed(seed),
        redraw or MarkedRenderer(),
        film(view.frames).to(device),
        tables(),
        key=key,
        **changes,
    )


def views(
    split: str, lengths: Sequence[int], *, mirrored: bool = False
) -> list[Example]:
    found = []
    for i, n in enumerate(lengths):
        e = example(n, seed=i + 50 * mirrored, name=f"{split}_{i}", split=split)
        row = dict(e.row, times=n) | ({FLIPPED: True} if mirrored else {})
        assert isinstance(e.features, Tensor)
        found.append(replace(e, row=row, features=e.features.bfloat16()))
    return found


class Film:
    """The frames of the views, and nothing to read them from."""

    def __init__(self, rows: Sequence[dict[str, Any]], device: torch.device = CPU):
        self.lengths, self.device = [r["times"] for r in rows], device
        self.totals: dict[str, float] = {}

    def __call__(self, order: Iterator[Step], /) -> Generator[Tensor]:
        return (film(self.lengths[step.view]).to(self.device) for step in order)


def small_run(
    cfg: Config,
    root: Path,
    renderer: MarkedRenderer,
    *,
    resume: Path | None = None,
    device: torch.device = CPU,
) -> dict[str, Any]:
    """A whole training of ``cfg`` on two views and their mirror images."""
    data = Dataset(
        views("train", (5, 6)) + views("train", (5, 6), mirrored=True),
        views("val", (4,)),
        dict(version="v"),
        pinned=True,
        stats=statistics_of(example(5)),
    )

    def encoded(x: Tensor) -> Tensor:
        raise AssertionError("encoded")

    opened = partial(Film, device=device)
    parts = Parts(Sticks().to(device), renderer, opened, encoded, tables())
    condition = Condition(cfg, parts, resume=resume, learner=Learner)
    (result,) = train([condition], data, LocalArtifactStore(root), "0" * 40, device)
    return result


class Pass(NamedTuple):
    """One call of a network, and what it gave."""

    state: Scene
    s: Tensor
    history: History | None
    redrawn: dict[int, Tensor]
    regularized: bool
    with_gradient: bool
    found: Prediction

    @property
    def read(self) -> History:
        assert self.history is not None
        return self.history

    @property
    def clean(self) -> Scene:
        """The ends of the paths, x + (1 - s) v."""
        pairs = zip(self.state, self.found.velocity, strict=True)
        return Scene(
            *(x + (1 - self.s.view(-1, *[1] * (x.dim() - 1))) * v for x, v in pairs)
        )


def watch(network: SceneNetwork) -> list[Pass]:
    """Every call from now on."""
    passes: list[Pass] = []
    run = network.forward

    def forward(state: Scene, s: Tensor, *args: Any, **options: Any) -> Prediction:
        found = run(state, s, *args, **options)
        seen = options["history"], dict(options["redrawn"]), options["kept"] is not None
        passes.append(Pass(state, s, *seen, torch.is_grad_enabled(), found))
        return found

    network.forward = forward  # type: ignore[method-assign]
    return passes
