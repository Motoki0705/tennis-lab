"""A small E035: a network of a few thousand weights, a clip, a body and a renderer."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils._python_dispatch import _disable_current_modes

from src.tasks.mono_scene_fm.evaluation.body import Motion
from src.tasks.mono_scene_fm.models.feedback import LimbFK
from src.tasks.mono_scene_fm.models.state import Scene, Statistics
from src.tasks.mono_scene_fm.models.transformer import PlayerSlots
from src.tasks.mono_scene_fm.selfcorrect.config import CONDITIONS, NAME, Config, load
from src.tasks.mono_scene_fm.selfcorrect.geometry import Camera, PhysicalScene, joints
from src.tasks.mono_scene_fm.selfcorrect.network import SceneNetwork
from src.tasks.mono_scene_fm.selfcorrect.schedule import Draw, Kind
from src.tasks.mono_scene_fm.training.data import Example
from src.utils.geometry.rotation_conversions import rotation_6d_to_matrix

GRID, CHANNELS = (2, 3), 8
CPU = torch.device("cpu")
DOUBLES: PlayerSlots = (True, True, True, True)
SINGLES: PlayerSlots = (True, False, True, False)
K = np.array([[600.0, 0, 383.5], [0, 600, 223.5], [0, 0, 1]])
# Behind the near baseline, 3 m up, level: x to the right, z of the camera to +Y.
R = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
CENTRE = np.array([0.0, -20.0, 3.0])
PLACES = np.array([[-3.0, -9, 0.9], [2, -7, 0.9], [-2, 8, 0.9], [3, 10, 0.9]])


def decided(cfg: Config, table_sha256: str = "0" * 64) -> Config:
    """As if the values had been chosen, so that a training may begin."""
    changes: dict[str, object] = {}
    if cfg.events is not None:
        chosen = dict(decided=True, table_sha256=table_sha256)
        changes["events"] = cfg.events.model_copy(update=chosen)
    if cfg.physics is not None:
        changes["physics"] = cfg.physics.model_copy(update=dict(decided=True))
    return cfg.model_copy(update=changes)


def tiny(condition: str = NAME, **changes: object) -> Config:
    cfg = load(CONDITIONS[condition])
    spec = cfg.features.model_copy(update=dict(dim=CHANNELS, grid=GRID))
    small = dict(
        features=spec, width=16, heads=2, layers=6, ffn_width=24, warmup_updates=2
    )
    values = cfg.model_dump() | small | dict(updates=20) | changes
    values["features"] = values["features"].model_dump()
    return decided(Config.model_validate(values))


class Sticks(LimbFK):
    """22 joints on straight sticks from the pelvis, each turned by its own rotation."""

    offsets: Tensor

    def __init__(self) -> None:
        torch.nn.Module.__init__(self)
        rng = torch.Generator().manual_seed(7)
        offsets = torch.randn(22, 3, generator=rng) * 0.4
        offsets[0] = 0
        self.register_buffer("offsets", offsets)

    def relative(self, scene: Scene) -> Tensor:
        turn = rotation_6d_to_matrix(scene.players[..., 3:].unflatten(-1, (22, 6)))
        size = 1 + 0.1 * scene.static[:, :10].mean(-1)
        found = (turn @ self.offsets[..., None]).squeeze(-1)
        return found * (size * scene.static[:, 10])[:, None, None]


def stick_figure(scene: Scene) -> Motion:
    """The body of ``Sticks`` for the scores of the evaluation."""
    pelvis = scene.players[..., :3].cpu().numpy()
    return Motion(
        scene.ball.cpu().numpy(),
        pelvis,
        rotation_6d_to_matrix(scene.players[..., 3:9]).cpu().numpy(),
        Sticks().relative(scene).cpu().numpy(),
        np.zeros((*pelvis.shape[:2], 17, 3), np.float32),
    )


def teacher(frames: int, slots: PlayerSlots, seed: int = 0) -> dict[str, np.ndarray]:
    """The players sway around four places. What an empty slot holds is noise."""
    rng = np.random.default_rng(seed)
    here = np.tile(np.array(slots), (frames, 1))
    turn = np.eye(3, dtype=np.float32)[:2].reshape(6)
    ball = np.stack(
        [np.linspace(-2, 2, frames), np.linspace(-8, 9, frames), np.full(frames, 1.5)],
        1,
    )
    labels = dict(
        ball_3d=ball,
        ball_weight=np.arange(frames) % 4 != 3,
        ball_in_play=np.ones(frames),
        cam0_frame=2 * np.arange(frames),
        player_position=PLACES + rng.normal(0, 0.1, (frames, 4, 3)),
        root_6d=turn + rng.normal(0, 0.05, (frames, 4, 6)),
        body_6d=turn + rng.normal(0, 0.05, (frames, 4, 21, 6)),
        player_weight=here,
        player_pelvis_weight=here,
        smpl_betas=rng.normal(0, 0.3, (4, 10)),
        scale=np.array([1.0, 0.95, 1.05, 1.1]),
        # Triangulated in every frame, and where the body has them: the wrists alone.
        player_kp_3d_vis=np.tile(here[..., None], 17),
        player_kp_3d=np.zeros((frames, 4, 17, 3)),
    )
    found = {k: np.asarray(v, np.float32) for k, v in labels.items()}
    with _disable_current_modes():  # with values on a pretended GPU, too
        body = joints(Sticks(), Scene(*(x[None] for x in Scene.from_arrays(found))))
        found["player_kp_3d"][:, :, 9:11] = body[0, :, :, 20:22].numpy()
    return found | dict(player_kp_3d_vis=found["player_kp_3d_vis"] > 0)


def example(
    frames: int = 5,
    slots: PlayerSlots = DOUBLES,
    seed: int = 0,
    name: str = "clip_000",
    split: str = "train",
) -> Example:
    rng = torch.Generator().manual_seed(seed + 100)
    features = torch.randn((frames + 1) // 2, *GRID, CHANNELS, generator=rng)
    table = dict(frame=np.arange(frames), K=K, R=R, t=-R @ CENTRE, half_turn=False)
    return Example(
        dict(clip=name, camera="cam0", split=split),
        table,
        teacher(frames, slots, seed),
        features,
        player_slots=slots,
    )


def statistics_of(e: Example) -> Statistics:
    """The same for every example, and different in every slot."""
    players = torch.zeros(4, 135)
    players[:, :3] = torch.tensor(PLACES)
    players[:, 3:] = torch.tensor([1.0, 0, 0, 0, 1, 0]).repeat(22)
    static = torch.zeros(4, 11)
    static[:, 10] = 1
    return Statistics(
        Scene(torch.tensor([0.0, 0, 1]), players, static),
        Scene(
            torch.tensor([2.0, 5, 1]),
            torch.full((4, 135), 0.1) * (1 + torch.arange(4))[:, None],
            torch.full((4, 11), 0.2),
        ),
    )


def camera_of(e: Example) -> Camera:
    k, r, t = (torch.tensor(e.table[n], dtype=torch.float32) for n in ("K", "R", "t"))
    return Camera(k, r, t)


def awake(network: SceneNetwork, seed: int = 3) -> SceneNetwork:
    """As after some training: no gate and no output is zero."""
    rng = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in network.parameters():
            if not p.any():
                p.copy_(torch.randn(p.shape, generator=rng) * 0.05)
    return network


def kept_all(cfg: Config) -> tuple[tuple[float, ...], ...]:
    return ((1.0,) * 4,) * cfg.layers


def draw(cfg: Config, s: float, kind: Kind) -> Draw:
    return Draw(s, kind, kept_all(cfg), kept_all(cfg))


class Renderer:
    """In place of the real one: features that depend on the scene, and a record."""

    def __init__(self) -> None:
        self.scenes: list[PhysicalScene] = []
        self.frames: list[Tensor] = []

    def __call__(
        self, scene: PhysicalScene, camera: Camera, frames: Tensor, slots: PlayerSlots
    ) -> Tensor:
        assert not torch.is_grad_enabled()
        assert frames.dtype == torch.uint8 and scene.pelvis.shape[1] == sum(slots)
        self.scenes.append(scene)
        self.frames.append(frames.clone())
        steps = (len(scene.ball) + 1) // 2
        level = scene.ball[::2].mean(-1) + scene.pelvis[::2].mean((-1, -2))
        rng = torch.Generator().manual_seed(11)
        pattern = torch.randn(*GRID, CHANNELS, generator=rng)
        return level[:steps, None, None, None].to(torch.float32) * pattern


def film(frames: int) -> Tensor:
    return torch.zeros(frames, 4, 6, 3, dtype=torch.uint8)


def parameters(network: SceneNetwork) -> dict[str, Tensor]:
    return {k: v.detach().clone() for k, v in network.named_parameters()}


def gradients(network: SceneNetwork) -> dict[str, Tensor | None]:
    return {
        k: None if v.grad is None else v.grad.clone()
        for k, v in network.named_parameters()
    }


def names_behind(network: SceneNetwork, parts: Sequence[str]) -> set[str]:
    return {
        k
        for k, _ in network.named_parameters()
        if any(p in k.split(".") for p in parts)
    }
