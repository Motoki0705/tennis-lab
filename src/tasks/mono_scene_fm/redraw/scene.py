"""Draw a predicted scene into the untouched video, and encode the result again."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from src.utils.geometry.rotation_conversions import rotation_6d_to_matrix

from ..features import encoders
from ..features.backbones import Backbone
from ..generate_dataset.inputs import IMAGE_SIZE
from ..models.state import Scene
from ..models.transformer import PlayerSlots
from .body import Bodies
from .raster import NEAR, Camera, Rasterizer, inside

# By slot, so an empty slot does not change the colour of the others. Near players are
# red and green, far ones blue and yellow. The ball is none of them.
COLOURS = ((255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0))
OPACITY = 35  # percent of a player's colour
RING = (6.0, 8.0)  # pixels from the ball, both included
MAGENTA = (255, 0, 255)


@dataclass(frozen=True)
class DrawnScene:
    """Physical units. P counts the players that are there, in the order of their slots."""

    ball: Tensor  # T,3
    pelvis: Tensor  # T,P,3
    rotation: Tensor  # T,P,22,3,3: the whole body in the court, then 21 joints
    betas: Tensor  # P,10
    scale: Tensor  # P

    @classmethod
    def of(cls, scene: Scene, slots: PlayerSlots) -> DrawnScene:
        """The occupied slots of a decoded scene, which always has four."""
        there = [i for i, found in enumerate(slots) if found]
        players, static = scene.players[:, there].float(), scene.static[there].float()
        with torch.autocast(players.device.type, enabled=False):
            rotation = rotation_6d_to_matrix(players[..., 3:].unflatten(-1, (22, 6)))
        return cls(
            scene.ball.float(),
            players[..., :3],
            rotation,
            static[:, :10],
            static[:, 10],
        )

    def check(self, frames: Tensor, slots: PlayerSlots) -> None:
        t, p = self.pelvis.shape[:2]
        shapes = dict(
            ball=(t, 3),
            pelvis=(t, p, 3),
            rotation=(t, p, 22, 3, 3),
            betas=(p, 10),
            scale=(p,),
        )
        found = {name: tuple(getattr(self, name).shape) for name in shapes}
        if found != shapes or p != sum(slots) or p == 0:
            raise ValueError(f"Expected {shapes} for {sum(slots)} players, got {found}")
        if (
            frames.shape != (t, *IMAGE_SIZE[::-1], 3)
            or frames.dtype != torch.uint8
            or frames.device != self.ball.device
        ):
            raise ValueError("Expected uint8 frames [T,448,768,3] beside the scene")
        finite = torch.stack(
            [getattr(self, name).isfinite().all() for name in shapes]
        ).all()
        if not finite:
            raise ValueError("A scene to draw has to be finite")

    def part(self, start: int, end: int) -> DrawnScene:
        return DrawnScene(
            self.ball[start:end],
            self.pelvis[start:end],
            self.rotation[start:end],
            self.betas,
            self.scale,
        )


def mix(frames: Tensor, owner: Tensor, slots: PlayerSlots) -> Tensor:
    """Whole numbers throughout, so a pixel of a player has one possible value."""
    colours = torch.tensor(
        [(0, 0, 0), *(c for c, there in zip(COLOURS, slots, strict=True) if there)],
        dtype=torch.int32,
        device=frames.device,
    )
    painted = colours[owner.long()] * OPACITY
    mixed = (frames.int() * (100 - OPACITY) + painted + 50).div(
        100, rounding_mode="floor"
    )
    return torch.where(owner[..., None] > 0, mixed, frames.int()).to(torch.uint8)


def ring(frames: Tensor, ball: Tensor, camera: Camera) -> Tensor:
    """An opaque ring in front of everything. The pixels of the ball itself stay.

    A ball nearer than ``NEAR``, or behind the camera, has none. Of a ball beside the
    image, the part of the ring inside it is drawn.
    """
    view = camera.view(ball)
    front = view[:, 2] >= NEAR
    centre = (view @ camera.K.T)[:, :2] / torch.where(front, view[:, 2], 1.0)[:, None]
    width, height = IMAGE_SIZE
    x = torch.arange(width, device=ball.device) - centre[:, :1]
    y = torch.arange(height, device=ball.device) - centre[:, 1:]
    square = x[:, None, :].square() + y[:, :, None].square()
    on = (square >= RING[0] ** 2) & (square <= RING[1] ** 2) & front[:, None, None]
    return torch.where(on[..., None], frames.new_tensor(MAGENTA), frames)


class Redraw:
    """``Redraw(scene, camera, frames, slots)``: the features of the drawn video.

    ``frames`` are the untouched video and stay as they are. Windows, preparation and
    precision are those of the stored features. Nothing here has a gradient.
    """

    def __init__(
        self,
        config: Backbone,
        encoder: Any,
        bodies: Bodies,
        rasterizer: Rasterizer,
        *,
        batch: int = 64,
    ):
        if any(p.requires_grad for p in encoder.parameters()) or encoder.training:
            raise ValueError("Expected a frozen encoder")
        self.config, self.encoder = config, encoder
        self.bodies, self.rasterizer = bodies, rasterizer
        self.batch = batch  # frames that are drawn at a time

    def draw(
        self, scene: DrawnScene, camera: Camera, frames: Tensor, slots: PlayerSlots
    ) -> Tensor:
        """[T,448,768,3] uint8."""
        scene.check(frames, slots)
        parts = []
        with torch.no_grad(), torch.autocast(frames.device.type, enabled=False):
            for start in range(0, len(frames), self.batch):
                end = min(start + self.batch, len(frames))
                now = scene.part(start, end)
                view = camera.view(
                    self.bodies(now.pelvis, now.rotation, now.betas, now.scale)
                )
                owner = self.rasterizer(view, inside(view), camera)
                parts.append(
                    ring(mix(frames[start:end], owner, slots), now.ball, camera)
                )
        return torch.cat(parts)

    def encode(self, frames: Tensor) -> Tensor:
        """BF16 [ceil(T/2),28,48,768] on the device of ``frames``."""
        with (
            torch.no_grad(),
            torch.autocast(
                frames.device.type, dtype=torch.bfloat16, cache_enabled=False
            ),
        ):
            grid, _ = encoders.encode_video(
                self.config,
                len(frames),
                lambda i, j: encoders.forward(self.config, self.encoder, frames[i:j]),
                device=frames.device,
                seams=False,
            )
        return grid

    def __call__(
        self, scene: DrawnScene, camera: Camera, frames: Tensor, slots: PlayerSlots
    ) -> Tensor:
        return self.encode(self.draw(scene, camera, frames, slots))
