"""One unpadded 30 Hz clip. Poses contain the first two rows of each matrix."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from ..generate_dataset.inputs import Arrays


class Scene(NamedTuple):
    ball: Tensor  # F,3
    players: Tensor  # F,4,135
    static: Tensor  # 4,11

    def to(self, device: torch.device) -> Scene:
        return Scene(*(x.to(device) for x in self))

    @classmethod
    def from_arrays(cls, t: Arrays) -> Scene:
        frames = len(t["ball_3d"])
        return cls(
            torch.from_numpy(t["ball_3d"]),
            torch.from_numpy(
                np.concatenate(
                    (
                        t["player_position"],
                        t["root_6d"],
                        t["body_6d"].reshape(frames, 4, 126),
                    ),
                    -1,
                )
            ),
            torch.from_numpy(np.column_stack((t["smpl_betas"], t["scale"]))),
        )

    def arrays(self) -> Arrays:
        ball, players, static = (x.detach().cpu().numpy() for x in self)
        return dict(
            ball_3d=ball,
            player_position=players[..., :3],
            root_6d=players[..., 3:9],
            body_6d=players[..., 9:].reshape(len(ball), 4, 21, 6),
            smpl_betas=static[:, :10],
            scale=static[:, 10],
        )


def noise(frames: int, rng: torch.Generator) -> Scene:
    return Scene(
        *(
            torch.randn(shape, device=rng.device, generator=rng)
            for shape in ((frames, 3), (frames, 4, 135), (4, 11))
        )
    )


class Statistics(NamedTuple):
    mean: Scene
    std: Scene
    temporal_rms: Tensor | None = None

    def to(self, device: torch.device) -> Statistics:
        return Statistics(
            self.mean.to(device),
            self.std.to(device),
            None if self.temporal_rms is None else self.temporal_rms.to(device),
        )

    def normalize(self, target: Scene) -> Scene:
        return Scene(
            *(
                (x - mu) / sd
                for x, mu, sd in zip(target, self.mean, self.std, strict=True)
            )
        )

    def decode(self, state: Scene) -> Scene:
        return Scene(
            *(x * sd + mu for x, mu, sd in zip(state, self.mean, self.std, strict=True))
        )

    def constant(self, frames: int) -> Scene:
        ball, players, static = self.mean
        return Scene(ball.expand(frames, -1), players.expand(frames, -1, -1), static)
