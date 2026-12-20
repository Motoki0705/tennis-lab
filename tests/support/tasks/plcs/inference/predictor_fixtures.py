from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn


class _FixedRotationModel(nn.Module):
    def __init__(self, rotation: Tensor) -> None:
        super().__init__()
        self.register_buffer("rotation", rotation)

    def forward(
        self,
        *,
        human_kp: Tensor,
        court_kp: Tensor,
        human_vis: Tensor,
        padding_mask: Tensor,
        court_vis: Tensor,
    ) -> dict[str, Tensor]:
        del human_kp, court_kp, human_vis, padding_mask, court_vis
        rotation = cast(Tensor, self.rotation)
        return {
            "position": torch.ones(
                *rotation.shape[:-1],
                3,
                device=rotation.device,
                dtype=rotation.dtype,
            ),
            "rotation": rotation,
        }
