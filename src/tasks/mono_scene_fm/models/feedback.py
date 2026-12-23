"""SMPL-X FK in FP32. No skinning, CPU readback, or per-joint dispatch."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.tennis_scene.analytics.ingest.input_files import FileRef
from src.utils.geometry.rotation_conversions import rotation_6d_to_matrix

from ..skeleton.store import Skeleton
from .state import Scene

SMPL_SHA = "376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992"
COCO_LIMBS = (16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8)


def residual(obs: Skeleton, xyz: Tensor | None, limit: float) -> Tensor:
    """XY difference in 32px units, observed, behind camera, previous estimate."""
    return pixel_residual(obs.camera, obs.joints[:, :, 5:], xyz, limit)


def pixel_residual(
    calibration: Tensor, points: Tensor, xyz: Tensor | None, limit: float
) -> Tensor:
    """Projection minus measurement, for joints or a ball in the same camera."""
    seen = points[..., 3:]
    if xyz is None:
        zeros = torch.zeros_like(seen)
        return torch.cat((zeros, zeros, seen, zeros, zeros), -1)
    k, r, t = calibration.split((3, 3, 1), -1)
    camera = xyz @ r.T + t.T
    behind = camera[..., 2:] <= 0
    pixels = camera @ k.T
    xy = pixels[..., :2] / torch.where(behind, 1.0, pixels[..., 2:])
    delta = ((xy - points[..., :2]) / 32).clamp(-limit, limit)
    delta = torch.where(behind | (seen == 0), 0.0, delta)
    return torch.cat((delta, seen, behind, torch.ones_like(seen)), -1)


class LimbFK(nn.Module):
    template: Tensor
    dirs: Tensor
    levels: Tensor
    limbs: Tensor

    def __init__(self, checkpoint_root: Path):
        super().__init__()
        path = FileRef(
            checkpoint_root / "body_models/smplx/SMPLX_NEUTRAL.npz", SMPL_SHA
        ).verify()
        with np.load(path, allow_pickle=False) as z:
            reg = torch.from_numpy(z["J_regressor"][:22]).float()
            template = reg @ torch.from_numpy(z["v_template"]).float()
            dirs = torch.einsum(
                "jv,vck->jck", reg, torch.from_numpy(z["shapedirs"][:, :, :10]).float()
            )
            parents = torch.from_numpy(z["kintree_table"][0, :22].astype(np.int64))
        parents[0] = 22  # identity sentinel
        # Each round doubles the length of the composed kinematic chain.
        index = torch.cat((parents, torch.tensor([22])))
        levels = []
        while not torch.all(index == 22):
            levels.append(index)
            index = index[index]
        for name, tensor in dict(
            template=template,
            dirs=dirs,
            levels=torch.stack(levels),
            limbs=torch.tensor(COCO_LIMBS),
        ).items():
            self.register_buffer(name, tensor, persistent=False)

    def forward(self, scene: Scene) -> Tensor:
        rest = self.template + torch.einsum(
            "pk,jck->pjc", scene.static[:, :10], self.dirs
        )
        parents = self.levels[0, 1:22]
        offset = F.pad(rest[:, 1:] - rest.index_select(1, parents), (0, 0, 1, 0))
        rot = rotation_6d_to_matrix(scene.players[..., 3:].unflatten(-1, (22, 6)))
        local = torch.cat((rot, offset.expand(len(rot), -1, -1, -1).unsqueeze(-1)), -1)
        homogeneous = F.pad(local, (0, 0, 0, 1))
        homogeneous[..., 3, 3] = 1
        eye = torch.eye(4, device=rot.device).expand(*rot.shape[:2], 1, 4, 4)
        transforms = torch.cat((homogeneous, eye), 2)
        for level in self.levels.unbind():
            transforms = transforms.index_select(2, level) @ transforms
        relative = transforms.index_select(2, self.limbs)[..., :3, 3]
        return relative * scene.static[:, None, 10:] + scene.players[..., None, :3]
