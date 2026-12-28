"""Full SMPL-X meshes of the players in the court frame, where the scene puts them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from src.submodules.configuration import SmplAssetPaths
from src.submodules.smpl_assets import SMPL_ASSET_SOURCES
from src.submodules.vendor.gvhmr.body_model import SmplxLite
from src.tennis_scene.analytics.ingest.input_files import FileRef
from src.tennis_scene.visualization.rendering.smpl_court import (
    load_smpl_joint_regressor,
)
from src.utils.geometry.rotation_conversions import matrix_to_rotation_6d

from ..models.feedback import SMPL_SHA


class Bodies(nn.Module):
    """The placement of ``evaluation.body``: SMPL joint 0 of the mesh is the pelvis."""

    root: Tensor
    faces: Tensor

    def __init__(self, checkpoint_root: Path):
        super().__init__()
        base = checkpoint_root.resolve(strict=True)
        paths = SmplAssetPaths(
            **{
                k: FileRef(base / source.checkpoint_path, source.sha256).verify()
                for k, source in SMPL_ASSET_SOURCES.items()
            }
        )
        directory = base / "body_models/smplx"
        FileRef(directory / "SMPLX_NEUTRAL.npz", SMPL_SHA).verify()
        self.model = SmplxLite(model_path=directory, smpl_assets=paths)
        joint = torch.from_numpy(
            load_smpl_joint_regressor(paths.smpl_neutral_joint_regressor)[:1]
        )
        mapping = torch.load(paths.smplx_to_smpl, map_location="cpu", weights_only=True)
        self.register_buffer("root", joint @ mapping.to_dense(), persistent=False)
        faces = torch.from_numpy(self.model.faces.astype(np.int32))
        self.register_buffer("faces", faces, persistent=False)
        self.eval().requires_grad_(False)

    def forward(
        self, pelvis: Tensor, rotation: Tensor, betas: Tensor, scale: Tensor
    ) -> Tensor:
        """[T,P,V,3] in metres, from [T,P,3], [T,P,22,3,3], [P,10] and [P]."""
        six = matrix_to_rotation_6d(rotation).flatten(-2)
        vertices = self.model(
            body_pose=six[..., 6:],
            betas=betas.expand(len(six), -1, -1),
            global_orient=six[..., :6],
            rotation_type="r6d",
        )
        centred = vertices - self.root @ vertices
        placed: Tensor = centred * scale[:, None, None] + pelvis[..., None, :]
        return placed
