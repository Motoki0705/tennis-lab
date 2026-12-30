"""SMPL-X 22-joint FK and COCO17 regression in the canonical court frame."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from src.submodules.configuration import SmplAssetPaths
from src.submodules.smpl_assets import SMPL_ASSET_SOURCES
from src.submodules.vendor.gvhmr.body_model import SmplxLite
from src.submodules.vendor.gvhmr.body_model.smplx_lite import batch_rigid_transform_v2
from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.tennis_scene.visualization.rendering.smpl_court import (
    load_smpl_joint_regressor,
)
from src.utils.geometry.rotation_conversions import rotation_6d_to_matrix

from ..models.state import Scene


@dataclass(frozen=True)
class Motion:
    ball: np.ndarray
    pelvis: np.ndarray
    rotation: np.ndarray
    relative: np.ndarray  # 22 joints, metres w.r.t. pelvis, still court-oriented
    coco: np.ndarray  # 17 joints, absolute metres

    def ordered(self, order: list[int]) -> Motion:
        return Motion(
            self.ball,
            self.pelvis[:, order],
            self.rotation[:, order],
            self.relative[:, order],
            self.coco[:, order],
        )


class Body:
    def __init__(self, model: SmplxLite, regression: Tensor, device: torch.device):
        # As in GVHMR SmplxLiteCoco17, skin only vertices that have a nonzero
        # coefficient. Include SMPL joint 0 for the scene's placement origin.
        active = regression.ne(0).any(0)
        self.regression = regression[:, active].to(device)
        model.v_template = model.v_template[active].clone()
        model.shapedirs = model.shapedirs[active].clone()
        model.posedirs = model.posedirs[:, active].clone()
        model.lbs_weights = model.lbs_weights[active].clone()
        self.model = model.eval().requires_grad_(False).to(device)
        self.device = device

    @classmethod
    def load(
        cls, checkpoint_root: Path, device: torch.device
    ) -> tuple[Body, dict[str, str]]:
        root = checkpoint_root.resolve(strict=True)
        paths = SmplAssetPaths(
            **{
                k: FileRef(root / src.checkpoint_path, src.sha256).verify()
                for k, src in SMPL_ASSET_SOURCES.items()
            }
        )
        directory = root / "body_models/smplx"
        model_sha = file_sha256(directory / "SMPLX_NEUTRAL.npz")
        model = SmplxLite(model_path=directory, smpl_assets=paths)
        pelvis = torch.from_numpy(
            load_smpl_joint_regressor(paths.smpl_neutral_joint_regressor)[:1]
        )
        coco = torch.load(
            paths.smpl_coco17_regressor, map_location="cpu", weights_only=False
        )
        mapping = torch.load(
            paths.smplx_to_smpl, map_location="cpu", weights_only=False
        )
        regression = torch.cat((pelvis, coco)) @ mapping.to_dense()
        return cls(model, regression, device), dict(
            smplx=model_sha, **{k: s.sha256 for k, s in SMPL_ASSET_SOURCES.items()}
        )

    def skeleton(self, scene: Scene) -> Motion:
        """Without the COCO joints. Only they need the skin, which takes most of the time."""
        ball, players, static = scene.to(self.device)
        pelvis, six = players[..., :3], players[..., 3:]
        rot = rotation_6d_to_matrix(six.unflatten(-1, (22, 6)))
        if not torch.allclose(
            rot @ rot.transpose(-1, -2),
            torch.eye(3, device=rot.device),
            atol=1e-4,
            rtol=0,
        ):
            raise ValueError("Degenerate generated 6D rotation")
        scale = static[:, None, 10:11]
        beta = static[:, :10]
        rest = self.model.get_skeleton(beta)[..., :22, :]
        joints, _ = batch_rigid_transform_v2(rot, rest[None], self.model.parents[:22])
        relative = (joints - joints[..., :1, :]) * scale
        coco = relative.new_zeros(*pelvis.shape[:-1], 0, 3)
        return Motion(
            *(
                x.detach().cpu().numpy()
                for x in (ball, pelvis, rot[..., 0, :, :], relative, coco)
            )
        )

    def __call__(self, scene: Scene) -> Motion:
        motion = self.skeleton(scene)
        _, players, static = scene.to(self.device)
        pelvis, six = players[..., :3], players[..., 3:]
        beta, scale = static[:, :10], static[:, None, 10:11]
        # The root 6D already contains the camera turn, yaw and axis conversion.
        chunks = []
        for pose in six.split(64):
            verts = self.model(
                body_pose=pose[..., 6:],
                betas=beta.expand(len(pose), -1, -1),
                global_orient=pose[..., :6],
                rotation_type="r6d",
            )
            root = self.regression[:1] @ verts
            chunks.append(self.regression[1:] @ (verts - root))
        coco = torch.cat(chunks) * scale + pelvis[..., None, :]
        return replace(motion, coco=coco.detach().cpu().numpy())
