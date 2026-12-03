"""Rebuild posed geometry with the verified body and mesh regressors."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from numpy.typing import NDArray

from src.submodules.configuration import SmplAssetPaths
from src.submodules.models import SmplVertexReconstructor
from src.submodules.vendor.gvhmr.body_model import load_smpl_faces
from src.tennis_scene.pipeline.components.body.types import (
    BodyParameters,
    NativeSMPLParameters,
)
from src.tennis_scene.player_motion_refinement.contracts import (
    LOCAL_JOINTS,
    BodyModelIdentity,
    MotionState,
    Origin,
)
from src.utils.checksum import dual_sha256

GVHMR_GEOMETRY = "smplx_supermotion_smpl_coco17"


class VertexReconstructor(Protocol):
    def reconstruct(self, smpl_params: dict[str, torch.Tensor]) -> torch.Tensor: ...


def regress_court_joints(
    local: NDArray[np.float32],
    rotation: NDArray[np.float64],
    root_m: NDArray[np.float32],
    regressor: NDArray[np.float32],
    indices: NDArray[np.int64],
) -> NDArray[np.float32]:
    """Regress joints from the placed vertices using the saved mesh topology."""
    # Transform before regression to include the exact translation even when
    # the stored regressor's rows sum to ~1.
    world = local[:, indices] @ rotation.swapaxes(-2, -1) + root_m[:, None]
    return np.asarray(
        np.einsum("jv,bvc->bjc", regressor[:, indices], world), np.float32
    )


@dataclass(frozen=True)
class MeshGeometry:
    identity: BodyModelIdentity
    model: VertexReconstructor
    coco_regressor: NDArray[np.float32]
    root_regressor: NDArray[np.float32]
    joint_vertices: NDArray[np.int64] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        vertices = self.identity.vertex_count
        if (
            self.coco_regressor.shape != (17, vertices)
            or self.root_regressor.shape != (vertices,)
            or self.identity.local_joints != LOCAL_JOINTS
            or not np.allclose(self.coco_regressor.sum(-1), 1, atol=1e-4)
            or not np.isclose(self.root_regressor.sum(), 1, atol=1e-4)
        ):
            raise ValueError("Joint regressors must match the saved mesh topology")
        object.__setattr__(
            self, "joint_vertices", np.flatnonzero(self.coco_regressor.any(0))
        )

    def local_mesh(
        self,
        pose: NDArray[np.float32],
        betas: NDArray[np.float32],
        scale: NDArray[np.float64],
    ) -> NDArray[np.float32]:
        zero: NDArray[np.float32] = np.zeros((len(pose), 3), np.float32)
        body = BodyParameters(pose, zero, betas, zero)
        vertices = self.model.reconstruct(body.tensors()).numpy()
        if (
            vertices.shape != (len(pose), self.identity.vertex_count, 3)
            or not np.isfinite(vertices).all()
        ):
            raise ValueError("Body model returned incompatible mesh geometry")
        center = np.einsum("v,bvc->bc", self.root_regressor, vertices)
        return np.asarray(
            (vertices - center[:, None]) * scale[:, None, None], np.float32
        )

    def court_joints(
        self,
        local: NDArray[np.float32],
        rotation: NDArray[np.float64],
        root_m: NDArray[np.float32],
    ) -> NDArray[np.float32]:
        return regress_court_joints(
            local, rotation, root_m, self.coco_regressor, self.joint_vertices
        )


def native_smpl_parameters(parameters: BodyParameters) -> NativeSMPLParameters:
    """Export the named 21 body joints to SMPL, with both terminal hands neutral."""
    if type(parameters) is not BodyParameters:
        raise TypeError("Expected the 21-joint GVHMR SMPL-X body layout")
    pose = np.pad(parameters.body_pose, ((0, 0), (0, 6)))
    return NativeSMPLParameters(
        pose, parameters.global_orient, parameters.betas, parameters.transl
    )


def load_geometry(
    identity: dict[str, Any],
    faces_path: Path,
    *,
    expected_faces_sha256: str,
) -> MeshGeometry:
    """Load the model bound to the placed-bodies descriptor, on the CPU."""
    if identity["architecture"] != GVHMR_GEOMETRY:
        raise ValueError("The v5 replay requires the saved GVHMR SMPL-X geometry")
    refs = identity["assets"]
    paths = {name: Path(record["path"]) for name, record in refs.items()}
    for name, path in paths.items():
        if dual_sha256(path) != refs[name]["sha256"]:
            raise ValueError(f"Body asset checksum mismatch: {name}")
    body_path = paths["body_model"]
    if body_path.name != "SMPLX_NEUTRAL.npz" or body_path.parent.name != "smplx":
        raise ValueError("Body asset path disagrees with the neutral SMPL-X layout")
    assets = SmplAssetPaths(
        **{
            name.removeprefix("smpl_"): path
            for name, path in paths.items()
            if name != "body_model"
        }
    )
    if dual_sha256(faces_path) != expected_faces_sha256:
        raise ValueError("SMPL topology checksum disagrees with the v5 pin")
    faces = load_smpl_faces(faces_path)
    mapping = torch.load(assets.smplx_to_smpl, map_location="cpu", weights_only=True)
    with np.load(body_path, allow_pickle=False) as source:
        if source["v_template"].shape != (10475, 3) or source["f"].shape != (20908, 3):
            raise ValueError("Unexpected source SMPL-X topology")
    if (
        mapping.shape != (6890, 10475)
        or faces.shape != (13776, 3)
        or faces.min() < 0
        or faces.max() >= 6890
    ):
        raise ValueError("Unexpected converted SMPL topology")
    model = SmplVertexReconstructor(
        body_path.parent.parent, device="cpu", smpl_assets=assets
    )
    model.load()
    coco = torch.load(
        assets.smpl_coco17_regressor, map_location="cpu", weights_only=True
    )
    joints = torch.load(
        assets.smpl_neutral_joint_regressor, map_location="cpu", weights_only=True
    )
    return MeshGeometry(
        BodyModelIdentity(
            GVHMR_GEOMETRY,
            {key: ref["sha256"] for key, ref in refs.items()},
            expected_faces_sha256,
            6890,
            len(faces),
            LOCAL_JOINTS,
        ),
        model,
        coco.float().numpy(),
        joints[0].float().numpy(),
    )


def geometry_at(
    state: MotionState,
    saved_vertices: NDArray[np.float32],
    betas: NDArray[np.float32],
    scale: NDArray[np.float64],
    geometry: MeshGeometry,
    players: NDArray[np.int64],
    frames: NDArray[np.int64],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Use saved posed shape or re-evaluate the interpolated local pose in batches."""
    if not state.mesh_valid[players, frames].all():
        raise ValueError("Requested geometry for unavailable player state")
    selection = (players, frames)
    local = saved_vertices[selection]
    generate = state.pose.origin[selection] == Origin.interpolated
    if generate.any():
        player, frame = players[generate], frames[generate]
        local[generate] = geometry.local_mesh(
            state.local_pose[player, frame], betas[player], scale[player]
        )
    return local, geometry.court_joints(
        local, state.rotation[selection], state.root_m[selection]
    )
