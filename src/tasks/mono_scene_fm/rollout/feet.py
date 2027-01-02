"""Points under the feet of the body model, with a gradient to the pose, the place and the
shape. Only these points are skinned, and not the 10,475 vertices of the mesh.

They are where ``redraw.body`` puts the mesh that is drawn: SMPL joint 0, which is a mean of
vertices, is at the position of the player. ``LimbFK`` has SMPL-X joint 0 there, which is 17
mm higher in the body. So these points are 17 mm higher than the ankles of ``LimbFK`` say.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

from src.utils.geometry.rotation_conversions import (
    axis_angle_to_matrix,
    rotation_6d_to_matrix,
)

from ..models.feedback import LimbFK
from ..models.state import Scene
from ..redraw.body import Bodies

# Vertices of SMPL-X at the left and the right foot, each the mirror image of the other.
# In the rest pose all of them are within 7 mm of the lowest vertex.
POINTS = {
    "heel_inner": (8889, 8677),
    "heel_outer": (8913, 8701),
    "ball_inner": (5907, 8601),
    "ball_outer": (5911, 8605),
    "toe_inner": (5790, 8484),
    "toe_outer": (5782, 8476),
}
BODY = 22  # joints with a pose. The jaw, the eyes and the hands keep that of the mesh


class MeshPoints(nn.Module):
    """Means of vertices, [Q,V] ``weights`` that sum to 1, as if of the whole mesh."""

    template: Tensor  # Q,22,3
    shape: Tensor  # Q,22,3,10
    pose: Tensor  # Q,22,3,189
    share: Tensor  # Q,22: of a joint in a point

    def __init__(self, bodies: Bodies, fk: LimbFK, weights: Tensor):
        super().__init__()
        self.fk, model = fk, bodies.model.get_buffer
        rows = torch.cat((bodies.root, weights))  # first SMPL joint 0
        used = rows.any(0).nonzero()[:, 0]
        rows, skin = rows[:, used], model("lbs_weights")[used]
        if skin[:, BODY:].any() or (rows.sum(1) - 1).abs().max() > 1e-5:
            raise ValueError("Expected means of vertices that only the body moves")
        still = axis_angle_to_matrix(model("other_default_pose").view(-1, 3))
        still = (still - torch.eye(3)).flatten()
        bend = model("posedirs")[:, used]
        rest = model("v_template")[used] + torch.einsum(
            "k,kvc->vc", still, bend[-len(still) :]
        )
        # A joint turns the same mean of its vertices, whatever the pose is.
        by_joint = torch.einsum("qv,vj->qjv", rows, skin[:, :BODY])
        for name, tensor in dict(
            template=by_joint @ rest,
            shape=torch.einsum("qjv,vck->qjck", by_joint, model("shapedirs")[used]),
            pose=torch.einsum("qjv,kvc->qjck", by_joint, bend[: -len(still)]),
            share=by_joint.sum(-1),
        ).items():
            self.register_buffer(name, tensor.contiguous(), persistent=False)

    def forward(self, scene: Scene) -> Tensor:
        """[F,P,Q,3] on the court, of one scene in metres."""
        betas, scale = scene.static[:, :10], scene.static[:, 10]
        world = self.fk.transforms(scene)[:, :, :BODY]
        local = rotation_6d_to_matrix(scene.players[..., 9:].unflatten(-1, (-1, 6)))
        bent = (local - torch.eye(3, device=local.device)).flatten(-3)
        joints = self.fk.template + torch.einsum("pk,jck->pjc", betas, self.fk.dirs)
        rest = self.template + torch.einsum("pk,qjck->pqjc", betas, self.shape)
        rest = rest - self.share[..., None] * joints[:, None]
        rest = rest + torch.einsum("fpk,qjck->fpqjc", bent, self.pose)
        placed = torch.einsum("fpjcd,fpqjd->fpqc", world[..., :3, :3], rest)
        placed = placed + torch.einsum("qj,fpjc->fpqc", self.share, world[..., :3, 3])
        around = placed[:, :, 1:] - placed[:, :, :1]
        found: Tensor = around * scale[:, None, None] + scene.players[..., None, :3]
        return found


def vertices(numbers: list[int], count: int) -> Tensor:
    rows = torch.zeros(len(numbers), count)
    rows[range(len(numbers)), numbers] = 1
    return rows


def sole_points() -> list[int]:
    """The left foot, and then the right one."""
    return [pair[side] for side in (0, 1) for pair in POINTS.values()]


class Soles(MeshPoints):
    def __init__(self, checkpoint_root: Path, fk: LimbFK):
        bodies = Bodies(checkpoint_root)
        rows = vertices(sole_points(), bodies.root.shape[1])
        super().__init__(bodies, fk, rows)

    def forward(self, scene: Scene) -> Tensor:
        """[F,P,2,K,3]: the left foot and the right one, in the order of ``POINTS``."""
        found: Tensor = super().forward(scene).unflatten(2, (2, -1))
        return found
