"""Fixed 2D fit. Only the pelvis, global rotation and eight limb rotations move."""

from __future__ import annotations

from collections.abc import Callable

import torch
from scipy.ndimage import gaussian_filter1d
from torch import Tensor
from torch.nn import functional as F

from src.utils.geometry.rotation_conversions import rotation_6d_to_matrix as rotation
from src.utils.geometry.triangulation import PinholeCamera

from ..models.feedback import LimbFK
from ..models.state import Scene
from ..models.transformer import PlayerSlots
from ..skeleton.store import Skeleton
from .ankles import AnkleModel

# Shoulder/hip followed by elbow/knee, left and right.
JOINTS = [16, 17, 1, 2, 18, 19, 4, 5]


def limb_chain(scene: Scene, fk: LimbFK) -> Callable[[Tensor, Tensor, Tensor], Tensor]:
    """Cache the fixed spine and rest offsets outside the 60 Adam iterations."""
    rest = fk.template + torch.einsum("pk,jck->pjc", scene.static[:, :10], fk.dirs)
    parent = fk.levels[0]
    offset = (rest[:, 1:] - rest[:, parent[1:22]]) * scene.static[:, None, 10:]
    rotations = rotation(scene.players[..., 3:].unflatten(-1, (22, 6)))
    placed = {
        0: (
            torch.zeros_like(scene.players[..., :3]),
            torch.eye(3).expand_as(rotations[:, :, 0]),
        )
    }

    def place(i: int) -> tuple[Tensor, Tensor]:
        if i not in placed:
            pos, basis = place(int(parent[i]))
            placed[i] = (
                pos + (basis @ offset[:, i - 1, :, None]).squeeze(-1),
                basis @ rotations[:, :, i],
            )
        return placed[i]

    first = torch.stack([place(i)[0] for i in JOINTS[:4]], 2)
    base = torch.stack([place(int(parent[i]))[1] for i in JOINTS[:4]], 2)
    upper = offset[:, [i - 1 for i in JOINTS[4:]], :, None]
    lower = offset[:, [19, 20, 6, 7], :, None]  # wrists and ankles

    def forward(position: Tensor, root: Tensor, limbs: Tensor) -> Tensor:
        proximal, distal = rotation(limbs).chunk(2, 2)
        chain = base @ proximal
        middle = first + (chain @ upper).squeeze(-1)
        end = middle + (chain @ (distal @ lower)).squeeze(-1)
        # Group the three pairs of arm joints ahead of the three leg pairs (COCO 5:17).
        points = torch.stack([first, middle, end], 2).reshape(
            *position.shape[:2], 3, 2, 2, 3
        )
        return position[:, :, None] + points.transpose(2, 3).flatten(2, 4) @ rotation(
            root
        ).transpose(-1, -2)

    return forward


def _align(
    projected: Tensor, joints: Tensor, slots: PlayerSlots | None
) -> tuple[Tensor, Tensor]:
    uv = joints[..., :2]
    weights = joints[..., 2] * joints[..., 3]
    order = list(range(4))

    def cost(points: Tensor, pair: slice) -> Tensor:
        return (
            torch.linalg.vector_norm(points - uv[:, pair], dim=-1) * weights[:, pair]
        ).sum()

    for start in (0, 2):
        pair = slice(start, start + 2)
        if slots is not None and not all(slots[pair]):
            continue  # The prediction in an empty slot is no player.
        points = projected[:, pair]
        if cost(points.flip(1), pair) < cost(points, pair):
            order[pair] = [start + 1, start]
    return uv[:, order], weights[:, order]


def fit_pose(
    scene: Scene, pose: Skeleton, fk: LimbFK, slots: PlayerSlots | None = None
) -> Tensor:
    k, r, t = (a.contiguous() for a in pose.camera.split((3, 3, 1), -1))

    def project(points: Tensor) -> tuple[Tensor, Tensor]:
        h = (points @ r.T + t.T) @ k.T
        depth = h[..., 2:].clamp_min(0.5)
        return h[..., :2] / depth, depth

    forward = limb_chain(scene, fk)
    rotations = scene.players[..., 3:].unflatten(-1, (22, 6))
    x, root, body = scene.players[..., :3], rotations[:, :, 0], rotations[:, :, JOINTS]
    projected = project(forward(x, root, body))[0]
    uv, weights = _align(projected, pose.joints[:, :, 5:], slots)
    dx, dr, db = [torch.zeros_like(v, requires_grad=True) for v in (x, root, body)]
    optimizer = torch.optim.Adam([dx, dr, db], lr=0.02)
    for _ in range(60):
        pixels, depth = project(forward(x + dx, root + dr, body + db))
        error = (pixels - uv) * (depth.detach() / k[0, 0])
        robust = F.huber_loss(
            error, torch.zeros_like(error), reduction="none", delta=0.1
        )
        loss = (robust.sum(-1) * weights).sum() / 0.01
        for shift in (dx, dr, db):
            # Preserve the original autograd accumulation order in float32.
            loss = loss + 5 * shift.square().sum()
            acceleration = shift[2:] - 2 * shift[1:-1] + shift[:-2]
            loss = loss + 50 * acceleration.square().sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    result = scene.players.clone()
    result[..., :3] += dx.detach()
    result[..., 3:9] += dr.detach()
    result[..., 3:].unflatten(-1, (22, 6))[:, :, JOINTS] += db.detach()
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite player fit")
    return result


def correct_players(
    scene: Scene,
    camera: PinholeCamera,
    pose: Skeleton,
    fk: LimbFK,
    ankles: AnkleModel,
    slots: PlayerSlots | None = None,
) -> Tensor:
    initial = gaussian_filter1d(scene.players.numpy(), 2, axis=0)
    smooth = scene._replace(players=torch.from_numpy(initial))
    with torch.enable_grad():
        fitted = fit_pose(smooth, pose, fk, slots)
    players = gaussian_filter1d(fitted.numpy(), 2, axis=0)
    xy = ankles.estimate(camera, pose.joints.numpy(), initial[..., :2], slots)
    players[..., :2] = 0.5 * players[..., :2] + 0.5 * xy
    return torch.from_numpy(players)
