"""SMPL-X FK in FP32. No skinning, CPU readback, or per-joint dispatch."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.tennis_scene.analytics.ingest.input_files import FileRef
from src.utils.geometry.rotation_conversions import rotation_6d_to_matrix
from src.utils.schema.court import HALF_DOUBLES_WIDTH, HALF_LENGTH, NET_HEIGHT_CENTER

from ..generate_dataset.inputs import IMAGE_SIZE
from ..skeleton.store import Skeleton
from .state import Scene

SMPL_SHA = "376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992"
COCO_LIMBS = (16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8)
# The match cameras reach 1.6 and the Web broadcast cameras 5.7 (10.4 m high).
RAY_CENTRE_LIMIT = 8.0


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


def camera_rays(k: Tensor, uv: Tensor) -> Tensor:
    # The two pixel planes intersect along K^-1 [u, v, 1]. Positive focal
    # lengths fix the sign. Only a scalar projection onto a unit ray is needed.
    planes = k[:2] - uv[..., None] * k[2]
    return F.normalize(torch.linalg.cross(planes[:, 0], planes[:, 1]), dim=-1)


def court_units(xyz: Tensor) -> Tensor:
    """Metres divided by the court half-extents and twice the net height."""
    x, y, z = xyz.unbind(-1)
    return torch.stack(
        (x / HALF_DOUBLES_WIDTH, y / HALF_LENGTH, z / (2 * NET_HEIGHT_CENTER)), -1
    )


def ray_centre(calibration: Tensor) -> Tensor:
    """Court-frame camera centre in the units of contact, before any limit."""
    _, r, t = calibration.split((3, 3, 1), -1)
    return court_units(-t.T @ r)


def clipped_ray_centres(cameras: Mapping[str, Tensor]) -> dict[str, Any]:
    """Recorded before every run: a clipped centre is a wrong camera position."""
    return dict(
        limit=RAY_CENTRE_LIMIT,
        examples=len(cameras),
        clipped=[
            name
            for name, camera in cameras.items()
            if bool((ray_centre(camera).abs() > RAY_CENTRE_LIMIT).any())
        ],
    )


def court_directions(calibration: Tensor, uv: Tensor) -> Tensor:
    """Unit viewing direction of each pixel in the court frame."""
    k, r, _ = calibration.split((3, 3, 1), -1)
    return F.normalize(camera_rays(k, uv) @ r, dim=-1)


def closest_ray_points(calibration: Tensor, direction: Tensor) -> Tensor:
    """Point of each unit ray closest to the court origin, before any limit.

    The origin is the net centre on the ground. With the direction, the point fixes
    the line, but not where the camera is on it. It is never farther than the camera.
    """
    _, r, t = calibration.split((3, 3, 1), -1)
    centre = -t.T @ r
    along = (centre * direction).sum(-1, keepdim=True)
    return court_units(centre - along * direction)


def ball_rays(
    calibration: Tensor,
    detector: Tensor,
    origin: Literal["centre", "closest"] = "centre",
) -> Tensor:
    """A bounded point of each ray and its unit direction, both in the court frame.

    The camera centre is present at every time. The closest point needs a detection.
    """
    direction = court_directions(calibration, detector[:, :2])
    visible = torch.where(detector[:, 3:] > 0, direction, 0.0)
    if origin == "centre":
        point = ray_centre(calibration).expand_as(visible)
    else:
        point = closest_ray_points(calibration, direction)
        point = torch.where(detector[:, 3:] > 0, point, 0.0)
    return torch.cat((point.clamp(-RAY_CENTRE_LIMIT, RAY_CENTRE_LIMIT), visible), -1)


def clipped_ray_points(views: Mapping[str, tuple[Tensor, Tensor]]) -> dict[str, Any]:
    """The E030 record: calibration and detections of every example of the run."""
    clipped = []
    for name, (calibration, detector) in views.items():
        uv = detector[detector[:, 3] > 0, :2]
        points = closest_ray_points(calibration, court_directions(calibration, uv))
        if bool((points.abs() > RAY_CENTRE_LIMIT).any()):
            clipped.append(name)
    return dict(limit=RAY_CENTRE_LIMIT, examples=len(views), clipped=clipped)


def contact_geometry(
    calibration: Tensor, detector: Tensor, wrists: Tensor, slots: Tensor | None
) -> Tensor:
    """One nearest visible wrist per player. No event or hitter selection."""
    k, r, t = calibration.split((3, 3, 1), -1)
    uv = detector[:, :2]
    direction = camera_rays(k, uv)
    ray = direction[:, None, None, :]
    hands = wrists @ r.T + t.T
    depth = (hands * ray).sum(-1)
    valid = (detector[:, None, None, 3] > 0) & (depth > 0) & (hands[..., 2] > 0)
    if slots is not None:
        valid = valid & slots[None, :, None]
    closest = depth[..., None] * ray
    distance = torch.linalg.vector_norm(hands - closest, dim=-1)
    pixels = hands @ k.T
    projected = pixels[..., :2] / torch.where(valid, pixels[..., 2], 1.0)[..., None]
    error = torch.linalg.vector_norm(projected - uv[:, None, None], dim=-1)
    world = (closest - t.T) @ r
    values = torch.cat(
        (world, distance[..., None], error[..., None], valid.float()[..., None]), -1
    )
    index = distance.masked_fill(~valid, torch.inf).argmin(-1)
    chosen = values.gather(2, index[..., None, None].expand(-1, -1, 1, 6)).squeeze(2)
    return torch.where(valid.any(-1, keepdim=True), chosen, 0.0)


def normalize_contact(values: Tensor, limit: float) -> Tensor:
    """Bound the selected contact features without changing wrist selection or validity."""
    x, y, z, metres, pixels, seen = values.unbind(-1)
    # Scale by court half-extents and twice the net height. Compress distant
    # hands smoothly while retaining resolution in the first two metres.
    geometry = torch.stack(
        (
            x / HALF_DOUBLES_WIDTH,
            y / HALF_LENGTH,
            z / (2 * NET_HEIGHT_CENTER),
            metres.log1p(),
        ),
        -1,
    ).clamp(-4.0, 4.0)
    # The nonnegative pixel distance uses the same units and cap as pixel_residual.
    error = (pixels / 32).clamp_max(limit)
    return torch.cat((geometry, error[..., None], seen[..., None]), -1)


def sample_grid(
    grid: Tensor,
    stride: int,
    calibration: Tensor,
    positions: Tensor,
    slots: Tensor | None,
) -> Tensor:
    """Bilinear samples in sensor pixel centres. Gather just four frozen cells per query."""
    n = len(positions)
    steps, h, w, _ = grid.shape
    if stride not in (1, 2) or steps != (n + stride - 1) // stride:
        raise ValueError("Reread grid timeline mismatch")
    k, r, t = calibration.split((3, 3, 1), -1)
    pixels = (positions.detach() @ r.T + t.T) @ k.T
    front = pixels[..., 2] > 0
    uv = pixels[..., :2] / torch.where(front, pixels[..., 2], 1.0)[..., None]
    width, height = IMAGE_SIZE
    u, v = uv.unbind(-1)
    valid = front & (u >= -0.5) & (u < width - 0.5) & (v >= -0.5) & (v < height - 0.5)
    if slots is not None:
        valid = valid & F.pad(slots, (1, 0), value=True)
    # Equivalent to align_corners=False, padding_mode="border" inside the frame.
    x = ((torch.where(valid, u, 0.0) + 0.5) * (w / width) - 0.5).clamp(0, w - 1)
    y = ((torch.where(valid, v, 0.0) + 0.5) * (h / height) - 0.5).clamp(0, h - 1)
    x0, y0 = x.long(), y.long()
    x1, y1 = (x0 + 1).clamp_max(w - 1), (y0 + 1).clamp_max(h - 1)
    time = torch.arange(n, device=grid.device)[:, None] // stride

    def row(index: Tensor) -> Tensor:
        return torch.lerp(
            grid[time, index, x0].float(),
            grid[time, index, x1].float(),
            (x - x0)[..., None],
        )

    samples = torch.lerp(row(y0), row(y1), (y - y0)[..., None])
    return torch.where(valid[..., None], samples, 0.0)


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

    def transforms(self, scene: Scene) -> Tensor:
        """[F,P,23,4,4] of the joints around SMPL-X joint 0, before the scale, and last
        the identity above it. On the court joint 0 is at the position of the player."""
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
        return transforms

    def relative(self, scene: Scene) -> Tensor:
        """All 22 joints, in court axes relative to the pelvis (metres)."""
        # The final matrix is the identity parent of the root, not a joint.
        return self.transforms(scene)[:, :, :22, :3, 3] * scene.static[:, None, 10:]

    def forward(self, scene: Scene) -> Tensor:
        relative = self.transforms(scene).index_select(2, self.limbs)[..., :3, 3]
        return relative * scene.static[:, None, 10:] + scene.players[..., None, :3]
