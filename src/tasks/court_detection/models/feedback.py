"""Paint the previous clean estimate on the unchanged normalized RGB image."""

from __future__ import annotations

import colorsys

import torch
from torch import Tensor

from src.tasks.court_detection.geometry.pose import (
    CourtPredictedProjection,
    project_camera_tensors,
)
from src.utils.data.augmentation import IMAGENET_MEAN, IMAGENET_STD
from src.utils.geometry.rotation_conversions import rotation_6d_to_matrix
from src.utils.schema.court import (
    COURT_SKELETON,
    STANDARD_COURT_CONFIG,
    court_keypoints_3d,
)

_COLORS = tuple(colorsys.hsv_to_rgb(i / 14, 0.9, 1.0) for i in range(14))
_EDGES = [(i, j) for i, j in COURT_SKELETON if i < 14 and j < 14]


def pixel_grid(image: Tensor) -> Tensor:
    h, w = image.shape[-2:]
    y, x = torch.meshgrid(
        torch.arange(h, device=image.device),
        torch.arange(w, device=image.device),
        indexing="ij",
    )
    return torch.stack((x, y), -1).float()


def _normalized(rgb: Tensor) -> Tensor:
    return (rgb - rgb.new_tensor(IMAGENET_MEAN)) / rgb.new_tensor(IMAGENET_STD)


def paint_points(
    image: Tensor, grid: Tensor, valid: Tensor, points_px: Tensor, confidence: Tensor
) -> Tensor:
    """Render subpixel rings, choosing the strongest ring in overlaps."""
    radius = max(2.0, max(image.shape[-2:]) / 64)
    distance = torch.linalg.vector_norm(grid - points_px[:, :, None, None], dim=-1)
    rings = torch.exp(-0.5 * ((distance - radius) / (radius / 4)) ** 2)
    alpha, indices = (rings * confidence[:, :, None, None]).max(dim=1)
    palette = _normalized(image.new_tensor(_COLORS))
    color = palette[indices].permute(0, 3, 1, 2)
    return torch.lerp(image, color, (0.7 * alpha[:, None] * valid).to(image))


def paint_lines(image: Tensor, valid: Tensor, line: Tensor) -> Tensor:
    color = _normalized(image.new_tensor([1.0, 0.0, 0.8]))[:, None, None]
    return torch.lerp(image, color, (0.7 * line * valid).to(image))


def project_camera(raw_pose: Tensor, content_hw: Tensor) -> CourtPredictedProjection:
    """Use a centered principal point in the unpadded image, also at inference."""
    xyz = court_keypoints_3d(STANDARD_COURT_CONFIG)[:14].to(raw_pose)
    with torch.autocast(device_type=raw_pose.device.type, enabled=False):
        return project_camera_tensors(
            raw_pose[:, :3],
            rotation_6d_to_matrix(raw_pose[:, 3:9]),
            raw_pose[:, 9].exp(),
            xyz.expand(raw_pose.shape[0], -1, -1),
            (content_hw.flip(-1) - 1) * 0.5,
        )


def projected_lines(grid: Tensor, projection: CourtPredictedProjection) -> Tensor:
    """Distance to finite court segments. Never join points behind the camera."""
    edges = torch.tensor(_EDGES, device=grid.device)
    segments = projection.points_xy[:, edges]
    front = (projection.depth_m[:, edges] > 0.1).all(-1)
    start, end = segments.unbind(dim=2)
    vector = (end - start)[:, :, None, None]
    offset = grid - start[:, :, None, None]
    along = (offset * vector).sum(-1) / vector.square().sum(-1).clamp_min(1e-8)
    distance2 = (offset - along.clamp(0, 1)[..., None] * vector).square().sum(-1)
    minimum = distance2.masked_fill(~front[:, :, None, None], torch.inf).amin(
        1, keepdim=True
    )
    return torch.exp(-minimum / (2 * 0.85**2))
