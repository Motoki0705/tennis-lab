"""Which player is in front at each pixel. No shading, and nothing leaves the device.

Both rasterizers take the same vertices and the same pinhole camera of OpenCV: x right, y
down, z forward, and integer pixel centres with (0, 0) at the top left. They are chosen by
name. None of them stands in for the other.
"""

from __future__ import annotations

import importlib
from importlib.metadata import version
from typing import Any, NamedTuple, Protocol

import torch
from torch import Tensor

from ..generate_dataset.inputs import IMAGE_SIZE

WIDTH, HEIGHT = IMAGE_SIZE
NVDIFFRAST = "0.4.0"
# A player is drawn in a frame only if the whole mesh lies between these depths (metres).
# No camera of the matches is that near to a player, and no court is that long.
NEAR, FAR = 0.5, 200.0


class Camera(NamedTuple):
    """Float32 on the device: [3,3], [3,3] and [3]."""

    K: Tensor
    R: Tensor
    t: Tensor

    def view(self, points: Tensor) -> Tensor:
        return points @ self.R.T + self.t


class Rasterizer(Protocol):
    def __call__(self, view: Tensor, drawn: Tensor, camera: Camera) -> Tensor:
        """[T,H,W] uint8 with 0 where nobody is and else 1 + the index of the player.

        ``view`` [T,P,V,3] is in camera axes, ``drawn`` [T,P] leaves out whole players.
        """


def inside(view: Tensor) -> Tensor:
    """[T,P] players with every vertex between the two planes."""
    depth = view[..., 2]
    return (depth >= NEAR).all(-1) & (depth <= FAR).all(-1)


def clip_matrix(camera: Camera) -> Tensor:
    """Camera axes to clip space, with row 0 of the image at y = -1.

    nvdiffrast puts the centre of pixel i at (2 i + 1) / size - 1 and row 0 first in
    memory, so an OpenCV image needs no flip.
    """
    k = camera.K
    z = k.new_tensor([0.0, 0.0, 1.0])
    depth = torch.stack(
        (
            k.new_tensor([0.0, 0.0, (FAR + NEAR) / (FAR - NEAR)]),
            z,
        )
    )
    rows = torch.stack(
        (
            2 / WIDTH * (k[0] + 0.5 * z) - z,
            2 / HEIGHT * (k[1] + 0.5 * z) - z,
        )
    )
    matrix = torch.cat((rows, depth))
    offset = k.new_tensor([0.0, 0.0, -2 * FAR * NEAR / (FAR - NEAR), 0.0])
    return torch.cat((matrix, offset[:, None]), 1)


class CudaRasterizer:
    """nvdiffrast (NVIDIA Source Code License: research or evaluation only)."""

    def __init__(self, faces: Tensor, vertices: int, device: torch.device):
        found = version("nvdiffrast")
        if found != NVDIFFRAST:
            raise ImportError(f"Expected nvdiffrast {NVDIFFRAST}, found {found}")
        self.dr: Any = importlib.import_module("nvdiffrast.torch")
        self.context = self.dr.RasterizeCudaContext(device=device)
        self.faces, self.vertices = faces.to(device), vertices
        self.triangles: dict[int, Tensor] = {}

    def _all_players(self, players: int) -> Tensor:
        if players not in self.triangles:
            start = torch.arange(players, device=self.faces.device, dtype=torch.int32)
            faces = self.faces + start[:, None, None] * self.vertices
            self.triangles[players] = faces.flatten(0, 1).contiguous()
        return self.triangles[players]

    def __call__(self, view: Tensor, drawn: Tensor, camera: Camera) -> Tensor:
        matrix = clip_matrix(camera)
        clip = view @ matrix[:, :3].T + matrix[:, 3]
        # One point outside the clip volume: triangles without an area.
        outside = clip.new_tensor([2.0, 2.0, 2.0, 1.0])
        clip = torch.where(drawn[..., None, None], clip, outside)
        found, _ = self.dr.rasterize(
            self.context,
            clip.flatten(1, 2).contiguous(),
            self._all_players(view.shape[1]),
            resolution=[HEIGHT, WIDTH],
            grad_db=False,
        )
        triangle = found[..., 3].long()  # 0: none, else 1 + its index
        owner = (triangle - 1).div(len(self.faces), rounding_mode="floor") + 1
        return torch.where(triangle > 0, owner, 0).to(torch.uint8)


class TorchRasterizer:
    """The same in PyTorch alone, also on the CPU. The reference of the tests.

    It lists the pixels in the bounding box of every triangle, so it suits meshes whose
    triangles are a few pixels large. ``limit`` bounds that list.
    """

    def __init__(self, faces: Tensor, limit: int = 400_000_000):
        self.faces, self.limit = faces.long(), limit

    def __call__(self, view: Tensor, drawn: Tensor, camera: Camera) -> Tensor:
        times, players = view.shape[:2]
        empty = torch.full(
            (times * HEIGHT * WIDTH,),
            torch.iinfo(torch.int64).max,
            dtype=torch.int64,
            device=view.device,
        )
        if players > 7:
            raise ValueError("The key of a pixel holds up to seven players")
        depth = torch.where(drawn[..., None], view[..., 2], 1.0)
        pixels = (view @ camera.K.T)[..., :2] / depth[..., None]
        corners = pixels[:, :, self.faces]  # T,P,F,3,2
        size = corners.new_tensor([WIDTH, HEIGHT])
        low = corners.amin(3).ceil().clamp_min(0)
        high = torch.minimum(corners.amax(3).floor(), size - 1)
        ab, ac = (
            corners[..., 1, :] - corners[..., 0, :],
            corners[..., 2, :] - corners[..., 0, :],
        )
        area = ab[..., 0] * ac[..., 1] - ab[..., 1] * ac[..., 0]
        keep = drawn[..., None] & (high >= low).all(-1) & (area != 0)
        time, player, face = keep.nonzero(as_tuple=True)
        corners, area = corners[keep], area[keep]
        low, count = low[keep].long(), (high[keep] - low[keep]).long() + 1
        each = count.prod(-1)
        total = int(each.sum())
        if total > self.limit:
            raise MemoryError(f"{total} pixels to test, more than {self.limit}")
        if total == 0:
            return torch.zeros(
                times, HEIGHT, WIDTH, dtype=torch.uint8, device=view.device
            )
        index = torch.repeat_interleave(each, output_size=total)
        place = torch.arange(total, device=view.device) - (each.cumsum(0) - each)[index]
        x = low[index, 0] + place % count[index, 0]
        y = low[index, 1] + place // count[index, 0]
        point = torch.stack((x, y), -1).to(corners.dtype)
        # Weights of the corners, with the sign of the area removed: either side counts.
        weights = []
        for i in range(3):
            p, q = corners[index, (i + 1) % 3], corners[index, (i + 2) % 3]
            edge, to = q - p, point - p
            weights.append(edge[:, 0] * to[:, 1] - edge[:, 1] * to[:, 0])
        weight = torch.stack(weights, -1) / area[index, None]
        # The inverse depth is linear in the image.
        inverse = 1 / depth[time[:, None], player[:, None], self.faces[face]]
        near = (weight * inverse[index]).sum(-1)
        hit = (weight >= 0).all(-1) & (near > 0)
        # Micrometres first, then the player, in one integer: the minimum has no ties.
        key = (1e6 / near[hit].double()).long() * 8 + player[index[hit]] + 1
        where = (time[index[hit]] * HEIGHT + y[hit]) * WIDTH + x[hit]
        nearest = empty.scatter_reduce_(0, where, key, "amin")
        owner = torch.where(nearest == torch.iinfo(torch.int64).max, 0, nearest % 8)
        return owner.to(torch.uint8).view(times, HEIGHT, WIDTH)
