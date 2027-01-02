"""What the network sees of an estimated scene: its points in the image of the camera.

The camera projects the estimate and nothing else. No detection takes part.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

from src.utils.geometry.rotation_conversions import rotation_6d_to_matrix

from ..generate_dataset.inputs import IMAGE_SIZE
from ..models.feedback import LimbFK
from ..models.state import Scene

NEAREST = 0.1  # metres before the camera, as in ``projected_huber``
UNIT = 32.0  # pixels, of a displacement
# Below this flow time the network gets positions in cells of so many pixels. From 3/4 on
# they are exact. Cells of 16 pixels are those of the video features.
CELLS = ((0.25, 32.0), (0.5, 16.0), (0.75, 8.0))


class Camera(NamedTuple):
    """Of the input image, on the device of the scene."""

    K: Tensor  # 3,3
    R: Tensor  # 3,3
    t: Tensor  # 3


class Points(NamedTuple):
    """The ball and then the 22 joints of every player, for N scenes."""

    uv: Tensor  # N,F,J,2, zero where it is not valid
    depth: Tensor  # N,F,J
    valid: Tensor  # N,F,J


class PhysicalScene(NamedTuple):
    """One scene for drawing, in metres and court axes. P players are on the court."""

    ball: Tensor  # F,3
    pelvis: Tensor  # F,P,3
    rotation: Tensor  # F,P,22,3,3, the root first
    betas: Tensor  # P,10
    scale: Tensor  # P


def around_pelvis(fk: LimbFK, scene: Scene) -> Tensor:
    """[N,F,P,22,3] of N scenes, which ``fk`` sees as more players of one scene."""
    draws, _, players, _ = scene.players.shape
    merged = Scene(
        scene.ball[0],
        scene.players.transpose(0, 1).flatten(1, 2),
        scene.static.flatten(0, 1),
    )
    result: Tensor = fk.relative(merged).unflatten(1, (draws, players)).transpose(0, 1)
    return result


def joints(fk: LimbFK, scene: Scene) -> Tensor:
    """The same joints on the court."""
    return around_pelvis(fk, scene) + scene.players[..., None, :3]


def project(camera: Camera, xyz: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Pixels, depth, and whether the point is before the camera and near its image.

    A point may be outside by one image on every side. Beyond that it says nothing more.
    """
    seen = xyz @ camera.R.T + camera.t
    depth = seen[..., 2]
    front = depth > NEAREST
    pixels = seen @ camera.K.T
    uv = pixels[..., :2] / torch.where(front, pixels[..., 2], 1.0)[..., None]
    size = uv.new_tensor(IMAGE_SIZE)
    near = ((uv + 0.5 >= -size) & (uv + 0.5 <= 2 * size)).all(-1)
    valid = front & near
    return (
        torch.where(valid[..., None], uv, 0.0),
        torch.where(valid, depth, 0.0),
        valid,
    )


def points(fk: LimbFK, camera: Camera, scene: Scene) -> Points:
    """``scene`` holds N scenes in metres. No gradient goes back through its image."""
    with torch.no_grad(), torch.autocast(scene.ball.device.type, enabled=False):
        body = joints(fk, scene).flatten(2, 3)
        return Points(*project(camera, torch.cat((scene.ball[:, :, None], body), 2)))


def cell(s: float) -> float:
    """Pixels, or 0 for exact positions."""
    return next((size for end, size in CELLS if s < end), 0.0)


def quantize(uv: Tensor, cells: Tensor) -> Tensor:
    """The centre of the cell. Pixel centres are integers, so the image begins at -0.5."""
    size = torch.where(cells > 0, cells, 1.0)
    centre = torch.floor((uv + 0.5) / size) * size + size / 2 - 0.5
    return torch.where(cells > 0, centre, uv)


def told(now: Points, drawn: Points, shown: Tensor) -> Tensor:
    """[N,F,J,7]: position, depth, displacement, and whether either of them is valid.

    ``drawn`` is the estimate that was drawn last, and invalid where there is none yet.
    The displacement from it is exact, and the position is told as it is ``shown``.
    """
    uv, valid, moved = now.uv, now.valid, now.valid & drawn.valid
    size = uv.new_tensor(IMAGE_SIZE)
    place = (2 * shown + 1) / size - 1  # -1 to 1 inside the image
    depth = torch.log(torch.where(valid, now.depth, 10.0) / 10)
    change = (uv - drawn.uv) / UNIT
    return torch.cat(
        (
            torch.where(valid[..., None], place, 0.0),
            depth[..., None],
            torch.where(moved[..., None], change, 0.0),
            valid[..., None],
            moved[..., None],
        ),
        -1,
    )


def values(now: Points, drawn: Points, times: list[float]) -> Tensor:
    """What is ``told``, with coarse positions at the first ``times``."""
    cells = now.uv.new_tensor([cell(s) for s in times])[:, None, None, None]
    return told(now, drawn, quantize(now.uv, cells))


def nowhere(like: Points) -> Points:
    return Points(*(torch.zeros_like(x) for x in like))


def physical(scene: Scene) -> PhysicalScene:
    """One scene in metres, without its rows of matrices."""
    return PhysicalScene(
        scene.ball,
        scene.players[..., :3],
        rotation_6d_to_matrix(scene.players[..., 3:].unflatten(-1, (22, 6))),
        scene.static[:, :10],
        scene.static[:, 10],
    )
