"""The errors of many estimates of one view at once, where the estimates are.

``evaluation.metrics.score`` has the same errors for one scene on the CPU, with one
correspondence of the players within a team for the whole view. Here every scene gets its
own, by the same rule. There are ten thousands of scenes, too many for the CPU of a job.

The errors of the ball and the pelvis have two parts, along the ray from the camera to the
teacher and across it. The camera does not see the first one.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

from ..models.feedback import LimbFK
from ..models.state import Scene
from ..models.transformer import PlayerSlots
from ..training.data import Example
from .geometry import Camera, around_pelvis
from .network import present
from .objective import on_court

FRONT = 1e-6  # metres before the camera, as in ``PinholeCamera.project``


class Truth(NamedTuple):
    """The teacher of the players on the court, in double precision but for ``scene``."""

    scene: Scene
    relative: Tensor  # F,P,22,3
    ball: Tensor  # F, whether it has a label
    players: Tensor  # F,P, whether they have a pose
    camera: Camera
    pairs: list[tuple[int, int]]  # of players that may have changed places
    mean_static: Tensor  # P,11, that of the training data


def truth_of(
    example: Example, slots: PlayerSlots, fk: LimbFK, mean: Scene, device: torch.device
) -> Truth:
    who = present(slots)
    scene = on_court(example.target(), who).to(device)

    def number(name: str) -> Tensor:
        return torch.as_tensor(example.table[name], dtype=torch.float64, device=device)

    def labelled(name: str) -> Tensor:
        return torch.as_tensor(example.teacher[name], device=device).bool()

    return Truth(
        scene,
        around_pelvis(fk, Scene(*(x[None] for x in scene)))[0].double(),
        labelled("ball_weight"),
        labelled("player_weight")[:, who],
        Camera(number("K"), number("R"), number("t").flatten()),
        [(who.index(i), who.index(i + 1)) for i in (0, 2) if {i, i + 1} <= set(who)],
        mean.static[list(who)].to(device),
    )


def order_of(pelvis: Tensor, truth: Truth) -> Tensor:
    """[N,P]: which of the found players is each of the teacher's."""
    there = truth.scene.players[..., :3].double()
    order = torch.arange(pelvis.shape[2], device=pelvis.device).repeat(len(pelvis), 1)
    for i, j in truth.pairs:

        def apart(found: int, own: int) -> Tensor:
            far = (pelvis[:, :, found] - there[:, own]).norm(dim=-1)
            total: Tensor = (far * truth.players[:, own]).sum(1)
            return total

        changed = apart(j, i) + apart(i, j) < apart(i, i) + apart(j, j)
        order[changed, i], order[changed, j] = j, i
    return order


def average(values: Tensor, valid: Tensor) -> Tensor:
    """[N] of [N,...]. Not a number where nothing is ``valid``."""
    valid = valid.expand_as(values)
    total = torch.where(valid, values, 0.0).flatten(1).sum(1)
    mean: Tensor = total / valid.flatten(1).sum(1)
    return mean


def in_pixels(found: Tensor, there: Tensor, camera: Camera) -> tuple[Tensor, Tensor]:
    """The distance in the image, and whether both points are before the camera."""

    def seen(points: Tensor) -> tuple[Tensor, Tensor]:
        inside = points @ camera.R.T + camera.t
        front = inside[..., 2] > FRONT
        image = inside @ camera.K.T
        return image[..., :2] / torch.where(front, image[..., 2], 1.0)[..., None], front

    (a, before), (b, too) = seen(found), seen(there)
    return (a - b).norm(dim=-1), before & too


def errors(fk: LimbFK, found: Scene, truth: Truth) -> dict[str, Tensor]:
    """[N] each, of N scenes in metres that hold the players on the court.

    ``mpjpe_teacher_shape_mm`` and ``mpjpe_mean_shape_mm`` have the shape and size of the
    teacher and those of the average of the training data in place of the found ones.
    """
    count = len(found.ball)
    order = order_of(found.players[..., :3].double(), truth)
    row = torch.arange(count, device=order.device)[:, None]
    players = found.players.transpose(1, 2)[row, order].transpose(1, 2)
    static = found.static[row, order]
    scene = Scene(found.ball, players, static)
    centre = -truth.camera.t @ truth.camera.R
    result = {}

    def place(name: str, found: Tensor, there: Tensor, valid: Tensor) -> None:
        delta = found - there
        ray = torch.nn.functional.normalize(there - centre, dim=-1)
        along = (delta * ray).sum(-1)
        result[f"{name}_m"] = average(delta.norm(dim=-1), valid)
        result[f"{name}_depth_m"] = average(along.abs(), valid)
        across = (delta - along[..., None] * ray).norm(dim=-1)
        result[f"{name}_across_m"] = average(across, valid)
        pixels, seen = in_pixels(found, there, truth.camera)
        result[f"{name}_px"] = average(pixels, seen & valid)

    pelvis = players[..., :3].double()
    there = truth.scene.players[..., :3].double()
    place("ball", scene.ball.double(), truth.scene.ball.double(), truth.ball)
    place("pelvis", pelvis, there, truth.players)
    for name, shape in dict(
        mpjpe_mm=static,
        mpjpe_teacher_shape_mm=truth.scene.static.expand_as(static),
        mpjpe_mean_shape_mm=truth.mean_static.expand_as(static),
    ).items():
        body = around_pelvis(fk, scene._replace(static=shape)).double()
        apart = (body - truth.relative).norm(dim=-1)
        result[name] = 1000 * average(apart.mean(-1), truth.players)
        if name == "mpjpe_mm":
            pixels, seen = in_pixels(
                body + pelvis[..., None, :],
                truth.relative + there[..., None, :],
                truth.camera,
            )
            valid = truth.players[..., None]
            result["smpl22_px"] = average(pixels, seen & valid)
    return result
