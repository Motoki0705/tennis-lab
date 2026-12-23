"""Ball-only E021 training examples. No scene teacher, body loss or video grid."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ..models.process import Process
from ..models.state import Statistics
from ..models.transformer import Velocity
from ..skeleton.store import Skeleton
from .objective import projected_huber, weighted

EMPTY_SLOTS = (False, False, False, False)


def empty_pose(camera: Tensor, frames: int) -> Skeleton:
    return Skeleton(camera.new_zeros(frames, 4, 17, 4), camera)


@dataclass(frozen=True)
class BallExample:
    name: str
    xyz: Tensor
    weight: Tensor
    camera: Tensor
    points: Tensor

    @property
    def frames(self) -> int:
        return len(self.xyz)

    def __post_init__(self) -> None:
        n = self.frames
        if (
            not n
            or self.xyz.shape != (n, 3)
            or self.weight.shape != (n,)
            or self.weight.dtype != torch.bool
            or not self.weight.any()
            or self.camera.shape != (3, 7)
            or self.points.shape != (n, 4)
        ):
            raise ValueError("Invalid ball-only example")
        for x in (self.xyz, self.points, self.camera):
            if x.dtype != torch.float32 or x.requires_grad or not x.isfinite().all():
                raise ValueError("Expected fixed finite FP32 arrays")
        k, r, t = self.camera.split((3, 3, 1), 1)
        if (
            not torch.allclose(r.T @ r, torch.eye(3), atol=1e-5)
            or torch.linalg.det(r) <= 0
            or k[0, 0] <= 0
            or k[1, 1] <= 0
            or not torch.equal(k[2], torch.tensor([0.0, 0.0, 1.0]))
            or ((self.xyz[self.weight] @ r[2]) + t[2] <= 0).any()
        ):
            raise ValueError("Invalid calibrated camera")
        u, v, score, seen = self.points.T
        if (
            ((seen != 0) & (seen != 1)).any()
            or self.points[seen == 0].any()
            or (
                (seen > 0)
                & (
                    (score < 0.5)
                    | (score > 1)
                    | (u < -0.5)
                    | (v < -0.5)
                    | (u >= 768)
                    | (v >= 448)
                )
            ).any()
        ):
            raise ValueError("Invalid i935 rows")


def ball_loss(
    model: Velocity,
    example: BallExample,
    stats: Statistics,
    rng: torch.Generator,
    *,
    feedback: bool,
) -> dict[str, Tensor]:
    cfg = model.cfg
    if not (
        cfg.method == "fm"
        and cfg.fm_target == "velocity"
        and cfg.ball_feedback
        and cfg.video_dropout
        and cfg.projection_weight
    ):
        raise ValueError("Expected ball FM with feedback, empty video and projection")
    device = rng.device
    path = Process(cfg)
    n = example.frames
    camera = example.camera.to(device)
    weight = example.weight.to(device)
    xyz = example.xyz.to(device)
    eps = path.initial(n, rng)
    s = path.time(rng)
    # Masked context is independent noise, never a zero-valued clean target
    # exposing exact rally boundaries or out-of-play XYZ from a real clip.
    truth = stats.constant(n)._replace(ball=xyz)
    clean = stats.normalize(truth)
    context = torch.randn((n, 3), generator=rng, device=device)
    clean = clean._replace(ball=torch.where(weight[:, None], clean.ball, context))
    state, target = path.training_pair(clean, eps, s)
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        cond = model.condition(
            None, n, empty_pose(camera, n), example.points, player_slots=EMPTY_SLOTS
        )
        if feedback:
            with (
                torch.no_grad(),
                torch.autocast(
                    device.type,
                    dtype=torch.bfloat16,
                    enabled=device.type == "cuda",
                    cache_enabled=False,
                ),
            ):
                first = model(state, s, cond)
                cond = model.feedback(
                    cond, stats.decode(path.estimate(state, first, s))
                )
        out = model(state, s, cond)
    velocity = weighted((out.ball.float() - target.ball).square().mean(-1), weight)
    estimate = stats.decode(path.estimate(state, out, s)).ball
    k, r, t = camera.split((3, 3, 1), 1)
    projection, excluded = projected_huber(estimate, xyz, weight, k, r, t.flatten())
    return dict(
        ball=velocity,
        projection_ball=projection,
        excluded_ball_fraction=excluded,
        total=velocity + cfg.projection_weight * projection,
    )
