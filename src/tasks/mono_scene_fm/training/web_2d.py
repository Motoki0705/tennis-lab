"""Observation-only E026 examples and the s=0 objective. No synthetic teachers."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor
from torch.nn import functional as F

from src.utils.physics.ball.surfaces import TENNIS_BALL

from ..configuration.flow import FlowConfig
from ..features.inputs import Row
from ..models.process import Process
from ..models.state import Statistics
from ..models.transformer import FeatureGrid, PlayerSlots, Velocity
from ..skeleton.store import Skeleton
from .data import Dataset
from .occlusion import Hidden, hide

# 1% quantile over both ankles of every valid player time of the 44 match train
# clips. The SMPL-X ankle joint is above the sole, so 0 would be too late.
ANKLE_FLOOR_M = 0.045


@dataclass(frozen=True)
class WebExample:
    name: str
    split: Literal["train", "val", "test"]
    features: FeatureGrid
    pose: Skeleton
    ball_2d: Tensor
    player_slots: PlayerSlots  # whole-clip occupancy, independent of joint visibility

    @property
    def frames(self) -> int:
        return len(self.ball_2d)

    def __post_init__(self) -> None:
        joints, camera = self.pose
        if (
            self.ball_2d.ndim != 2
            or not self.frames
            or self.ball_2d.shape != (self.frames, 4)
            or joints.shape != (self.frames, 4, 17, 4)
            or camera.shape != (3, 7)
            or len(self.player_slots) != 4
            or any(type(v) is not bool for v in self.player_slots)
        ):
            raise ValueError("Invalid Web observations or slots")
        for tensor in (camera, joints, self.ball_2d):
            if (
                tensor.dtype != torch.float32
                or tensor.requires_grad
                or not tensor.isfinite().all()
            ):
                raise ValueError("Expected finite, fixed FP32 observations")
        k, r, _ = camera.split((3, 3, 1), -1)
        eye = torch.eye(3, device=camera.device)
        if (
            not torch.equal(k[2], eye[2])
            or k[0, 0] <= 0
            or k[1, 1] <= 0
            or not torch.allclose(r.T @ r, eye, atol=1e-5)
            or torch.linalg.det(r) <= 0
        ):
            raise ValueError("Invalid pinhole calibration")
        for points in (joints, self.ball_2d):
            score, valid = points[..., 2:].unbind(-1)
            if ((score < 0) | (score > 1) | ((valid != 0) & (valid != 1))).any():
                raise ValueError("Invalid confidence or validity flag")


@dataclass(frozen=True, kw_only=True)
class MixedDataset(Dataset):
    """Only train updates see Web examples. Statistics and val stay supervised."""

    web_train: tuple[WebExample, ...]
    web_manifest_sha256: str
    web_features: Row  # version, revision and digests of the frozen grids

    def __post_init__(self) -> None:
        if (
            not self.train
            or not self.web_train
            or any(e.row["split"] != "train" for e in self.train)
            or any(w.split != "train" for w in self.web_train)
            or len({w.name for w in self.web_train}) != len(self.web_train)
            or not re.fullmatch("[a-f0-9]{64}", self.web_manifest_sha256)
        ):
            raise ValueError(
                "Expected distinct Web train clips, manifest and 3D train pool"
            )
        # Save the ordered subset too: the manifest alone does not fix sampling.
        identity = dict(
            self.identity,
            web_2d=dict(
                manifest_sha256=self.web_manifest_sha256,
                features=self.web_features,
                examples=[w.name for w in self.web_train],
                recipe="s0-3to1-v1",
            ),
        )
        object.__setattr__(self, "identity", identity)


def draw_at(seed: int, step: int) -> tuple[Literal["3d", "web_2d"], int]:
    """Source and zero-based ordinal within source, including after resume."""
    if step < 0:
        raise ValueError("Negative update index")
    block, pos = divmod(step, 4)
    web = random.Random(f"web-2d:{seed}:{block}").randrange(4)
    if pos == web:
        return "web_2d", block
    return "3d", block * 3 + pos - int(pos > web)


def detection_loss(
    limbs: Tensor,
    ball: Tensor,
    pose: Skeleton,
    ball_2d: Tensor,
    player_slots: PlayerSlots,
) -> dict[str, Tensor]:
    """FP32, COCO 5..16 and ball. Missing groups have no loss or denominator."""
    k, r, t = pose.camera.split((3, 3, 1), -1)
    slots = torch.tensor(player_slots, device=limbs.device)
    terms: dict[str, Tensor] = {}
    losses = []
    for name, xyz, points in (
        ("limbs", limbs, pose.joints[:, :, 5:]),
        ("ball", ball, ball_2d),
    ):
        if xyz.shape != (*points.shape[:-1], 3):
            raise ValueError("Detection and prediction dimensions disagree")
        weight = points[..., 2] * points[..., 3]
        if name == "limbs":
            weight = weight * slots[:, None]
        camera = xyz @ r.T + t.T
        behind = camera[..., 2] < 0.1
        seen = weight > 0
        keep = seen & ~behind
        terms[f"{name}_excluded"] = (seen & behind).sum().float()
        terms[f"{name}_points"] = keep.sum().float()
        if not keep.any():
            continue
        hom = camera[keep] @ k.T
        xy = hom[:, :2] / hom[:, 2:]
        error = (xy - points[keep][:, :2]) / 32
        huber = F.huber_loss(error, torch.zeros_like(error), reduction="none").mean(-1)
        w = weight[keep]
        loss = (huber * w).sum() / w.sum()
        terms[f"detected_{name}"] = loss
        losses.append(loss)
    if not losses:
        raise ValueError("No usable 2D detections")
    terms["total"] = 0.5 * torch.stack(losses).sum()
    return terms


def floor_loss(limbs: Tensor, ball: Tensor, player_slots: PlayerSlots) -> Tensor:
    """Mean metres below the court for both ankles, then for the ball centre.

    A player who slides away along the viewing ray sinks without any projection
    error. This also holds at times without detections. Nothing pulls downwards.
    """
    slots = torch.tensor(player_slots, device=limbs.device)
    ankles = F.relu(ANKLE_FLOOR_M - limbs[:, :, 10:, 2]) * slots[:, None]
    count = slots.sum().clamp_min(1) * ankles.shape[0] * ankles.shape[2]
    return torch.stack(
        (ankles.sum() / count, F.relu(TENNIS_BALL.radius_m - ball[:, 2]).mean())
    )


def validate_web_config(cfg: FlowConfig) -> None:
    if (
        cfg.method != "fm"
        or cfg.fm_target != "velocity"
        or cfg.feedback_limit is None
        or not cfg.ball_2d
        or cfg.video_dropout
    ):
        raise ValueError(
            "Web updates require velocity FM, limb FK, detections and no video dropout"
        )


def web_loss(
    model: Velocity,
    example: WebExample,
    stats: Statistics,
    rng: torch.Generator,
    *,
    hidden: Hidden | None = None,
) -> dict[str, Tensor]:
    validate_web_config(model.cfg)
    if model.fk is None:
        raise ValueError("Missing limb FK")
    device = rng.device
    path = Process(model.cfg)
    state = path.initial(example.frames, rng)
    s = torch.zeros((), device=device)
    pose = example.pose.to(device)
    ball = example.ball_2d.to(device)

    # Missing detections must not supply coordinates through the input embedding.
    def observed(points: Tensor) -> Tensor:
        return torch.where(points[..., 3:] > 0, points, 0.0)

    visible = Skeleton(observed(pose.joints), pose.camera), observed(ball)
    if hidden is not None:
        visible = hide(*visible, hidden)
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        cond = model.condition(
            example.features,
            example.frames,
            *visible,
            player_slots=example.player_slots,
        )
        prediction = model(state, s, cond)
    estimate = stats.decode(path.estimate(state, prediction, s))
    # Unlike feedback, the FK and projection here must retain gradients.
    limbs = model.fk(estimate)
    # Hidden detections stay in the loss: the video must place those times.
    terms = detection_loss(limbs, estimate.ball, pose, ball, example.player_slots)
    if model.cfg.floor_weight:
        below = floor_loss(limbs, estimate.ball, example.player_slots)
        terms["below_ankles"], terms["below_ball"] = below.unbind()
        # The same halves as the projection: each group carries its own metres.
        terms["total"] = terms["total"] + model.cfg.floor_weight * 0.5 * below.sum()
    return terms
