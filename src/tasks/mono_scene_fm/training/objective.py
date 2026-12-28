"""Masked scene supervision. Optional previous clean prediction for E009."""

from __future__ import annotations

import random

import torch
from torch import Tensor
from torch.nn import functional as F

from ..models.feedback import LimbFK
from ..models.process import Process
from ..models.state import Scene, Statistics
from ..models.transformer import Velocity
from .data import Example
from .occlusion import Hidden, hide
from .temporal import temporal_loss


def weighted(values: Tensor, weights: Tensor) -> Tensor:
    return (values * weights).sum() / weights.sum().clamp_min(1)


def components(
    prediction: Scene,
    target: Scene,
    weights: Scene,
    *,
    pelvis: Tensor,
    split_static: bool = False,
) -> dict[str, Tensor]:
    """``pelvis`` [F,4]: the times with a position, also those without a pose."""
    errors = Scene(
        *((p.float() - t).square() for p, t in zip(prediction, target, strict=True))
    )
    terms = {
        "ball": weighted(errors.ball.mean(-1), weights.ball),
        "pelvis": weighted(
            errors.players[..., :3].mean(-1),
            pelvis,
        ),
        "root": weighted(errors.players[..., 3:9].mean(-1), weights.players),
        "body": weighted(errors.players[..., 9:].mean(-1), weights.players),
    }
    if split_static:
        terms["beta"] = weighted(errors.static[..., :10].mean(-1), weights.static)
        terms["scale"] = weighted(errors.static[..., 10], weights.static)
    else:
        terms["static"] = weighted(errors.static.mean(-1), weights.static)
    return terms


def masked_mse(
    prediction: Scene,
    target: Scene,
    weights: Scene,
    *,
    pelvis: Tensor,
    loss: str = "grouped",
    static_weight: float = 1.0,
) -> dict[str, Tensor]:
    if loss == "split":
        result = components(prediction, target, weights, pelvis=pelvis)
    elif loss == "grouped":
        if not torch.equal(pelvis, weights.players):
            raise ValueError("The grouped loss cannot use a position without a pose")
        result = {
            key: weighted((p.float() - t).square().mean(-1), w)
            for key, p, t, w in zip(
                Scene._fields, prediction, target, weights, strict=True
            )
        }
    else:
        raise ValueError("Unknown scene loss")
    result["static"] = result["static"] * static_weight
    result["total"] = torch.stack(list(result.values())).sum()
    return result


def projected_huber(
    pred: Tensor, truth: Tensor, weight: Tensor, K: Tensor, R: Tensor, t: Tensor
) -> tuple[Tensor, Tensor]:
    """Mean component Huber in patch units, plus fraction of valid points excluded."""
    p, q = pred @ R.T + t, truth @ R.T + t
    excluded = p[..., 2] < 0.1
    keep = (weight > 0) & ~excluded

    def pixels(points: Tensor) -> Tensor:
        # Mask before division, including points on the camera plane.
        hom = points @ K.T
        depth = torch.where(keep, hom[..., 2], 1.0)
        return torch.where(keep[..., None], hom[..., :2], 0.0) / depth[..., None]

    error = (pixels(p) - pixels(q)) / 32
    loss = F.huber_loss(
        error, torch.zeros_like(error), reduction="none", delta=1.0
    ).mean(-1)
    return weighted(loss, weight * keep), weighted(excluded.float(), weight)


def fk_loss(fk: LimbFK, estimate: Scene, truth: Scene, valid: Tensor) -> Tensor:
    """Mean component Huber over 22 pelvis-relative joints, including orientation."""
    keep = valid > 0
    active = keep.any(0)

    def positions(scene: Scene) -> Tensor:
        masked = Scene(
            scene.ball,
            torch.where(keep[..., None], scene.players, 0.0),
            torch.where(active[:, None], scene.static, 0.0),
        )
        return fk.relative(masked)

    error = F.huber_loss(
        positions(estimate), positions(truth), reduction="none", delta=0.1
    )
    return weighted(error.mean((-1, -2)), valid)


def flow_loss(
    model: Velocity,
    example: Example,
    stats: Statistics,
    rng: torch.Generator,
    *,
    feedback: bool = False,
    hide_video: bool = False,
    hidden: Hidden | None = None,
    time_rng: random.Random | None = None,
    monitor: bool = False,
) -> dict[str, Tensor]:
    if not isinstance(example, Example):
        raise TypeError("flow_loss requires a 3D teacher")
    device = rng.device
    cfg = model.cfg
    path = Process(cfg)
    truth = example.target().to(device)
    x = stats.normalize(truth)
    eps = path.initial(example.frames, rng)
    s = path.time(rng, (), time_rng, monitor)
    state, target = path.training_pair(x, eps, s)
    pose, ball_2d = example.pose, example.ball_2d
    if hidden is not None:
        if pose is None or ball_2d is None:
            raise ValueError("Hiding requires joint and ball detections")
        # Feedback reads the detections of the condition, so they are absent there too.
        pose, ball_2d = hide(pose, ball_2d, hidden)
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        cond = model.condition(
            None if hide_video else example.features,
            example.frames,
            pose,
            ball_2d,
            player_slots=example.player_slots,
        )
        if feedback:
            # Never cache no-grad BF16 weights for the differentiated pass.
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
        prediction = model(state, s, cond)
    weights = example.weights().to(device)
    pelvis = example.pelvis_weight().to(device)
    terms = masked_mse(
        prediction,
        target,
        weights,
        pelvis=pelvis,
        loss=cfg.loss,
        static_weight=cfg.static_weight,
    )
    weight = path.mse_weight(s)
    if weight is not None:
        terms = {key: value * weight for key, value in terms.items()}
    terms["flow_time"] = s
    if not (cfg.temporal_weight or cfg.projection_weight or cfg.fk_weight):
        return terms
    clean = path.estimate(state, prediction, s)
    if cfg.temporal_weight:
        if stats.temporal_rms is None:
            raise ValueError("Missing train RMS for temporal loss")
        deltas = temporal_loss(
            clean.players - x.players, weights.players, stats.temporal_rms
        )
        terms.update(deltas)
        terms["temporal"] = torch.stack(list(deltas.values())).mean()
        terms["total"] = terms["total"] + cfg.temporal_weight * terms["temporal"]
    if cfg.fk_weight or cfg.projection_weight:
        estimate = stats.decode(clean)
    if cfg.fk_weight:
        if model.fk is None:
            raise ValueError("Missing SMPL-X FK")
        terms["fk"] = fk_loss(model.fk, estimate, truth, weights.players)
        terms["total"] = terms["total"] + cfg.fk_weight * terms["fk"]
    if cfg.projection_weight:
        if cond.pose is not None:
            K, R, t = cond.pose.camera.split((3, 3, 1), -1)
            t = t.flatten()
        else:
            K, R, t = (
                torch.as_tensor(example.table[key], dtype=torch.float32, device=device)
                for key in ("K", "R", "t")
            )
        for name, p, q, w in (
            ("ball", estimate.ball, truth.ball, weights.ball),
            (
                "pelvis",
                estimate.players[..., :3],
                truth.players[..., :3],
                pelvis,
            ),
        ):
            value, excluded = projected_huber(p, q, w, K, R, t)
            terms[f"projection_{name}"] = value
            terms[f"excluded_{name}_fraction"] = excluded
        terms["total"] = terms["total"] + cfg.projection_weight * (
            terms["projection_ball"] + terms["projection_pelvis"]
        )
    return terms
