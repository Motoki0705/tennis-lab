"""Supervised positions and token-normalized optimizer updates."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn.functional import cross_entropy
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler

from .batches import MicroBatch
from .config import TrainingConfig


def supervised_loss(
    model: nn.Module, batch: MicroBatch, device: torch.device
) -> Tensor:
    inputs = {
        key: value.to(device, non_blocking=True) for key, value in batch.inputs.items()
    }
    pixels = inputs.pop("pixel_values_videos")
    rows = batch.rows.to(device, non_blocking=True)
    positions = batch.positions.to(device, non_blocking=True)
    targets = batch.targets.to(device, non_blocking=True)
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        with torch.no_grad():
            video = model.model.get_video_features(
                pixels, inputs["video_grid_thw"], return_dict=True
            )
        hidden = model.model(
            **inputs, mm_encoder_outputs={"video": video}, use_cache=False
        ).last_hidden_state
        logits = model.lm_head(hidden[rows, positions])
    return cross_entropy(logits.float(), targets, reduction="sum")


def make_optimizer(
    model: nn.Module, config: TrainingConfig, steps: int
) -> tuple[AdamW, LambdaLR]:
    optimizer = AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=config.learning_rate,
        weight_decay=0.0,
    )
    warmup_steps: int = math.ceil(steps * config.warmup_ratio)

    def multiplier(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        fraction = (step - warmup_steps) / max(1, steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * fraction))

    return optimizer, LambdaLR(optimizer, multiplier)


@dataclass(frozen=True)
class Update:
    loss: float
    examples: int
    tokens: int
    supervised_tokens: int
    visual_tokens: int


def train_update(
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    batches: Iterable[MicroBatch],
    device: torch.device,
) -> Update:
    """Average gradients over the actual supervised tokens, including a short last batch."""
    optimizer.zero_grad(set_to_none=True)
    losses = []
    examples = supervised_tokens = tokens = visual_tokens = 0
    for batch in batches:
        loss = supervised_loss(model, batch, device)
        loss.backward()
        losses.append(loss.detach())
        examples += batch.examples
        tokens += batch.tokens
        supervised_tokens += batch.targets.numel()
        visual_tokens += batch.visual_tokens
    if not losses:
        raise ValueError("An optimizer update requires at least one micro-batch")
    loss_sum = float(torch.stack(losses).sum(dtype=torch.float64).item())
    if not math.isfinite(loss_sum):
        raise ValueError("Non-finite A1 loss")

    parameters = [
        parameter for group in optimizer.param_groups for parameter in group["params"]
    ]
    for parameter in parameters:
        if parameter.grad is not None:
            parameter.grad.div_(supervised_tokens)
    nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    return Update(
        loss_sum / supervised_tokens,
        examples,
        tokens,
        supervised_tokens,
        visual_tokens,
    )


def epoch_order(count: int, seed: int, epoch: int) -> list[int]:
    order: list[int] = torch.randperm(
        count, generator=torch.Generator().manual_seed(seed + epoch)
    ).tolist()
    return order
