"""One-example multimodal forwards and token-normalized optimizer updates."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn.functional import cross_entropy
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler

from src.tasks.event_vlm.sft.adapters import EncodedChat

from .config import TrainingConfig


def supervised_loss(
    model: nn.Module, batch: dict[str, Tensor], device: torch.device
) -> tuple[Tensor, int]:
    labels = batch["labels"]
    if (
        labels.ndim != 2
        or labels.size(0) != 1
        or labels.shape != batch["input_ids"].shape
    ):
        raise ValueError("Expected a single unpadded chat with token-aligned labels")
    if labels.size(1) < 2 or labels[0, 0].item() != -100:
        raise ValueError("A supervised token must follow a prompt token")
    shifted = labels[0, 1:]
    positions = torch.where(shifted != -100)[0]
    if positions.numel() == 0:
        raise ValueError("A1 chat has no supervised tokens")
    targets = shifted[positions].to(device)
    inputs = {key: value.to(device) for key, value in batch.items() if key != "labels"}
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        logits = model(
            **inputs, logits_to_keep=positions.to(device), use_cache=False
        ).logits
    return cross_entropy(logits[0].float(), targets, reduction="sum"), positions.numel()


def make_optimizer(
    model: nn.Module, config: TrainingConfig, steps: int
) -> tuple[AdamW, LambdaLR]:
    optimizer = AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=config.learning_rate,
        weight_decay=0.0,
    )
    warmup_steps = math.ceil(steps * config.warmup_ratio)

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
    indices: Sequence[int],
    encode: Callable[[int], EncodedChat],
    device: torch.device,
) -> Update:
    """Average gradients over the actual supervised tokens, including a short last batch."""
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.0
    supervised_tokens = tokens = visual_tokens = 0
    for index in indices:
        encoded = encode(index)
        loss, count = supervised_loss(model, encoded.batch, device)
        if count != encoded.tokens.output:
            raise ValueError(
                f"Supervised token count disagrees for {encoded.candidate_id}"
            )
        value = float(loss.detach().item())
        if not math.isfinite(value):
            raise ValueError(f"Non-finite A1 loss for {encoded.candidate_id}")
        loss.backward()
        loss_sum += value
        tokens += encoded.tokens.total
        supervised_tokens += count
        visual_tokens += encoded.tokens.image + encoded.tokens.video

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
        len(indices),
        tokens,
        supervised_tokens,
        visual_tokens,
    )


def epoch_order(count: int, seed: int, epoch: int) -> list[int]:
    order: list[int] = torch.randperm(
        count, generator=torch.Generator().manual_seed(seed + epoch)
    ).tolist()
    return order
