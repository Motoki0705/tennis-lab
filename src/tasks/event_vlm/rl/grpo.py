"""Core GRPO math, batched VLM rollout generation, and token-level policy updates."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor

from .config import GrpoConfig
from .dataset import PromptItem
from .rewards import RewardBreakdown, score_completion


@dataclass(frozen=True)
class RolloutCandidate:
    """One generated completion and its deterministic reward breakdown."""

    completion_ids: Tensor  # 1D CPU LongTensor (includes EOS if stopped naturally)
    completion_text: str
    truncated: bool
    breakdown: RewardBreakdown


@dataclass(frozen=True)
class GroupRollout:
    """All G rollouts for one prompt with group-relative advantages."""

    item: PromptItem
    candidates: tuple[RolloutCandidate, ...]
    advantages: tuple[float, ...]
    reward_mean: float
    reward_std: float
    skipped_zero_var: bool


@dataclass(frozen=True)
class PromptUpdateMetrics:
    """Accumulated step statistics for one prompt group."""

    loss_sum: float
    kl_sum: float
    clip_count: int
    active_tokens: int
    active_groups: int
    skipped_zero_var_groups: int
    reward_sum: float
    reward_sq_sum: float
    rollout_count: int
    think_closed_count: int
    has_reasoning_count: int
    format_valid_count: int
    label_valid_count: int
    exact_correct_count: int
    kind_correct_count: int
    kind_support_count: int
    truncated_count: int
    completion_tokens_sum: int
    reasoning_chars_sum: int
    unique_completions_sum: int
    # Per-task tracking (A1 contact vs DB QA)
    a1_rollouts: int
    a1_reward_sum: float
    a1_exact_count: int
    dbqa_rollouts: int
    dbqa_reward_sum: float
    dbqa_exact_count: int


def compute_group_advantages(
    rewards: list[float],
    *,
    adv_eps: float = 1e-4,
    zero_var_eps: float = 1e-6,
) -> tuple[tuple[float, ...], float, float, bool]:
    """Return (advantages, mean, std, skipped_zero_var) for one rollout group."""
    if len(rewards) < 2:
        raise ValueError("GRPO requires at least 2 rollouts per group")
    n = len(rewards)
    mean = sum(rewards) / n
    var = sum((r - mean) ** 2 for r in rewards) / n
    std = math.sqrt(max(0.0, var))
    if std < zero_var_eps:
        return tuple(0.0 for _ in rewards), mean, std, True
    denom = std + adv_eps
    advs = tuple((r - mean) / denom for r in rewards)
    return advs, mean, std, False


def compute_k3_kl(logp_theta: Tensor, logp_ref: Tensor) -> Tensor:
    """Schulman unbiased k3 KL estimator: exp(logp_ref - logp_theta) - (logp_ref - logp_theta) - 1."""
    log_ratio = torch.clamp(logp_ref - logp_theta, min=-20.0, max=20.0)
    return torch.exp(log_ratio) - log_ratio - 1.0


def compute_grpo_token_loss(
    *,
    logp_theta: Tensor,
    logp_old: Tensor,
    logp_ref: Tensor,
    advantages: Tensor,
    clip_low: float,
    clip_high: float,
    kl_beta: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute per-token GRPO loss, k3 KL, and clip indicator mask.

    All inputs are 1D float32 tensors aligned on valid completion tokens.
    """
    log_ratio = torch.clamp(logp_theta - logp_old, min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, min=1.0 - clip_low, max=1.0 + clip_high)
    surr1 = ratio * advantages
    surr2 = clipped_ratio * advantages
    policy_loss = -torch.minimum(surr1, surr2)
    kl = compute_k3_kl(logp_theta, logp_ref)
    total_loss = policy_loss + kl_beta * kl
    clipped = (
        (surr2 < surr1)
        | ((advantages > 0) & (ratio > 1.0 + clip_high))
        | ((advantages < 0) & (ratio < 1.0 - clip_low))
    )
    return total_loss, kl, clipped


def _repeat_video_outputs(video_out: Any, batch_size: int) -> Any:
    """Repeat a single prompt's BaseModelOutputWithPooling across batch_size sequences."""
    from transformers.modeling_outputs import BaseModelOutputWithPooling

    pooler = video_out.pooler_output
    if isinstance(pooler, tuple):
        repeated = pooler * batch_size
    elif isinstance(pooler, list):
        repeated = tuple(pooler) * batch_size
    else:
        repeated = tuple(pooler for _ in range(batch_size))
    return BaseModelOutputWithPooling(pooler_output=cast(Any, repeated))


def _base_causal_lm(model: Any) -> Any:
    """Unwrap PeftModel to the underlying CausalLM while keeping in-place LoRA layers."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def encode_prompt_video_once(
    model: Any,
    item: PromptItem,
    device: torch.device,
) -> tuple[Any, Tensor]:
    """Run the frozen vision encoder once per prompt and return (video_out, video_grid_thw)."""
    pixels = item.pixel_values_videos.to(device, non_blocking=True)
    grid = item.video_grid_thw.to(device, non_blocking=True)
    vlm = _base_causal_lm(model).model
    with (
        torch.no_grad(),
        torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ),
    ):
        video_out = vlm.get_video_features(pixels, grid, return_dict=True)
    return video_out, grid


def generate_group_rollouts(
    model: Any,
    tokenizer: Any,
    item: PromptItem,
    video_out: Any,
    video_grid_thw: Tensor,
    *,
    cfg: GrpoConfig,
    eos_token_ids: list[int],
    pad_token_id: int,
    device: torch.device,
) -> GroupRollout:
    """Generate G completions for a single prompt, reusing precomputed vision features."""
    g = cfg.group_size
    prompt_len = item.prompt_tokens
    input_ids = item.input_ids.to(device).expand(g, -1).contiguous()
    attention_mask = item.attention_mask.to(device).expand(g, -1).contiguous()
    mm_token_type_ids = item.mm_token_type_ids.to(device).expand(g, -1).contiguous()
    repeated_video = _repeat_video_outputs(video_out, g)
    repeated_grid = video_grid_thw.repeat(g, 1)

    was_training = model.training
    model.eval()
    try:
        with (
            torch.no_grad(),
            torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ),
        ):
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                mm_token_type_ids=mm_token_type_ids,
                video_grid_thw=repeated_grid,
                mm_encoder_outputs={"video": repeated_video},
                do_sample=True,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                top_k=cfg.top_k,
                repetition_penalty=cfg.repetition_penalty,
                max_new_tokens=cfg.max_new_tokens,
                eos_token_id=eos_token_ids,
                pad_token_id=pad_token_id,
                use_cache=True,
            )
    finally:
        if was_training:
            model.train()

    eos_set = set(eos_token_ids)
    candidates: list[RolloutCandidate] = []
    rewards: list[float] = []
    comp_matrix = generated[:, prompt_len:].detach().cpu()

    for row_idx in range(g):
        row = comp_matrix[row_idx].tolist()
        # Trim tokens after the first EOS token (keeping EOS inside completion_ids for logprob).
        stop_idx: int | None = None
        for pos, tok in enumerate(row):
            if tok in eos_set:
                stop_idx = pos
                break
        if stop_idx is not None:
            comp_ids = torch.tensor(row[: stop_idx + 1], dtype=torch.long)
            text_ids = row[:stop_idx]
            truncated = False
        else:
            # Drop trailing pad if any (should not occur without EOS, but guard cleanly).
            end = len(row)
            while end > 0 and row[end - 1] == pad_token_id:
                end -= 1
            comp_ids = torch.tensor(row[: max(1, end)], dtype=torch.long)
            text_ids = row[:end]
            truncated = len(row) >= cfg.max_new_tokens

        text = tokenizer.decode(text_ids, skip_special_tokens=False)
        breakdown = score_completion(
            text,
            item.target,
            enable_thinking=cfg.enable_thinking,
            truncated=truncated,
        )
        candidates.append(
            RolloutCandidate(
                completion_ids=comp_ids,
                completion_text=text,
                truncated=truncated,
                breakdown=breakdown,
            )
        )
        rewards.append(breakdown.reward)

    advs, mean, std, skipped = compute_group_advantages(
        rewards, adv_eps=cfg.adv_eps, zero_var_eps=cfg.zero_var_eps
    )
    return GroupRollout(
        item=item,
        candidates=tuple(candidates),
        advantages=advs,
        reward_mean=mean,
        reward_std=std,
        skipped_zero_var=skipped,
    )


def _build_completion_batch(
    item: PromptItem,
    completions: list[Tensor],
    *,
    pad_token_id: int,
    device: torch.device,
) -> tuple[dict[str, Tensor], Tensor, Tensor, Tensor, list[int]]:
    """Right-pad prompt + completion sequences and gather only completion target positions."""
    batch_size = len(completions)
    prompt_len = item.prompt_tokens
    comp_lens = [int(c.numel()) for c in completions]
    max_comp = max(comp_lens)
    total_len = prompt_len + max_comp

    input_ids = torch.full(
        (batch_size, total_len), pad_token_id, dtype=item.input_ids.dtype
    )
    attention_mask = torch.zeros(
        (batch_size, total_len), dtype=item.attention_mask.dtype
    )
    mm_token_type_ids = torch.zeros(
        (batch_size, total_len), dtype=item.mm_token_type_ids.dtype
    )

    input_ids[:, :prompt_len] = item.input_ids
    attention_mask[:, :prompt_len] = item.attention_mask
    mm_token_type_ids[:, :prompt_len] = item.mm_token_type_ids

    rows_list: list[int] = []
    pos_list: list[int] = []
    target_list: list[int] = []

    for b_idx, comp in enumerate(completions):
        c_len = int(comp.numel())
        input_ids[b_idx, prompt_len : prompt_len + c_len] = comp
        attention_mask[b_idx, prompt_len : prompt_len + c_len] = 1
        # Position p predicts token p + 1, so completion token j (at prompt_len + j)
        # is predicted from hidden position (prompt_len - 1 + j).
        for j in range(c_len):
            rows_list.append(b_idx)
            pos_list.append(prompt_len - 1 + j)
            target_list.append(int(comp[j].item()))

    inputs = {
        "input_ids": input_ids.to(device, non_blocking=True),
        "attention_mask": attention_mask.to(device, non_blocking=True),
        "mm_token_type_ids": mm_token_type_ids.to(device, non_blocking=True),
    }
    rows = torch.tensor(rows_list, dtype=torch.long, device=device)
    positions = torch.tensor(pos_list, dtype=torch.long, device=device)
    targets = torch.tensor(target_list, dtype=torch.long, device=device)
    return inputs, rows, positions, targets, comp_lens


def compute_completion_logprobs(
    model: Any,
    item: PromptItem,
    completions: list[Tensor],
    video_out: Any,
    video_grid_thw: Tensor,
    *,
    pad_token_id: int,
    device: torch.device,
    requires_grad: bool,
) -> Tensor:
    """Compute per-token log probabilities over completion tokens only (slicing lm_head)."""
    batch_size = len(completions)
    inputs, rows, positions, targets, _ = _build_completion_batch(
        item, completions, pad_token_id=pad_token_id, device=device
    )
    repeated_video = _repeat_video_outputs(video_out, batch_size)
    repeated_grid = video_grid_thw.repeat(batch_size, 1)

    base_lm = _base_causal_lm(model)
    ctx = torch.enable_grad() if requires_grad else torch.no_grad()
    with (
        ctx,
        torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ),
    ):
        hidden = base_lm.model(
            **inputs,
            video_grid_thw=repeated_grid,
            mm_encoder_outputs={"video": repeated_video},
            use_cache=False,
        ).last_hidden_state
        logits = base_lm.lm_head(hidden[rows, positions])
        # Fused negative cross-entropy gives exact log p(target | context) without
        # materializing a second [N, vocab_size] log_softmax tensor.
        logprobs = -F.cross_entropy(logits.float(), targets, reduction="none")
    return logprobs


def accumulate_group_gradients(
    model: Any,
    rollout: GroupRollout,
    video_out: Any,
    video_grid_thw: Tensor,
    *,
    cfg: GrpoConfig,
    pad_token_id: int,
    device: torch.device,
    loss_scale_denom: float | None = None,
) -> PromptUpdateMetrics:
    """Compute ref/policy logprobs in memory-safe mini-batches and backprop GRPO loss.

    When loss_scale_denom is None, raw summed token loss is backpropagated and the
    caller divides accumulated parameter gradients by total active completion tokens
    at the optimizer step boundary (exact Dr.GRPO token-level normalization).
    """
    cands = rollout.candidates
    g = len(cands)
    rewards = [c.breakdown.reward for c in cands]
    is_a1 = rollout.item.target.source_kind in ("web_a1", "meiji_a1_multicam")

    think_closed = sum(1 for c in cands if c.breakdown.think_closed)
    has_reasoning = sum(1 for c in cands if c.breakdown.has_reasoning)
    format_valid = sum(1 for c in cands if c.breakdown.format_valid)
    label_valid = sum(1 for c in cands if c.breakdown.label_valid)
    exact_correct = sum(1 for c in cands if c.breakdown.exact_correct)
    kind_correct = sum(1 for c in cands if c.breakdown.kind_correct is True)
    kind_support = sum(1 for c in cands if c.breakdown.kind_correct is not None)
    truncated_cnt = sum(1 for c in cands if c.breakdown.truncated)
    comp_tokens = sum(int(c.completion_ids.numel()) for c in cands)
    reasoning_chars = sum(c.breakdown.reasoning_chars for c in cands)
    unique_completions = len({c.completion_text.strip() for c in cands})

    if rollout.skipped_zero_var:
        return PromptUpdateMetrics(
            loss_sum=0.0,
            kl_sum=0.0,
            clip_count=0,
            active_tokens=0,
            active_groups=0,
            skipped_zero_var_groups=1,
            reward_sum=sum(rewards),
            reward_sq_sum=sum(r * r for r in rewards),
            rollout_count=g,
            think_closed_count=think_closed,
            has_reasoning_count=has_reasoning,
            format_valid_count=format_valid,
            label_valid_count=label_valid,
            exact_correct_count=exact_correct,
            kind_correct_count=kind_correct,
            kind_support_count=kind_support,
            truncated_count=truncated_cnt,
            completion_tokens_sum=comp_tokens,
            reasoning_chars_sum=reasoning_chars,
            unique_completions_sum=unique_completions,
            a1_rollouts=g if is_a1 else 0,
            a1_reward_sum=sum(rewards) if is_a1 else 0.0,
            a1_exact_count=exact_correct if is_a1 else 0,
            dbqa_rollouts=0 if is_a1 else g,
            dbqa_reward_sum=0.0 if is_a1 else sum(rewards),
            dbqa_exact_count=0 if is_a1 else exact_correct,
        )

    loss_sum = 0.0
    kl_sum = 0.0
    clip_count = 0
    active_tokens = 0
    chunk_size = cfg.log_mini_batch_size

    model.train()
    for start in range(0, g, chunk_size):
        sub_cands = cands[start : start + chunk_size]
        sub_advs = rollout.advantages[start : start + chunk_size]
        completions = [c.completion_ids for c in sub_cands]

        # Build aligned per-token advantage vector.
        tok_adv_list: list[float] = []
        for cand, adv in zip(sub_cands, sub_advs, strict=True):
            tok_adv_list.extend([adv] * int(cand.completion_ids.numel()))
        tok_adv = torch.tensor(tok_adv_list, dtype=torch.float32, device=device)

        # Reference logprobs via zero-VRAM adapter disable.
        with model.disable_adapter():
            logp_ref = compute_completion_logprobs(
                model,
                rollout.item,
                completions,
                video_out,
                video_grid_thw,
                pad_token_id=pad_token_id,
                device=device,
                requires_grad=False,
            )

        # Current policy logprobs (with grad).
        logp_theta = compute_completion_logprobs(
            model,
            rollout.item,
            completions,
            video_out,
            video_grid_thw,
            pad_token_id=pad_token_id,
            device=device,
            requires_grad=True,
        )
        # For pure on-policy GRPO (ppo_epochs=1), logp_old == logp_theta.detach().
        logp_old = logp_theta.detach()

        tok_loss, tok_kl, tok_clip = compute_grpo_token_loss(
            logp_theta=logp_theta,
            logp_old=logp_old,
            logp_ref=logp_ref,
            advantages=tok_adv,
            clip_low=cfg.clip_low,
            clip_high=cfg.clip_high,
            kl_beta=cfg.kl_beta,
        )
        chunk_loss_sum = tok_loss.sum()
        if not torch.isfinite(chunk_loss_sum):
            raise ValueError(
                f"Non-finite GRPO loss encountered for {rollout.item.example_id}"
            )
        backward_loss = (
            chunk_loss_sum / loss_scale_denom
            if loss_scale_denom is not None
            else chunk_loss_sum
        )
        backward_loss.backward()

        loss_sum += float(chunk_loss_sum.detach().item())
        kl_sum += float(tok_kl.detach().sum().item())
        clip_count += int(tok_clip.detach().sum().item())
        active_tokens += int(tok_loss.numel())

    return PromptUpdateMetrics(
        loss_sum=loss_sum,
        kl_sum=kl_sum,
        clip_count=clip_count,
        active_tokens=active_tokens,
        active_groups=1,
        skipped_zero_var_groups=0,
        reward_sum=sum(rewards),
        reward_sq_sum=sum(r * r for r in rewards),
        rollout_count=g,
        think_closed_count=think_closed,
        has_reasoning_count=has_reasoning,
        format_valid_count=format_valid,
        label_valid_count=label_valid,
        exact_correct_count=exact_correct,
        kind_correct_count=kind_correct,
        kind_support_count=kind_support,
        truncated_count=truncated_cnt,
        completion_tokens_sum=comp_tokens,
        reasoning_chars_sum=reasoning_chars,
        unique_completions_sum=unique_completions,
        a1_rollouts=g if is_a1 else 0,
        a1_reward_sum=sum(rewards) if is_a1 else 0.0,
        a1_exact_count=exact_correct if is_a1 else 0,
        dbqa_rollouts=0 if is_a1 else g,
        dbqa_reward_sum=0.0 if is_a1 else sum(rewards),
        dbqa_exact_count=0 if is_a1 else exact_correct,
    )
