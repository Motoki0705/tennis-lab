from __future__ import annotations

import contextlib
import dataclasses
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor, nn

from src.tasks.event_vlm.rl.config import GrpoConfig
from src.tasks.event_vlm.rl.dataset import (
    PromptItem,
)
from src.tasks.event_vlm.rl.grpo import (
    GroupRollout,
    RolloutCandidate,
    accumulate_group_gradients,
    bind_rollout_item,
    compute_group_advantages,
    compute_k3_kl,
    precompute_group_ref_and_old_logprobs,
    score_rollout_candidates,
    summarize_zero_var_metrics,
)
from src.tasks.event_vlm.rl.rewards import (
    RewardTarget,
    score_completion,
)
from src.tasks.event_vlm.schema import ContactLabel
from tests.support.tasks.event_rl import (
    _CONFIG_PATH,
)
from tests.support.tasks.event_rl import round_files as round_files
from tests.support.tasks.event_vlm.rl_grpo_fixtures import _tool_xml


class _TinyVlmBackbone(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.proj = nn.Linear(hidden, hidden)
        self.lora = nn.Linear(hidden, hidden, bias=False)
        nn.init.normal_(self.lora.weight, std=0.05)
        self.adapter_disabled = False

    def forward(
        self,
        *,
        input_ids: Tensor,
        attention_mask: Tensor,
        mm_token_type_ids: Tensor,
        video_grid_thw: Tensor,
        mm_encoder_outputs: dict[str, Any],
        use_cache: bool = False,
    ) -> Any:
        del (
            attention_mask,
            mm_token_type_ids,
            video_grid_thw,
            mm_encoder_outputs,
            use_cache,
        )
        h = self.proj(self.embed(input_ids))
        if not self.adapter_disabled:
            h = h + self.lora(h)
        return SimpleNamespace(last_hidden_state=h)


class _TinyPeftVlm(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
        super().__init__()
        self.model = _TinyVlmBackbone(vocab, hidden)
        self.lm_head = nn.Linear(hidden, vocab)
        for p in self.parameters():
            p.requires_grad_(False)
        self.model.lora.weight.requires_grad_(True)

    @contextlib.contextmanager
    def disable_adapter(self) -> Any:
        prev = self.model.adapter_disabled
        self.model.adapter_disabled = True
        try:
            yield
        finally:
            self.model.adapter_disabled = prev


def test_accumulate_group_gradients_cpu_end_to_end() -> None:
    torch.manual_seed(0)
    model = _TinyPeftVlm()
    cfg = dataclasses.replace(
        GrpoConfig.load(_CONFIG_PATH),
        group_size=4,
        ref_mini_batch_size=4,
        log_mini_batch_size=2,
        kl_beta=0.02,
    )
    target = RewardTarget(
        example_id="mock-0",
        source_kind="web_a1",
        question_type="contact_classification",
        contact_label=ContactLabel(status="resolved", kind="shot", subtype="smash"),
    )
    item = PromptItem(
        index=0,
        example_id="mock-0",
        input_ids=torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
        attention_mask=torch.ones((1, 4), dtype=torch.long),
        mm_token_type_ids=torch.zeros((1, 4), dtype=torch.int32),
        pixel_values_videos=torch.zeros((1, 4), dtype=torch.float32),
        video_grid_thw=torch.tensor([[1, 2, 2]], dtype=torch.long),
        target=target,
    )
    video_out = SimpleNamespace(pooler_output=(torch.zeros((1, 16)),))

    # Build 4 candidates with non-zero reward variance
    rewards = [0.05, 0.25, 0.50, 1.00]
    advs, mean, std, skipped = compute_group_advantages(rewards)
    cands = tuple(
        RolloutCandidate(
            completion_ids=torch.tensor([5 + i, 6 + i, 7], dtype=torch.long),
            completion_text=f"cand-{i}",
            truncated=False,
            breakdown=score_completion(
                "This reasoning explains the smash clearly.</think>\n"
                + _tool_xml(
                    "resolved",
                    "shot" if r >= 0.5 else "bounce",
                    "smash"
                    if r == 1.0
                    else ("volley_center" if r >= 0.5 else "bounce"),
                ),
                target,
                enable_thinking=True,
                truncated=False,
            ),
        )
        for i, r in enumerate(rewards)
    )
    rollout = GroupRollout(
        item=item,
        candidates=cands,
        advantages=advs,
        reward_mean=mean,
        reward_std=std,
        skipped_zero_var=skipped,
    )

    model.zero_grad()
    metrics = accumulate_group_gradients(
        model,
        rollout,
        video_out,
        item.video_grid_thw,
        cfg=cfg,
        pad_token_id=0,
        device=torch.device("cpu"),
    )
    assert metrics.active_groups == 1
    assert metrics.active_tokens == 12
    assert metrics.kl_sum >= 0.0
    assert model.model.lora.weight.grad is not None
    assert float(model.model.lora.weight.grad.abs().sum().item()) > 0.0
    # Frozen weights must stay untouched
    assert model.lm_head.weight.grad is None


def test_precomputed_logprobs_and_zero_adv_skip_match_direct_path() -> None:
    torch.manual_seed(42)
    model = _TinyPeftVlm()
    cfg = dataclasses.replace(
        GrpoConfig.load(_CONFIG_PATH),
        group_size=4,
        ref_mini_batch_size=4,
        log_mini_batch_size=2,
        kl_beta=0.02,
    )
    target = RewardTarget(
        example_id="mock-precomp",
        source_kind="web_a1",
        question_type="contact_classification",
        contact_label=ContactLabel(status="resolved", kind="shot", subtype="smash"),
    )
    item = PromptItem(
        index=7,
        example_id="mock-precomp",
        input_ids=torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
        attention_mask=torch.ones((1, 4), dtype=torch.long),
        mm_token_type_ids=torch.zeros((1, 4), dtype=torch.int32),
        pixel_values_videos=torch.zeros((1, 4), dtype=torch.float32),
        video_grid_thw=torch.tensor([[1, 2, 2]], dtype=torch.long),
        target=target,
    )
    video_out = SimpleNamespace(pooler_output=(torch.zeros((1, 16)),))

    # Build 4 completions where reward = [0.0, 0.5, 0.5, 1.0]:
    # mean=0.5 so candidates 1 and 2 have exact advantage=0.0 and MUST be skipped!
    reason = "Player hits an overhead smash cleanly across the net."
    raw = [
        {"token_ids": [5, 6, 7], "text": "truncated", "truncated": True},
        {
            "token_ids": [8, 9, 10, 11],
            "text": f"{reason}</think>\n{_tool_xml('resolved', 'shot', 'volley_center')}",
            "truncated": False,
        },
        {
            "token_ids": [12, 13, 14, 15],
            "text": f"{reason}</think>\n{_tool_xml('resolved', 'shot', 'volley_center')}",
            "truncated": False,
        },
        {
            "token_ids": [16, 17, 18],
            "text": f"{reason}</think>\n{_tool_xml('resolved', 'shot', 'smash')}",
            "truncated": False,
        },
    ]
    scored = score_rollout_candidates(7, target, raw, cfg=cfg)
    assert scored.skipped_zero_var is False
    assert abs(scored.advantages[1]) < 1e-6
    assert abs(scored.advantages[2]) < 1e-6
    rollout = bind_rollout_item(scored, item)

    logp_ref, logp_old = precompute_group_ref_and_old_logprobs(
        model,
        rollout,
        video_out,
        item.video_grid_thw,
        cfg=cfg,
        pad_token_id=0,
        device=torch.device("cpu"),
        policy_equals_ref=False,
    )
    assert logp_ref[0] is not None and logp_ref[3] is not None
    assert logp_ref[1] is None and logp_ref[2] is None

    # Compare gradients between precomputed path and direct path on PPO epoch 1
    model.zero_grad()
    m_pre = accumulate_group_gradients(
        model,
        rollout,
        video_out,
        item.video_grid_thw,
        cfg=cfg,
        pad_token_id=0,
        device=torch.device("cpu"),
        precomputed_logp_ref=logp_ref,
        precomputed_logp_old=logp_old,
    )
    assert model.model.lora.weight.grad is not None
    grad_pre = model.model.lora.weight.grad.clone()

    model.zero_grad()
    m_dir = accumulate_group_gradients(
        model,
        rollout,
        video_out,
        item.video_grid_thw,
        cfg=cfg,
        pad_token_id=0,
        device=torch.device("cpu"),
    )
    assert model.model.lora.weight.grad is not None
    grad_dir = model.model.lora.weight.grad.clone()

    # Only the 2 active candidates (3 + 3 = 6 tokens) should contribute
    assert m_pre.active_tokens == 6
    assert m_dir.active_tokens == 6
    assert torch.allclose(grad_pre, grad_dir, atol=1e-5)

    # A memory-only split leaves both log-probabilities and the raw summed
    # gradient equal within floating-point tolerance.
    split_cfg = dataclasses.replace(cfg, ref_mini_batch_size=1, log_mini_batch_size=1)
    split_ref, split_old = precompute_group_ref_and_old_logprobs(
        model,
        rollout,
        video_out,
        item.video_grid_thw,
        cfg=split_cfg,
        pad_token_id=0,
        device=torch.device("cpu"),
    )
    for cand in (0, 3):
        for original, split in (
            (logp_ref[cand], split_ref[cand]),
            (logp_old[cand], split_old[cand]),
        ):
            assert original is not None and split is not None
            torch.testing.assert_close(split, original)
    model.zero_grad()
    split_metrics = accumulate_group_gradients(
        model,
        rollout,
        video_out,
        item.video_grid_thw,
        cfg=split_cfg,
        pad_token_id=0,
        device=torch.device("cpu"),
        precomputed_logp_ref=split_ref,
        precomputed_logp_old=split_old,
    )
    assert split_metrics.active_tokens == m_pre.active_tokens
    torch.testing.assert_close(
        model.model.lora.weight.grad, grad_pre, atol=1e-5, rtol=1e-5
    )

    # Zero-variance summary must report 0 active tokens and exact rollout stats
    zvar_scored = score_rollout_candidates(7, target, [raw[3]] * 4, cfg=cfg)
    assert zvar_scored.skipped_zero_var is True
    zm = summarize_zero_var_metrics(zvar_scored)
    assert zm.skipped_zero_var_groups == 1
    assert zm.active_tokens == 0
    assert zm.exact_correct_count == 4

    frozen = model.model.lora.weight.detach().clone()
    with torch.no_grad():
        model.model.lora.weight.add_(0.25)
    current = model.model.lora.weight.detach().clone()

    @contextlib.contextmanager
    def use_frozen_weights() -> Any:
        with torch.no_grad():
            model.model.lora.weight.copy_(frozen)
        try:
            yield
        finally:
            with torch.no_grad():
                model.model.lora.weight.copy_(current)

    for reset_policy, scope in (
        (False, use_frozen_weights),
        (True, contextlib.nullcontext),
    ):
        reference, old = precompute_group_ref_and_old_logprobs(
            model,
            rollout,
            video_out,
            item.video_grid_thw,
            cfg=cfg,
            pad_token_id=0,
            device=torch.device("cpu"),
            policy_equals_ref=reset_policy,
            reference_context=scope,
        )
        assert (
            reference[0] is not None and old[0] is not None and logp_old[0] is not None
        )
        torch.testing.assert_close(model.model.lora.weight, current)
        if reset_policy:
            torch.testing.assert_close(
                compute_k3_kl(old[0], reference[0]), torch.zeros(3)
            )
        else:
            torch.testing.assert_close(reference[0], logp_old[0])
            assert not torch.allclose(reference[0], old[0])
