"""Unit tests for Event VLM thinking-mode GRPO rewards, dataset, math, and trainer."""

from __future__ import annotations

import contextlib
import dataclasses
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from src.tasks.event_vlm.db_qa.schema import AnswerSpec
from src.tasks.event_vlm.rl.config import GrpoConfig
from src.tasks.event_vlm.rl.dataset import (
    PromptItem,
    convert_non_thinking_prompt_to_thinking,
)
from src.tasks.event_vlm.rl.grpo import (
    GroupRollout,
    RolloutCandidate,
    accumulate_group_gradients,
    bind_rollout_item,
    compute_group_advantages,
    compute_grpo_token_loss,
    compute_k3_kl,
    precompute_group_ref_and_old_logprobs,
    score_rollout_candidates,
    summarize_zero_var_metrics,
)
from src.tasks.event_vlm.rl.rewards import (
    RewardTarget,
    score_completion,
    split_thinking_completion,
)
from src.tasks.event_vlm.rl.runner import build_round_schedule
from src.tasks.event_vlm.schema import ContactLabel

_CONFIG_PATH = Path("src/tasks/event_vlm/rl/m2-thinking-grpo.json")


def _tool_xml(status: str, kind: str, subtype: str) -> str:
    return (
        "<tool_call>\n"
        "<function=submit_contact>\n"
        f"<parameter=status>\n{status}\n</parameter>\n"
        f"<parameter=kind>\n{kind}\n</parameter>\n"
        f"<parameter=subtype>\n{subtype}\n</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )


def test_load_m2_thinking_grpo_config_and_validation() -> None:
    cfg = GrpoConfig.load(_CONFIG_PATH)
    assert cfg.model == "M2"
    assert cfg.enable_thinking is True
    assert cfg.dropout == 0.0
    assert cfg.group_size == 8
    assert cfg.kl_beta == pytest.approx(0.02)
    assert cfg.clip_low == pytest.approx(0.20)
    assert cfg.clip_high == pytest.approx(0.28)

    with pytest.raises(ValueError, match="dropout=0.0"):
        dataclasses.replace(cfg, dropout=0.05)
    with pytest.raises(ValueError, match="max_length"):
        dataclasses.replace(
            cfg, max_prompt_tokens=8000, max_new_tokens=512, max_length=8192
        )
    with pytest.raises(ValueError, match="group_size"):
        dataclasses.replace(cfg, group_size=1)


def test_split_thinking_completion_rules() -> None:
    ok, reasoning, answer = split_thinking_completion(
        "The player swings forehand at t=1.0s.</think>\n\n<tool_call></tool_call>",
        enable_thinking=True,
    )
    assert ok is True
    assert "forehand" in reasoning
    assert answer == "<tool_call></tool_call>"

    # Missing </think>
    assert split_thinking_completion("no closing tag", enable_thinking=True) == (
        False,
        "",
        "",
    )
    # Duplicate </think>
    assert split_thinking_completion("a</think>b</think>c", enable_thinking=True) == (
        False,
        "",
        "",
    )
    # Stray <think> inside completion
    assert split_thinking_completion("<think>a</think>b", enable_thinking=True) == (
        False,
        "",
        "",
    )
    # Non-thinking mode passes through
    assert split_thinking_completion("  raw answer  ", enable_thinking=False) == (
        True,
        "",
        "raw answer",
    )


def test_contact_a1_hierarchical_rewards_thinking_mode() -> None:
    gt = ContactLabel(status="resolved", kind="shot", subtype="groundstroke_forehand")
    target = RewardTarget(
        example_id="ex1",
        source_kind="web_a1",
        question_type="contact_classification",
        contact_label=gt,
    )
    reason = "At t=1.00s the ball strikes the racket on the player's forehand side."

    # 1. Truncated -> 0.0
    r_trunc = score_completion(
        f"{reason}</think>\n{_tool_xml('resolved', 'shot', 'groundstroke_forehand')}",
        target,
        enable_thinking=True,
        truncated=True,
    )
    assert r_trunc.reward == 0.0
    assert r_trunc.truncated is True

    # 2. Missing </think> -> 0.0
    r_no_think = score_completion(
        _tool_xml("resolved", "shot", "groundstroke_forehand"),
        target,
        enable_thinking=True,
        truncated=False,
    )
    assert r_no_think.reward == 0.0
    assert r_no_think.think_closed is False

    # 3. Closed think + invalid XML -> 0.02
    r_bad_xml = score_completion(
        f"{reason}</think>\nforehand groundstroke",
        target,
        enable_thinking=True,
        truncated=False,
    )
    assert r_bad_xml.reward == pytest.approx(0.02)
    assert r_bad_xml.think_closed is True
    assert r_bad_xml.format_valid is False

    # 4. Valid XML + invalid ContactLabel pair -> 0.05
    r_bad_lbl = score_completion(
        f"{reason}</think>\n{_tool_xml('resolved', 'bounce', 'groundstroke_forehand')}",
        target,
        enable_thinking=True,
        truncated=False,
    )
    assert r_bad_lbl.reward == pytest.approx(0.05)
    assert r_bad_lbl.format_valid is True
    assert r_bad_lbl.label_valid is False

    # 5. Valid ContactLabel, wrong status -> 0.15
    r_wrong_status = score_completion(
        f"{reason}</think>\n{_tool_xml('unresolved', 'null', 'null')}",
        target,
        enable_thinking=True,
        truncated=False,
    )
    assert r_wrong_status.reward == pytest.approx(0.15)
    assert r_wrong_status.label_valid is True
    assert r_wrong_status.kind_correct is False

    # 6. Valid resolved, wrong kind -> 0.25
    r_wrong_kind = score_completion(
        f"{reason}</think>\n{_tool_xml('resolved', 'bounce', 'bounce')}",
        target,
        enable_thinking=True,
        truncated=False,
    )
    assert r_wrong_kind.reward == pytest.approx(0.25)

    # 7. Valid resolved, right kind, wrong subtype -> 0.50
    r_right_kind = score_completion(
        f"{reason}</think>\n{_tool_xml('resolved', 'shot', 'groundstroke_backhand')}",
        target,
        enable_thinking=True,
        truncated=False,
    )
    assert r_right_kind.reward == pytest.approx(0.50)
    assert r_right_kind.kind_correct is True
    assert r_right_kind.exact_correct is False

    # 8. Exact match with reasoning -> 1.00
    r_exact = score_completion(
        f"{reason}</think>\n{_tool_xml('resolved', 'shot', 'groundstroke_forehand')}",
        target,
        enable_thinking=True,
        truncated=False,
    )
    assert r_exact.reward == pytest.approx(1.00)
    assert r_exact.exact_correct is True
    assert r_exact.has_reasoning is True

    # 9. Empty thinking shortcut -> 0.95 (strictly below 1.00, strictly above 0.50)
    r_empty = score_completion(
        f"\n</think>\n{_tool_xml('resolved', 'shot', 'groundstroke_forehand')}",
        target,
        enable_thinking=True,
        truncated=False,
    )
    assert r_empty.reward == pytest.approx(0.95)
    assert r_empty.has_reasoning is False
    assert r_exact.reward > r_empty.reward > r_right_kind.reward


def test_contact_a1_unresolved_and_db_qa_rewards() -> None:
    reason = "The video is ambiguous and no clear racket contact occurs here."
    unres_target = RewardTarget(
        example_id="ex_unres",
        source_kind="meiji_a1_multicam",
        question_type="contact_classification",
        contact_label=ContactLabel(status="unresolved"),
    )
    assert score_completion(
        f"{reason}</think>\n{_tool_xml('unresolved', 'null', 'null')}",
        unres_target,
        enable_thinking=True,
        truncated=False,
    ).reward == pytest.approx(1.0)
    assert score_completion(
        f"{reason}</think>\n{_tool_xml('no_event', 'null', 'null')}",
        unres_target,
        enable_thinking=True,
        truncated=False,
    ).reward == pytest.approx(0.40)

    # DB QA enum
    enum_target = RewardTarget(
        example_id="db1",
        source_kind="db_qa",
        question_type="bounce_within_fixed_window",
        db_qa_answer=AnswerSpec(
            answer_type="enum",
            value="inside_window",
            allowed_values=("inside_window", "after_window", "none"),
            answer_bucket="inside_window",
        ),
    )
    assert score_completion(
        f"{reason}</think>\ninside_window",
        enum_target,
        enable_thinking=True,
        truncated=False,
    ).reward == pytest.approx(1.0)
    assert score_completion(
        f"{reason}</think>\nafter_window",
        enum_target,
        enable_thinking=True,
        truncated=False,
    ).reward == pytest.approx(0.15)
    assert score_completion(
        f"{reason}</think>\ninvalid_token",
        enum_target,
        enable_thinking=True,
        truncated=False,
    ).reward == pytest.approx(0.02)

    # DB QA integer (dense off-by-1/off-by-2 shaping)
    int_target = RewardTarget(
        example_id="db2",
        source_kind="db_qa",
        question_type="rally_shot_count",
        db_qa_answer=AnswerSpec(answer_type="integer", value=4, answer_bucket="4"),
    )
    assert score_completion(
        f"{reason}</think>\n4", int_target, enable_thinking=True, truncated=False
    ).reward == pytest.approx(1.0)
    assert score_completion(
        f"{reason}</think>\n3", int_target, enable_thinking=True, truncated=False
    ).reward == pytest.approx(0.50)
    assert score_completion(
        f"{reason}</think>\n6", int_target, enable_thinking=True, truncated=False
    ).reward == pytest.approx(0.30)

    # DB QA seconds (smooth decay outside tolerance)
    sec_target = RewardTarget(
        example_id="db3",
        source_kind="db_qa",
        question_type="bounce_time_offset",
        db_qa_answer=AnswerSpec(
            answer_type="seconds",
            value=0.500,
            unit="s",
            tolerance=0.125,
            answer_bucket="0.5s",
        ),
    )
    r_in = score_completion(
        f"{reason}</think>\n0.550", sec_target, enable_thinking=True, truncated=False
    )
    r_near = score_completion(
        f"{reason}</think>\n0.800", sec_target, enable_thinking=True, truncated=False
    )
    r_far = score_completion(
        f"{reason}</think>\n3.500", sec_target, enable_thinking=True, truncated=False
    )
    assert r_in.reward == pytest.approx(1.0)
    assert 0.15 < r_near.reward < 0.65
    assert r_far.reward == pytest.approx(0.15)


def test_convert_non_thinking_prompt_to_thinking() -> None:
    non_think = (248045, 74455, 198, 248068, 271, 248069, 271)
    think = (248045, 74455, 198, 248068, 198)
    ids = torch.tensor([[10, 20, 30, *non_think]], dtype=torch.long)
    mask = torch.ones_like(ids)
    mm = torch.tensor([[0, 2, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.int32)

    new_ids, new_mask, new_mm = convert_non_thinking_prompt_to_thinking(
        ids, mask, mm, non_think_suffix=non_think, think_suffix=think, example_id="e0"
    )
    assert new_ids[0].tolist() == [10, 20, 30, *think]
    assert new_mask[0].tolist() == [1] * (3 + len(think))
    assert new_mm[0].tolist() == [0, 2, 0, 0, 0, 0, 0, 0]

    # Mismatched suffix must fail loudly (no silent fallback)
    bad_ids = torch.tensor([[10, 20, 30, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.long)
    with pytest.raises(ValueError, match="Unexpected non-thinking prompt suffix"):
        convert_non_thinking_prompt_to_thinking(
            bad_ids,
            mask,
            mm,
            non_think_suffix=non_think,
            think_suffix=think,
            example_id="e1",
        )


def test_group_advantages_k3_kl_and_clip_higher() -> None:
    # Zero variance group is skipped cleanly
    advs, mean, std, skipped = compute_group_advantages([0.5, 0.5, 0.5, 0.5])
    assert skipped is True
    assert advs == (0.0, 0.0, 0.0, 0.0)
    assert mean == pytest.approx(0.5)
    assert std == pytest.approx(0.0)

    # Non-zero variance group has zero mean
    advs2, mean2, std2, skipped2 = compute_group_advantages([0.0, 0.5, 1.0, 1.0])
    assert skipped2 is False
    assert sum(advs2) == pytest.approx(0.0, abs=1e-6)
    assert advs2[0] < 0 < advs2[2]
    assert mean2 == pytest.approx(0.625)
    assert std2 > 0.0

    # k3 KL is 0 when equal and >= 0 everywhere
    lp = torch.tensor([-1.0, -2.5, -0.3])
    assert torch.allclose(compute_k3_kl(lp, lp), torch.zeros_like(lp), atol=1e-6)
    lp_other = torch.tensor([-1.4, -2.0, -0.8])
    assert bool(torch.all(compute_k3_kl(lp, lp_other) >= 0.0))

    # Asymmetric Clip-Higher: ratio=1.25 is NOT clipped with clip_high=0.28, ratio=1.35 IS clipped
    logp_old = torch.tensor([-1.0, -1.0], dtype=torch.float32)
    logp_theta = (
        logp_old + torch.tensor([math.log(1.25), math.log(1.35)])
    ).requires_grad_(True)
    logp_ref = logp_old.clone()
    adv = torch.tensor([1.0, 1.0], dtype=torch.float32)
    loss, kl, clipped = compute_grpo_token_loss(
        logp_theta=logp_theta,
        logp_old=logp_old,
        logp_ref=logp_ref,
        advantages=adv,
        clip_low=0.20,
        clip_high=0.28,
        kl_beta=0.02,
    )
    assert clipped.tolist() == [False, True]
    assert bool(torch.all(kl >= 0.0))
    loss.sum().backward()
    assert logp_theta.grad is not None
    assert torch.all(torch.isfinite(logp_theta.grad))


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


def test_db_qa_eval_vllm_thinking_extraction() -> None:
    from src.tasks.event_vlm.db_qa.eval_vllm import (
        extract_contact_tool_answer,
        strip_thinking_prefix,
    )

    raw_plain = "Analyzing trajectory...</think>\n\ninside_window<|im_end|>"
    assert strip_thinking_prefix(raw_plain, enable_thinking=True) == "inside_window"
    assert strip_thinking_prefix("unclosed thought", enable_thinking=True) == ""

    raw_tool = f"Ball hits racket.</think>\n\n{_tool_xml('resolved', 'shot', 'smash')}<|im_end|>"
    assert (
        extract_contact_tool_answer(raw_tool, enable_thinking=True)
        == '{"status":"resolved","kind":"shot","subtype":"smash"}'
    )
    assert extract_contact_tool_answer("unclosed thought", enable_thinking=True) == ""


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

    # Zero-variance summary must report 0 active tokens and exact rollout stats
    zvar_scored = score_rollout_candidates(7, target, [raw[3]] * 4, cfg=cfg)
    assert zvar_scored.skipped_zero_var is True
    zm = summarize_zero_var_metrics(zvar_scored)
    assert zm.skipped_zero_var_groups == 1
    assert zm.active_tokens == 0
    assert zm.exact_correct_count == 4


def test_build_round_schedule_deterministic_and_exact() -> None:
    cfg = dataclasses.replace(
        GrpoConfig.load(_CONFIG_PATH),
        epochs=2,
        prompts_per_round=256,
        prompts_per_step=16,
        ppo_epochs=2,
    )
    sched = build_round_schedule(5047, cfg=cfg, smoke_examples=None)
    # 5047 -> 20 rounds per epoch (19*256 + 183) -> 40 rounds total
    assert len(sched) == 40
    assert sched[0].epoch == 1 and sched[0].step_start == 0
    assert sched[0].steps_in_round == 32
    assert sched[19].epoch == 1 and sched[19].is_epoch_end is True
    assert len(sched[19].prompt_indices) == 183
    assert sched[19].steps_in_round == 24  # ceil(183/16)=12 * 2
    assert sched[20].epoch == 2 and sched[20].step_start == 632
    assert sched[-1].is_last_round is True
    assert sched[-1].total_steps == 1264
    # Every prompt appears exactly once per epoch
    ep1_indices = [idx for r in sched[:20] for idx in r.prompt_indices]
    assert sorted(ep1_indices) == list(range(5047))


def test_pass_at_k_thinking_scoring_and_invalid_label_rejection() -> None:
    from src.tasks.event_vlm.evaluation.pass_at_k import score_pass_at_k_rows

    rows = [
        {
            "candidate_id": "c1",
            "source": "web_annotation",
            "gt_status": "resolved",
            "gt_kind": "shot",
            "gt_subtype": "groundstroke_forehand",
            "samples": [
                f"Clear forehand swing.</think>\n\n{_tool_xml('resolved', 'shot', 'groundstroke_forehand')}<|im_end|>",
                f"Hallucinated subtype.</think>\n\n{_tool_xml('resolved', 'shot', 'serve_headshake')}<|im_end|>",
                "Unclosed thought without closing tag",
                f"Wrong subtype.</think>\n\n{_tool_xml('resolved', 'shot', 'groundstroke_backhand')}",
            ],
        }
    ]
    summary = score_pass_at_k_rows(rows, ks=(1, 4), enable_thinking=True)
    overall = summary["overall"]
    assert overall["think_closed_rate"] == pytest.approx(0.75)
    # 1 of 4 is a parse error (unclosed think) and 1 of 4 is an invalid_label (hallucinated subtype)
    assert overall["parse_error_rate"] == pytest.approx(0.25)
    assert overall["invalid_labels"] == 1
    assert overall["kind"]["pass@1"] == pytest.approx(0.5)
    assert overall["subtype"]["pass@1"] == pytest.approx(0.25)
    assert overall["subtype"]["pass@4"] == pytest.approx(1.0)
