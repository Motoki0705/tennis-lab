"""Unit tests for Event VLM thinking-mode GRPO rewards, dataset, math, and trainer."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from src.tasks.event_vlm.db_qa import sha256_file_stream
from src.tasks.event_vlm.db_qa.bundle import pack_db_qa_media_bundle
from src.tasks.event_vlm.db_qa.schema import AnswerSpec
from src.tasks.event_vlm.evaluation import __main__ as eval_cli
from src.tasks.event_vlm.rl import __main__ as rl_cli
from src.tasks.event_vlm.rl import grpo, rollout_vllm, runner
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
from src.tasks.event_vlm.rl.model import resolve_base_model_path
from src.tasks.event_vlm.rl.reference import (
    REFERENCE_DIR,
    REFERENCE_NAME,
    REFERENCE_STATE,
    initial_reference,
)
from src.tasks.event_vlm.rl.rewards import (
    RewardTarget,
    score_completion,
    split_thinking_completion,
)
from src.tasks.event_vlm.rl.rollout_generation import RolloutSampling
from src.tasks.event_vlm.rl.round_metrics import ROUND_METRICS, summarize_rollouts
from src.tasks.event_vlm.rl.runner import build_round_schedule
from src.tasks.event_vlm.rl_readiness.profile import get_generation_profile
from src.tasks.event_vlm.rl_readiness.records import GENERATION_PROFILE_V2
from src.tasks.event_vlm.schema import ContactLabel, FrameClock
from src.tasks.event_vlm.sft import V4_VERSION
from src.tasks.event_vlm.sft.adapters import ChatTokens, EncodedChat, ModelAdapter
from src.tasks.event_vlm.sft.chat import Chat, Example, make_example
from src.tasks.event_vlm.sft.training import bundle as a1_bundle
from src.tasks.event_vlm.sft.training.checkpoint import ADAPTER_WEIGHTS, STATE
from src.tasks.event_vlm.sft.training.mixed import prepare_mixed_inputs
from src.tasks.event_vlm.vlm_inputs import MODEL_SPECS
from src.utils.artifact_store.rclone import ArtifactStoreError, RcloneArtifactStore
from src.utils.io import read_jsonl, write_json_atomic, write_jsonl
from tests.unit.tasks.event_vlm.test_mixed_sft import (
    _make_db_qa_record,
    _model_snapshot,
    _write_a1_release,
    _write_color_mp4,
    _write_qa_records,
)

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
    assert cfg.reference_reset_kl_threshold is None
    assert GrpoConfig.from_mapping(cfg.to_dict()) == cfg
    assert (
        GrpoConfig.from_mapping({**cfg.to_dict(), "reference_reset_kl_threshold": None})
        == cfg
    )

    with pytest.raises(ValueError, match="dropout=0.0"):
        dataclasses.replace(cfg, dropout=0.05)
    with pytest.raises(ValueError, match="max_length"):
        dataclasses.replace(
            cfg, max_prompt_tokens=8000, max_new_tokens=512, max_length=8192
        )
    with pytest.raises(ValueError, match="group_size"):
        dataclasses.replace(cfg, group_size=1)


def test_5120_config_keeps_the_4018_training_schedule() -> None:
    baseline = GrpoConfig.load(_CONFIG_PATH)
    cfg = GrpoConfig.load(_CONFIG_PATH.with_name("m2-thinking-grpo-5120.json"))
    assert cfg == dataclasses.replace(
        baseline,
        max_new_tokens=5120,
        max_length=11920,
        ref_mini_batch_size=4,
        log_mini_batch_size=2,
        reference_reset_kl_threshold=9,
    )
    assert cfg.max_prompt_tokens == 6800
    schedule = build_round_schedule(5047, cfg=cfg, smoke_examples=None)
    assert schedule == build_round_schedule(5047, cfg=baseline, smoke_examples=None)
    assert schedule[19].is_epoch_end and schedule[20].step_start == 632
    assert schedule[19].total_steps == 1264
    readiness = get_generation_profile(GENERATION_PROFILE_V2)
    assert readiness.max_length == cfg.max_length == 11920
    assert readiness.sampling == RolloutSampling.from_config(cfg)
    assert readiness.sampling.max_tokens == cfg.max_new_tokens == 5120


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


@pytest.mark.parametrize("threshold", [0.0, float("nan"), float("inf")])
def test_reference_reset_threshold_requires_a_positive_finite_value(
    threshold: float,
) -> None:
    cfg = GrpoConfig.load(_CONFIG_PATH)
    assert "reference_reset_kl_threshold" not in cfg.to_dict()
    with pytest.raises(ValueError, match="reference_reset_kl_threshold"):
        dataclasses.replace(cfg, reference_reset_kl_threshold=threshold)


def test_round_rollout_metrics_count_completions_and_group_outcomes_once() -> None:
    cfg = dataclasses.replace(
        GrpoConfig.load(_CONFIG_PATH),
        group_size=2,
        ref_mini_batch_size=2,
        log_mini_batch_size=2,
    )
    target = RewardTarget(
        example_id="round",
        source_kind="web_a1",
        question_type="contact_classification",
        contact_label=ContactLabel(status="resolved", kind="shot", subtype="smash"),
    )
    reason = "Player hits an overhead smash cleanly across the net.</think>"
    correct = reason + _tool_xml("resolved", "shot", "smash")
    partial = reason + _tool_xml("resolved", "shot", "volley_center")
    completions = [
        [(correct, 4, False), (correct, 8, False)],
        [(reason, 12, True), ("unfinished", 20, True)],
        [(partial, 7, False), (partial, 9, False)],
        [(correct, 3, False), ("unfinished", 10, False)],
    ]
    groups = [
        score_rollout_candidates(
            index,
            target,
            [
                {"text": answer, "token_ids": [1] * length, "truncated": truncated}
                for answer, length, truncated in group
            ],
            cfg=cfg,
        )
        for index, group in enumerate(completions)
    ]
    metrics = summarize_rollouts(groups, enable_thinking=True)
    assert metrics["completions"] == 8
    assert metrics["reward_mean"] == 0.5
    assert metrics["zero_variance_rate"] == 0.75
    assert metrics["zero_variance"] == {
        "all_correct": 1,
        "all_incorrect": 1,
        "constant_partial": 1,
    }
    assert metrics["truncated_rate"] == 2 / 8
    assert metrics["think_closed_rate"] == 5 / 8
    assert metrics["thinking_end_tag_rate"] == 6 / 8
    assert metrics["avg_completion_tokens"] == 73 / 8
    assert metrics["completion_tokens"] == {
        "min": 3,
        "p50": 8,
        "p90": 20,
        "p95": 20,
        "p99": 20,
        "max": 20,
    }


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


@pytest.mark.parametrize(
    "completion",
    (
        "<think>観察</think>inside_window",
        "観察</think>再考</think>inside_window",
        "inside_window",
    ),
)
def test_malformed_db_qa_thinking_completion_never_scores(completion: str) -> None:
    from src.tasks.event_vlm.db_qa.eval_vllm import strip_thinking_prefix
    from src.tasks.event_vlm.db_qa.scoring import score_answer

    answer = AnswerSpec(
        answer_type="enum", value="inside_window", answer_bucket="inside_window"
    )
    valid_prediction = strip_thinking_prefix(
        "観察</think>inside_window", enable_thinking=True
    )
    assert score_answer(answer, valid_prediction)[:2] == (True, False)
    prediction = strip_thinking_prefix(completion, enable_thinking=True)
    assert prediction == ""
    assert score_answer(answer, prediction)[:2] == (False, True)


@pytest.mark.parametrize("command", ["pass-at-k", "token-entropy"])
def test_evaluation_cli_rejects_removed_readiness_commands(
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    with pytest.raises(SystemExit) as error:
        eval_cli.main([command])
    assert error.value.code == 2
    assert f"invalid choice: {command!r}" in capsys.readouterr().err


def _write_mixed_a1_release(root: Path) -> str:
    release, _ = _write_a1_release(root, "train")
    examples = release / "train" / "examples.jsonl"
    web = Example.model_validate_json(examples.read_bytes())
    camera_ids = ("cam0", "cam1", "cam2", "cam3")
    clock = FrameClock(first_pts=0, pts_step=1024, time_base=(1, 10240))
    views = []
    for i, camera_id in enumerate(camera_ids):
        video = root / V4_VERSION / f"{camera_id}.mp4"
        _write_color_mp4(video, [(40 * i, 50, 100)] * 21)
        asset = {"path": video.name, "sha256": sha256_file_stream(video)}
        views.append(
            {
                "camera_id": camera_id,
                "source": asset,
                "video": asset,
                "size": (16, 16),
                "source_clock": clock,
                "window_clock": clock,
            }
        )
    common = {"candidate_id": "meiji/train/b", "clip_id": "meiji/train"}
    candidate = type(web.candidate).model_validate(
        {
            **web.candidate.model_dump(),
            **common,
            "source": "oracle_gt",
            "camera_views": tuple(
                {
                    "camera_id": camera_id,
                    "pts": clock.pts(10),
                    "time_base": clock.time_base,
                }
                for camera_id in camera_ids
            ),
        }
    )
    window = type(web.window).model_validate(
        {**web.window.model_dump(), **common, "camera_views": tuple(views)}
    )
    meiji = make_example(candidate, window)
    write_jsonl(examples, [row.model_dump(mode="json") for row in (web, meiji)])
    manifest_path = release / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["partitions"]["train"]["examples"]["sha256"] = sha256_file_stream(examples)
    write_json_atomic(manifest_path, manifest)
    manifest_sha256: str = sha256_file_stream(manifest_path)
    return manifest_sha256


class _CpuMixedAdapter:
    @staticmethod
    def batch() -> dict[str, Tensor]:
        return {
            "pixel_values_videos": torch.zeros((4, 8)),
            "video_grid_thw": torch.tensor([[1, 2, 2]]),
            "input_ids": torch.tensor([[1, 2, 3, 4]]),
            "labels": torch.tensor([[-100, -100, 3, 4]]),
            "attention_mask": torch.ones((1, 4), dtype=torch.long),
            "mm_token_type_ids": torch.zeros((1, 4), dtype=torch.long),
        }

    inputs = SimpleNamespace(
        context_length=32768,
        spec=MODEL_SPECS["M2"],
        tokenizer=SimpleNamespace(pad_token_id=0, encode=lambda *args, **kwargs: [1]),
        processor=SimpleNamespace(chat_template="fixture chat template"),
        count_tokens=lambda batch: SimpleNamespace(
            total_tokens=4, image_tokens=0, video_tokens=1, visual_tokens=1
        ),
        encode_chat=lambda *args, **kwargs: _CpuMixedAdapter.batch(),
    )

    def encode(self, chat: Chat, *args: Any, **kwargs: Any) -> EncodedChat:
        return EncodedChat(
            chat.plan.window.candidate_id,
            self.inputs.spec.revision,
            self.inputs.context_length,
            self.batch(),
            ChatTokens(4, 0, 1, 1, 2),
        )


def _install_cpu_round_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    from transformers import AutoTokenizer

    class CpuLlm:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def chat(
            self, messages: list[Any], *, sampling_params: Any, **kwargs: Any
        ) -> list[Any]:
            completion = SimpleNamespace(
                text="観察した軌道とプレーヤーの位置を比較。</think>inside_window",
                token_ids=[1, 2],
                finish_reason="stop",
            )
            return [
                SimpleNamespace(outputs=[completion] * sampling_params.n)
                for _ in messages
            ]

    modules: dict[str, dict[str, Any]] = {
        "vllm": {"LLM": CpuLlm, "SamplingParams": SimpleNamespace},
        "vllm.lora.request": {"LoRARequest": lambda *args: args},
        "vllm.multimodal.video": {
            "VIDEO_LOADER_REGISTRY": SimpleNamespace(
                register=lambda name: lambda loader: loader
            )
        },
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)

    class CpuAdapterModel(nn.Linear):
        def save_pretrained(self, path: Path, **kwargs: Any) -> None:
            write_json_atomic(path / "adapter_config.json", {"r": 1})
            (path / Path(ADAPTER_WEIGHTS).name).write_bytes(b"CPU fixture weights")

    def load_model(
        *, cfg: GrpoConfig, cache_dir: Path, base_checkpoint: Path | None, **kwargs: Any
    ) -> Any:
        _, init = resolve_base_model_path(
            model=cfg.model, cache_dir=cache_dir, base_checkpoint=base_checkpoint
        )
        return CpuAdapterModel(1, 1), ["cpu"], init

    monkeypatch.setattr(
        AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: _CpuMixedAdapter.inputs.tokenizer,
    )
    monkeypatch.setattr(runner, "load_rl_model", load_model)
    monkeypatch.setattr(runner, "linear_kernel_bindings", lambda **kwargs: {})
    monkeypatch.setattr(runner, "version", lambda name: "fixture")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "CPU fixture")
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 0)


@dataclasses.dataclass(frozen=True)
class _RoundFiles:
    root: Path
    config: Path
    cache: Path
    base: Path
    a1_sha: str
    prepared: Path
    qa_jsonl: Path
    raw: Path
    bundle: Path

    @property
    def prepared_manifest(self) -> Path:
        return self.prepared / "tool_call" / "manifest.json"

    def common_args(self) -> list[str]:
        return [
            "--config",
            str(self.config),
            "--cache",
            str(self.cache),
            "--inputs",
            str(self.root),
            "--manifest-sha256",
            self.a1_sha,
            "--prepared-inputs",
            str(self.prepared),
            "--prepared-sha256",
            sha256_file_stream(self.prepared_manifest),
            "--db-qa-jsonl",
            str(self.qa_jsonl),
        ]

    def plan(
        self, run: Path, *, base: Path | None = None, bundle: Path | None = None
    ) -> dict[str, Any]:
        bundle = self.bundle if bundle is None else bundle
        rl_cli.main(
            [
                "plan-round",
                *self.common_args(),
                "--output",
                str(run),
                "--db-qa-bundle-sha256",
                sha256_file_stream(bundle / "manifest.json"),
                *(["--base-checkpoint", str(base)] if base is not None else []),
            ]
        )
        plan: dict[str, Any] = json.loads((run / "current_round.json").read_bytes())
        return plan

    def rollout(
        self, plan: dict[str, Any], *extra: str, bundle: Path | None = None
    ) -> None:
        bundle = self.bundle if bundle is None else bundle
        rl_cli.main(
            [
                "rollout-vllm",
                *self.common_args(),
                "--db-qa-bundle",
                str(bundle),
                "--db-qa-bundle-sha256",
                sha256_file_stream(bundle / "manifest.json"),
                "--plan",
                plan["plan_file"],
                "--output",
                plan["round_dir"],
                *extra,
            ]
        )

    def train(
        self,
        run: Path,
        plan: dict[str, Any],
        *extra: str,
        base: Path | None = None,
        commit: str = "c" * 40,
    ) -> None:
        rl_cli.main(
            [
                "train-round",
                *self.common_args(),
                "--output",
                str(run),
                "--plan-file",
                plan["plan_file"],
                "--rollouts",
                plan["rollouts_file"],
                "--commit",
                commit,
                *(["--base-checkpoint", str(base)] if base is not None else []),
                *extra,
            ]
        )


@pytest.fixture
def round_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _RoundFiles:
    a1_sha = _write_mixed_a1_release(tmp_path)
    monkeypatch.setattr(a1_bundle, "TRAIN_COUNT", 2)
    monkeypatch.setattr(
        ModelAdapter, "load", lambda *args, **kwargs: _CpuMixedAdapter()
    )
    _install_cpu_round_backends(monkeypatch)
    raw = tmp_path / "raw"
    for index in range(2):
        _write_color_mp4(raw / f"cam{index}.mp4", [(40, 70 * index, 120)] * 21)
    qa = _make_db_qa_record(cameras=2)
    qa = qa.model_copy(
        update={
            "question": "Was the contact inside the window?",
            "answer": AnswerSpec(
                answer_type="enum", value="inside_window", answer_bucket="inside_window"
            ),
        }
    )
    qa_jsonl = tmp_path / "qa.jsonl"
    _write_qa_records(qa_jsonl, [qa])
    bundle = tmp_path / "bundle"
    pack_db_qa_media_bundle([qa], raw, bundle)

    cache = tmp_path / "hf"
    snapshot = _model_snapshot(cache)
    (snapshot / "model.safetensors").write_bytes(b"base fixture")
    base = tmp_path / "merged"
    write_json_atomic(base / "config.json", {"model_type": "qwen3_5"})
    (base / "model.safetensors").write_bytes(b"merged fixture")
    spec = MODEL_SPECS["M2"]
    write_json_atomic(
        base / "merged_checkpoint.json",
        {
            "schema_version": 1,
            "base_model": spec.repo_id,
            "base_revision": spec.revision,
            "checkpoint_sha256": "a" * 64,
        },
    )
    config = tmp_path / "grpo.json"
    write_json_atomic(
        config,
        dataclasses.asdict(
            dataclasses.replace(
                GrpoConfig.load(_CONFIG_PATH),
                group_size=2,
                ref_mini_batch_size=2,
                log_mini_batch_size=2,
            )
        ),
    )
    prepared = tmp_path / "prepared"
    prepare_mixed_inputs(
        a1_data_root=tmp_path,
        a1_manifest_sha256=a1_sha,
        db_qa_balanced_jsonl=qa_jsonl,
        db_qa_bundle_dir=bundle,
        db_qa_bundle_sha256=sha256_file_stream(bundle / "manifest.json"),
        cache=cache,
        output=prepared,
    )
    return _RoundFiles(
        tmp_path, config, cache, base, a1_sha, prepared, qa_jsonl, raw, bundle
    )


def test_direct_train_cli_rejects_more_than_one_ppo_epoch(
    round_files: _RoundFiles,
) -> None:
    output = round_files.root / "direct-run"
    with pytest.raises(
        ValueError, match="train requires ppo_epochs=1.*plan-round.*train-round"
    ):
        rl_cli.main(
            [
                "train",
                *round_files.common_args(),
                "--output",
                str(output),
                "--commit",
                "c" * 40,
            ]
        )
    assert not output.exists()


def test_rollout_cli_requires_v2_records_and_explicit_legacy_repack(
    round_files: _RoundFiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = round_files.root / "legacy-run"
    qa = _make_db_qa_record(cameras=2)
    other_bundle = round_files.root / "different-records-v2"
    pack_db_qa_media_bundle([qa], round_files.raw, other_bundle)
    different_encoding = round_files.root / "different-encoding-v2"
    original_record = type(qa).model_validate_json(round_files.qa_jsonl.read_bytes())
    pack_db_qa_media_bundle(
        [original_record], round_files.raw, different_encoding, jpeg_quality=85
    )

    flag = "--allow-repacked-v2-bundle"
    plan = round_files.plan(run, bundle=different_encoding)
    with pytest.raises(ValueError, match="bundle SHA mismatch"):
        round_files.rollout(plan, flag, bundle=different_encoding)

    v1 = round_files.root / "bundle-v1"
    write_json_atomic(
        v1 / "manifest.json", {"schema_version": "event_vlm.db_qa_media_bundle.v1"}
    )
    prepared = json.loads(round_files.prepared_manifest.read_bytes())
    prepared["db_qa_bundle_sha256"] = sha256_file_stream(v1 / "manifest.json")
    del prepared["db_qa_bundle_schema_version"]
    for field in ("meiji_camera_seed", "meiji_min_cameras", "meiji_max_cameras"):
        del prepared[field]
    for row in prepared["metadata"]:
        del row["cameras"]
    write_json_atomic(round_files.prepared_manifest, prepared)
    monkeypatch.setattr(
        rollout_vllm,
        "_LEGACY_3696_PREPARED_SHA256",
        sha256_file_stream(round_files.prepared_manifest),
    )

    plan = round_files.plan(run, bundle=v1)
    with pytest.raises(ValueError, match="missing the v2 record contract"):
        round_files.rollout(plan, flag, bundle=v1)
    plan = round_files.plan(run, bundle=other_bundle)
    with pytest.raises(ValueError, match="bundle record SHA-256 mismatch"):
        round_files.rollout(plan, flag, bundle=other_bundle)
    plan = round_files.plan(run)
    with pytest.raises(ValueError, match="bundle SHA mismatch"):
        round_files.rollout(plan)
    round_files.rollout(plan, flag)
    manifest = json.loads(Path(plan["rollouts_manifest_file"]).read_bytes())
    assert manifest["db_qa_bundle_sha256"] == sha256_file_stream(
        round_files.bundle / "manifest.json"
    )
    assert manifest["db_qa_jsonl_sha256"] == sha256_file_stream(round_files.qa_jsonl)
    round_files.qa_jsonl.write_bytes(round_files.qa_jsonl.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch at .*qa.jsonl"):
        round_files.rollout(plan, flag)


def test_chunked_round_cli_binds_policy_plan_and_ordered_cameras(
    round_files: _RoundFiles,
) -> None:
    config = GrpoConfig.load(round_files.config)
    write_json_atomic(
        round_files.config,
        dataclasses.asdict(
            dataclasses.replace(config, max_length=11920, max_new_tokens=5120)
        ),
    )
    run_a, run_b = (round_files.root / name for name in ("run-a", "run-b"))
    plan_a = round_files.plan(run_a, base=round_files.base)
    plan_b = round_files.plan(run_b)
    with pytest.raises(ValueError, match="Round plan base_checkpoint mismatch"):
        round_files.rollout(plan_b, "--base-checkpoint", str(round_files.base))
    with pytest.raises(ValueError, match="Round plan round_index mismatch"):
        round_files.rollout(plan_a, "--round-index", "1")
    with pytest.raises(ValueError, match="Round plan camera_seed mismatch"):
        round_files.rollout(plan_a, "--camera-seed", "12")

    round_files.rollout(plan_b)
    round_files.train(run_b, plan_b)
    round_files.rollout(plan_a)
    manifest_path = Path(plan_a["rollouts_manifest_file"])
    rollouts_path = Path(plan_a["rollouts_file"])
    original_manifest, original_rollouts = (
        manifest_path.read_bytes(),
        rollouts_path.read_bytes(),
    )
    manifest = json.loads(original_manifest)
    assert manifest["plan_sha256"] == sha256_file_stream(Path(plan_a["plan_file"]))
    assert manifest["rollouts_jsonl_sha256"] == sha256_file_stream(rollouts_path)
    assert {row["source_kind"]: row["camera_ids"] for row in manifest["prompts"]} == {
        "web_a1": ["cam0"],
        "meiji_a1_multicam": ["cam1", "cam0"],
        "db_qa": ["cam0", "cam1"],
    }

    manifest_path.write_bytes(Path(plan_b["rollouts_manifest_file"]).read_bytes())
    rollouts_path.write_bytes(Path(plan_b["rollouts_file"]).read_bytes())
    with pytest.raises(ValueError, match="Rollout manifest plan_sha256 mismatch"):
        round_files.train(run_a, plan_a, base=round_files.base)
    wrong_run = json.loads(manifest_path.read_bytes())
    wrong_run["plan_sha256"] = manifest["plan_sha256"]
    write_json_atomic(manifest_path, wrong_run)
    with pytest.raises(ValueError, match="Rollout manifest base_checkpoint mismatch"):
        round_files.train(run_a, plan_a, base=round_files.base)

    manifest_path.write_bytes(original_manifest)
    rows = [json.loads(line) for line in original_rollouts.splitlines()]
    meiji = next(row for row in rows if row["source_kind"] == "meiji_a1_multicam")
    meiji["camera_ids"] = ["cam2", "cam3"]
    assert meiji["layout"] == "separate"
    write_jsonl(rollouts_path, rows)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        round_files.train(run_a, plan_a, base=round_files.base)
    manifest["rollouts_jsonl_sha256"] = sha256_file_stream(rollouts_path)
    manifest["prompts"][rows.index(meiji)]["camera_ids"] = meiji["camera_ids"]
    write_json_atomic(manifest_path, manifest)
    with pytest.raises(
        ValueError, match="Rollout for meiji/train/b camera_ids mismatch"
    ):
        round_files.train(run_a, plan_a, base=round_files.base)

    manifest_path.write_bytes(original_manifest)
    rollouts_path.write_bytes(original_rollouts)
    base_weights = round_files.base / "model.safetensors"
    original_base = base_weights.read_bytes()
    base_weights.write_bytes(b"replaced base weights")
    with pytest.raises(ValueError, match="Round plan base_model_files_sha256 mismatch"):
        round_files.train(run_a, plan_a, base=round_files.base)
    base_weights.write_bytes(original_base)
    round_files.train(run_a, plan_a, base=round_files.base)
    next_plan = round_files.plan(run_a, base=round_files.base)
    assert next_plan["round_index"] == 1
    other_adapter = run_b / "checkpoints" / "epoch-01" / "adapter"
    with pytest.raises(ValueError, match="Round plan adapter_dir mismatch"):
        round_files.rollout(next_plan, "--adapter", str(other_adapter))
    round_files.rollout(next_plan)
    next_manifest_path = Path(next_plan["rollouts_manifest_file"])
    next_manifest = next_manifest_path.read_bytes()
    write_json_atomic(
        next_manifest_path,
        {**json.loads(next_manifest), "adapter_dir": str(other_adapter)},
    )
    with pytest.raises(ValueError, match="Rollout manifest adapter_dir mismatch"):
        round_files.train(run_a, next_plan, base=round_files.base)
    next_manifest_path.write_bytes(next_manifest)
    adapter_weights = Path(next_plan["resume_checkpoint"]) / ADAPTER_WEIGHTS
    original_weights = adapter_weights.read_bytes()
    adapter_weights.write_bytes(b"replaced adapter weights")
    with pytest.raises(ValueError, match="Round plan adapter_files_sha256 mismatch"):
        round_files.train(run_a, next_plan, base=round_files.base)
    adapter_weights.write_bytes(original_weights)
    hidden_file = adapter_weights.parent / ".aux"
    hidden_file.write_bytes(b"extra adapter file")
    with pytest.raises(ValueError, match="Round plan adapter_files_sha256 mismatch"):
        round_files.train(run_a, next_plan, base=round_files.base)
    hidden_file.unlink()
    round_files.train(run_a, next_plan, base=round_files.base)
    state = json.loads((run_a / "round_state.json").read_bytes())
    assert state["schedule_completed"] is True
    assert state["latest_step"] == 4
    metrics = read_jsonl(run_a / ROUND_METRICS)
    assert [
        (row["round_number"], row["step_end"], row["completions"]) for row in metrics
    ] == [(1, 2, 6), (2, 4, 6)]
    assert [row["kl_mean"] for row in metrics] == [None, None]


def test_plan_round_checks_explicit_camera_ids_in_prepared_metadata(
    round_files: _RoundFiles,
) -> None:
    prepared = json.loads(round_files.prepared_manifest.read_bytes())
    row = next(
        row for row in prepared["metadata"] if row["source_kind"] == "meiji_a1_multicam"
    )
    assert row["cameras"] == ["cam1", "cam0"]
    row["cameras"] = ["cam2", "cam3"]
    write_json_atomic(round_files.prepared_manifest, prepared)
    with pytest.raises(
        ValueError, match="Mixed prepared metadata for meiji/train/b cameras mismatch"
    ):
        round_files.plan(round_files.root / "mismatched-cameras")


def test_sync_drive_retries_verified_checkpoint_without_training(
    round_files: _RoundFiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = round_files.root / "drive-run"
    plan = round_files.plan(run)
    round_files.rollout(plan)
    config = round_files.root / "rclone.conf"
    config.touch(mode=0o600)
    monkeypatch.setenv("RCLONE_CONFIG", str(config))
    remote = "drive:experiments/drive-run"
    fail = True
    uploaded: list[str] = []

    def fake_rclone(
        self: RcloneArtifactStore, command: str, *args: str, **kwargs: Any
    ) -> None:
        if command == "moveto":
            if fail and args[1].endswith("/round_state.json"):
                raise ArtifactStoreError("round state upload failed")
            uploaded.append(args[1])

    monkeypatch.setattr(RcloneArtifactStore, "_run", fake_rclone)
    with pytest.raises(ArtifactStoreError, match="round state upload failed"):
        round_files.train(run, plan, "--drive-output", remote)
    state_path = run / "round_state.json"
    state = json.loads(state_path.read_bytes())
    assert state["completed_rounds"] == 1
    assert state["drive_synced"] is False
    steps = read_jsonl(run / "updates.jsonl")
    checkpoint = Path(state["latest_checkpoint"])
    weights = checkpoint / ADAPTER_WEIGHTS
    original_weights = weights.read_bytes()
    args = [
        "sync-drive",
        "--run-dir",
        str(run),
        "--remote-dir",
        remote,
        "--round-index",
        "0",
    ]
    uploaded.clear()
    with pytest.raises(ValueError, match="Expected latest completed round_index 0"):
        rl_cli.main([*args[:-1], "1"])
    assert not uploaded
    weights.write_bytes(b"corrupted adapter")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        rl_cli.main(args)
    assert not uploaded
    weights.write_bytes(original_weights)
    fail = False
    rl_cli.main(args)
    assert uploaded[0] == f"{remote}/checkpoints/epoch-01/{ADAPTER_WEIGHTS}"
    assert uploaded[-2] == f"{remote}/{ROUND_METRICS}"
    assert uploaded[-1] == f"{remote}/round_state.json"
    synced = json.loads(state_path.read_bytes())
    assert synced["drive_synced"] is True
    assert synced["drive_remote_dir"] == remote
    assert synced["latest_checkpoint"] == str(checkpoint)
    assert synced["next_round_index"] == 1
    assert read_jsonl(run / "updates.jsonl") == steps

    # The new attempt sees the verified checkpoint and only the records through
    # the Drive pointer, even if a later attempt had started publishing metrics.
    metrics = read_jsonl(run / ROUND_METRICS)
    write_jsonl(run / ROUND_METRICS, [*metrics, {"round_number": 2}])

    def fake_fetch(self: RcloneArtifactStore, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run / path.relative_to(self.local_root), path)

    monkeypatch.setattr(RcloneArtifactStore, "fetch_file", fake_fetch)
    resumed = run.parent / "restored"
    resumed.mkdir()
    rl_cli.main(
        ["meiji-4451", "restore", "--remote-dir", remote, "--output", str(resumed)]
    )
    assert read_jsonl(resumed / ROUND_METRICS) == [
        {**row, "reference": initial_reference(), "reference_reset": None}
        for row in metrics
    ]
    new_plan = round_files.plan(resumed)
    assert new_plan["step_start"] == synced["latest_step"]
    assert new_plan["adapter_dir"] == str(resumed / "checkpoints/epoch-01/adapter")
    round_files.rollout(new_plan)
    round_files.train(resumed, new_plan)
    assert [row["step_end"] for row in read_jsonl(resumed / ROUND_METRICS)] == [2, 4]


def _tree(root: Path) -> dict[str, bytes | None]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes() if path.is_file() else None
        for path in sorted(root.rglob("*"))
    }


def test_restore_refuses_existing_targets_before_writing(
    round_files: _RoundFiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = round_files.root / "source-run"
    remote = "drive:experiments/source-run"
    rclone_config = round_files.root / "rclone.conf"
    rclone_config.touch(mode=0o600)
    monkeypatch.setenv("RCLONE_CONFIG", str(rclone_config))
    monkeypatch.setattr(RcloneArtifactStore, "publish_file", lambda self, path: None)
    fetched: list[Path] = []

    def fake_fetch(self: RcloneArtifactStore, path: Path) -> None:
        fetched.append(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / path.relative_to(self.local_root), path)

    monkeypatch.setattr(RcloneArtifactStore, "fetch_file", fake_fetch)
    plan = round_files.plan(source)
    round_files.rollout(plan)
    round_files.train(source, plan, "--drive-output", remote)

    def new_attempt(name: str) -> Path:
        # The launcher pins the inputs before it restores the previous run.
        output = round_files.root / name
        write_json_atomic(output / "inputs.json", {"schema_version": 1})
        return output

    def restore(output: Path) -> None:
        rl_cli.main(
            ["meiji-4451", "restore", "--remote-dir", remote, "--output", str(output)]
        )

    fresh = new_attempt("fresh")
    restore(fresh)
    created = {path.name: path.is_dir() for path in sorted(fresh.iterdir())}
    assert created == {
        "checkpoints": True,
        "inputs.json": False,
        ROUND_METRICS: False,
        "round_state.json": False,
        "run.json": False,
        "updates.jsonl": False,
    }
    del created["inputs.json"]
    for name, is_dir in created.items():
        output = new_attempt(f"existing-{name}")
        target = output / name
        if is_dir:
            target.mkdir()
        else:
            target.write_bytes(b"earlier attempt\n")
        before = _tree(output)
        fetched.clear()
        with pytest.raises(FileExistsError, match=re.escape(str(target))):
            restore(output)
        assert _tree(output) == before
        assert not fetched

    # A job that stopped in its first round leaves logs but no round_state.json.
    stopped = new_attempt("stopped")
    plan = round_files.plan(stopped)
    round_files.rollout(plan)

    def stop(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("job stopped")

    with monkeypatch.context() as patch:
        patch.setattr(runner, "save_checkpoint", stop)
        with pytest.raises(RuntimeError, match="job stopped"):
            round_files.train(stopped, plan)
    assert not (stopped / "round_state.json").exists()
    assert read_jsonl(stopped / "updates.jsonl")
    before = _tree(stopped)
    assert {"checkpoints", "run.json", "updates.jsonl"} <= before.keys()
    with pytest.raises(FileExistsError, match="GRPO restore targets already exist"):
        restore(stopped)
    assert _tree(stopped) == before


_LAUNCHER_4451 = Path("src/tasks/event_vlm/rl/meiji_ia_4451.sh")


def test_launcher_rejects_an_explicit_empty_resume_uri_before_any_work(
    tmp_path: Path,
) -> None:
    def launch(name: str, *args: str) -> tuple[subprocess.CompletedProcess[str], Path]:
        output = tmp_path / name
        output.mkdir()
        env = {
            **os.environ,
            # Nothing exists under /hpc_share/$USER, so preparation fails after it starts.
            "USER": "fixture-user",
            "LSB_JOBID": "1",
            "TENNIS_MEIJI_IA_ROOT": str(tmp_path / "root"),
            "TENNIS_MEIJI_IA_INPUT_DIR": str(tmp_path / "inputs"),
            "TENNIS_MEIJI_IA_OUTPUT_DIR": str(output),
            "TENNIS_MEIJI_IA_DRIVE_OUTPUTS": "drive:fixture/outputs",
        }
        result = subprocess.run(
            ["bash", str(_LAUNCHER_4451), *args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        return result, output

    for mode in ("pilot", "train"):
        result, output = launch(f"empty-{mode}", mode, "")
        assert result.returncode == 2
        assert "previous Drive output URI is empty" in result.stderr
        assert not any(output.iterdir())

    # A new run and a resume both pass the argument check and start preparing.
    for name, args in (("new", ("train",)), ("resume", ("train", "drive:old/run"))):
        result, output = launch(name, *args)
        assert result.returncode != 2, result.stderr
        assert (output / "inputs.json").is_file()


@dataclasses.dataclass
class _ReferencePolicyRun:
    """Observations from CPU stand-ins for the vLLM rollout and LoRA policy."""

    kl_values: Iterator[float]
    # False makes every group's rewards tie, so a round has no active update.
    distinct: bool = True
    rollout_weights: list[bytes] = dataclasses.field(default_factory=list)
    reference_and_policy: list[tuple[float, float, bool]] = dataclasses.field(
        default_factory=list
    )
    optimizer_start: list[tuple[int, int, float]] = dataclasses.field(
        default_factory=list
    )


def _install_reference_policy(
    monkeypatch: pytest.MonkeyPatch, kl_values: Iterable[float]
) -> _ReferencePolicyRun:
    """Replace the model with one scalar LoRA weight and record each round's inputs."""
    run = _ReferencePolicyRun(iter(kl_values))
    adapter_file = Path(ADAPTER_WEIGHTS).name
    base_llm = sys.modules["vllm"].LLM

    class DistinctCompletions(base_llm):  # type: ignore[misc, valid-type]
        def chat(self, messages: list[Any], **kwargs: Any) -> list[Any]:
            if "lora_request" in kwargs:
                adapter = Path(kwargs["lora_request"][2])
                run.rollout_weights.append((adapter / adapter_file).read_bytes())
            requests: list[Any] = super().chat(messages, **kwargs)
            if run.distinct and "tools" not in kwargs:
                for request in requests:
                    request.outputs[-1] = SimpleNamespace(
                        text="unfinished", token_ids=[3], finish_reason="length"
                    )
            return requests

    class Policy(nn.Module):
        def __init__(self, resume: Path | None) -> None:
            super().__init__()
            value = (
                1.0 if resume is None else float((resume / ADAPTER_WEIGHTS).read_text())
            )
            self.weight = nn.Parameter(torch.tensor(value))
            self.label = "default"
            self.reference_weight: float | None = None

        def save_pretrained(self, path: Path, **kwargs: Any) -> None:
            write_json_atomic(path / "adapter_config.json", {"r": 1})
            (path / adapter_file).write_text(str(self.weight.item()))

        @contextlib.contextmanager
        def disable_adapter(self) -> Any:
            self.label = "base"
            try:
                yield
            finally:
                self.label = "default"

        def load_adapter(
            self, path: Path, adapter_name: str, is_trainable: bool
        ) -> None:
            assert adapter_name == REFERENCE_NAME and not is_trainable
            self.reference_weight = float((path / adapter_file).read_text())

        def set_adapter(self, adapter_name: str, inference_mode: bool = False) -> None:
            assert inference_mode == (adapter_name == REFERENCE_NAME)
            self.label = adapter_name

        def delete_adapter(self, adapter_name: str) -> None:
            assert adapter_name == REFERENCE_NAME and self.label == "default"
            self.reference_weight = None

        def active_weight(self) -> float:
            if self.label == "base":
                return 0.0
            if self.label == REFERENCE_NAME:
                assert self.reference_weight is not None
                return self.reference_weight
            return float(self.weight.item())

    def precompute(
        model: Policy, *args: Any, **kwargs: Any
    ) -> tuple[list[None], list[None]]:
        scope = kwargs["reference_context"]
        with model.disable_adapter() if scope is None else scope():
            reference_weight = model.active_weight()
        run.reference_and_policy.append(
            (reference_weight, model.active_weight(), kwargs["policy_equals_ref"])
        )
        return [None, None], [None, None]

    original_restore = runner.restore_training_state

    def inspect_restore(
        resume: Path, optimizer: Any, scheduler: Any, **kwargs: Any
    ) -> None:
        original_restore(resume, optimizer, scheduler, **kwargs)
        run.optimizer_start.append(
            (
                len(optimizer.state),
                scheduler.last_epoch,
                optimizer.param_groups[0]["lr"],
            )
        )

    def update(model: Policy, rollout: GroupRollout, *args: Any, **kwargs: Any) -> Any:
        model.weight.backward()
        return grpo._summarize_candidates(
            rollout.item.target,
            rollout.candidates,
            loss_sum=0.2,
            kl_sum=next(run.kl_values) * 2,
            clip_count=0,
            active_tokens=2,
            active_groups=1,
            skipped_zero_var_groups=0,
        )

    monkeypatch.setattr(sys.modules["vllm"], "LLM", DistinctCompletions)
    monkeypatch.setattr(
        _CpuMixedAdapter.inputs.tokenizer, "encode", lambda *args, **kwargs: [2]
    )
    monkeypatch.setattr(
        runner,
        "load_rl_model",
        lambda *, resume, **kwargs: (
            Policy(resume),
            ["cpu"],
            {"init_kind": "untrained_base", "base_checkpoint_sha256": None},
        ),
    )
    monkeypatch.setattr(runner, "encode_prompt_video_once", lambda *args: (None, None))
    monkeypatch.setattr(runner, "precompute_group_ref_and_old_logprobs", precompute)
    monkeypatch.setattr(runner, "accumulate_group_gradients", update)
    monkeypatch.setattr(runner, "restore_training_state", inspect_restore)
    return run


def test_reference_reset_at_round_boundaries_and_after_drive_restore(
    round_files: _RoundFiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter_file = Path(ADAPTER_WEIGHTS).name
    observed = _install_reference_policy(
        monkeypatch, (1.0, 2.0, 0.06, 0.001, 9.000000001, 0.002, 9.0, 0.3, 0.2)
    )
    rollout_weights = observed.rollout_weights
    reference_and_policy = observed.reference_and_policy
    optimizer_start = observed.optimizer_start
    config = dataclasses.replace(GrpoConfig.load(round_files.config), epochs=4)
    write_json_atomic(round_files.config, config.to_dict())

    run = round_files.root / "legacy"
    plan = round_files.plan(run)
    round_files.rollout(plan)
    legacy_commit, failed_commit = "a" * 40, "b" * 40
    round_files.train(run, plan, commit=legacy_commit)

    write_json_atomic(
        round_files.config,
        dataclasses.replace(config, reference_reset_kl_threshold=9).to_dict(),
    )
    latest_remote_source = run
    remote = "drive:experiments/kl-reset"
    rclone_config = round_files.root / "rclone.conf"
    rclone_config.touch(mode=0o600)
    monkeypatch.setenv("RCLONE_CONFIG", str(rclone_config))
    published: list[str] = []

    def fake_publish(self: RcloneArtifactStore, path: Path) -> None:
        published.append(path.relative_to(self.local_root).as_posix())

    def fake_fetch(self: RcloneArtifactStore, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(latest_remote_source / path.relative_to(self.local_root), path)

    monkeypatch.setattr(RcloneArtifactStore, "publish_file", fake_publish)
    monkeypatch.setattr(RcloneArtifactStore, "fetch_file", fake_fetch)

    plan = round_files.plan(run)
    assert plan["reference_reset"]["reason"] == "legacy_resume"
    round_files.rollout(plan)
    with pytest.raises(ValueError, match="Initial KL after reference reset"):
        round_files.train(run, plan, commit=failed_commit)
    first_state = json.loads((run / "round_state.json").read_bytes())
    assert first_state["completed_rounds"] == 1
    first = Path(first_state["latest_checkpoint"])
    first_saved = torch.load(first / STATE, weights_only=True)
    assert len(first_saved["optimizer"]["state"]) == 1
    # The failed attempt already replaced run.json; a retry must keep the legacy
    # commit and refuse a prefix that does not describe the saved round state.
    legacy_prefix = {
        "commit": legacy_commit,
        "completed_rounds": 1,
        "checkpoint_sha256": first_state["latest_checkpoint_sha256"],
    }
    run_json = run / "run.json"
    replaced_run = run_json.read_bytes()
    assert json.loads(replaced_run)["legacy_prefix"] == legacy_prefix
    write_json_atomic(
        run_json,
        {
            **json.loads(replaced_run),
            "legacy_prefix": {**legacy_prefix, "completed_rounds": 2},
        },
    )
    with pytest.raises(
        ValueError, match="Legacy GRPO prefix completed_rounds mismatch"
    ):
        round_files.train(run, plan)
    run_json.write_bytes(replaced_run)

    round_files.train(run, plan, "--drive-output", remote)
    migrated_run = json.loads(run_json.read_bytes())
    assert migrated_run["commit"] == "c" * 40
    assert migrated_run["legacy_prefix"] == legacy_prefix
    prefix_state = json.loads((run / "round_state.json").read_bytes())
    prefix_checkpoint = Path(prefix_state["latest_checkpoint"])
    saved = torch.load(prefix_checkpoint / STATE, weights_only=True)
    assert [state["step"].item() for state in saved["optimizer"]["state"].values()] == [
        2
    ]
    assert saved["scheduler"]["last_epoch"] == 4
    assert prefix_state[REFERENCE_STATE]["pending_reset"] == {
        "step": 4,
        "round_number": 2,
        "kl_mean": 9.000000001,
    }
    assert (
        optimizer_start[:3]
        == [(0, 2, first_saved["optimizer"]["param_groups"][0]["lr"])] * 3
    )
    assert published[-1] == "round_state.json"
    assert f"epoch-02/{REFERENCE_DIR}/{adapter_file}" in " ".join(published)

    after_trigger = round_files.root / "after-trigger"
    rl_cli.main(
        [
            "meiji-4451",
            "restore",
            "--remote-dir",
            remote,
            "--output",
            str(after_trigger),
        ]
    )
    plan = round_files.plan(after_trigger)
    assert plan["reference_reset"]["trigger"]["step"] == 4
    assert plan["step_start"] == 4
    assert plan["reference"]["adapter_files_sha256"] == plan["adapter_files_sha256"]
    round_files.rollout(plan)
    round_files.train(after_trigger, plan, "--drive-output", remote)
    latest_remote_source = after_trigger
    state = json.loads((after_trigger / "round_state.json").read_bytes())
    assert state[REFERENCE_STATE]["pending_reset"] is None
    assert state[REFERENCE_STATE]["reference"]["source_round"] == 2
    assert optimizer_start[-1] == (0, 4, saved["optimizer"]["param_groups"][0]["lr"])
    ref_weights = (prefix_checkpoint / ADAPTER_WEIGHTS).read_bytes()

    after_reset = round_files.root / "after-reset"
    rl_cli.main(
        ["meiji-4451", "restore", "--remote-dir", remote, "--output", str(after_reset)]
    )
    plan = round_files.plan(after_reset)
    assert plan["reference_reset"] is None
    assert plan["reference"]["adapter_files_sha256"] != plan["adapter_files_sha256"]
    assert plan["step_start"] == 6
    round_files.rollout(plan)
    round_files.train(after_reset, plan)
    assert optimizer_start[-1][:2] == (1, 6)
    assert reference_and_policy[-1] == (
        float(ref_weights),
        float(rollout_weights[-1]),
        False,
    )
    assert reference_and_policy[-2] == (float(ref_weights), float(ref_weights), True)
    final_metrics = read_jsonl(after_reset / ROUND_METRICS)
    assert [row["reference"]["source_round"] for row in final_metrics] == [0, 1, 2, 2]
    assert [row.get("initial_reset_kl") for row in final_metrics] == [
        None,
        0.001,
        0.002,
        None,
    ]
    assert [row["step_end"] for row in final_metrics] == [2, 4, 6, 8]
    assert json.loads((after_reset / "run.json").read_bytes()) == migrated_run


def test_reset_round_without_active_update_defers_the_initial_kl_check(
    round_files: _RoundFiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed = _install_reference_policy(monkeypatch, (9.5, 0.5, 0.06, 0.001, 0.4))
    config = dataclasses.replace(
        GrpoConfig.load(round_files.config), epochs=3, reference_reset_kl_threshold=9
    )
    write_json_atomic(round_files.config, config.to_dict())
    run = round_files.root / "deferred-check"

    plan = round_files.plan(run)
    round_files.rollout(plan)
    round_files.train(run, plan)
    first_state = json.loads((run / "round_state.json").read_bytes())
    first_lr = torch.load(
        Path(first_state["latest_checkpoint"]) / STATE, weights_only=True
    )["optimizer"]["param_groups"][0]["lr"]
    reference_weight = float(
        (Path(first_state["latest_adapter"]) / Path(ADAPTER_WEIGHTS).name).read_text()
    )

    # The reset round's rollouts all tie, so it has no update to measure KL with.
    plan = round_files.plan(run)
    reset = plan["reference_reset"]
    assert reset == {
        "round_number": 2,
        "reason": "kl_threshold",
        "trigger": {"round_number": 1, "step": 1, "kl_mean": 9.5},
    }
    observed.distinct = False
    round_files.rollout(plan)
    round_files.train(run, plan)
    reset_state = json.loads((run / "round_state.json").read_bytes())
    assert reset_state["completed_rounds"] == 2
    assert reset_state[REFERENCE_STATE] == {
        "reference": plan["reference"],
        "pending_reset": None,
        "last_reset": reset,
        "unverified_reset": reset,
    }
    assert observed.optimizer_start[-1] == (0, 2, first_lr)
    saved = torch.load(
        Path(reset_state["latest_checkpoint"]) / STATE, weights_only=True
    )
    assert saved["optimizer"]["state"] == {}
    assert saved["scheduler"]["last_epoch"] == 4

    plan = round_files.plan(run)
    assert plan["reference_reset"] is None
    assert plan["reference"]["source_round"] == 1
    observed.distinct = True
    round_files.rollout(plan)
    with pytest.raises(
        ValueError, match="Initial KL after reference reset in round 2 at step 5"
    ):
        round_files.train(run, plan)
    assert json.loads((run / "round_state.json").read_bytes()) == reset_state

    round_files.train(run, plan)
    # The frozen reference and the untouched policy both hold round 1's LoRA,
    # and the Adam state cleared at the reset is still empty when loaded.
    assert observed.reference_and_policy[-1] == (
        reference_weight,
        reference_weight,
        False,
    )
    assert observed.optimizer_start[-1] == (
        0,
        4,
        saved["optimizer"]["param_groups"][0]["lr"],
    )
    state = json.loads((run / "round_state.json").read_bytes())
    assert state[REFERENCE_STATE] == {
        "reference": plan["reference"],
        "pending_reset": None,
        "last_reset": reset,
    }
    metrics = read_jsonl(run / ROUND_METRICS)
    assert [
        (
            row["optimizer_steps"],
            row["kl_mean"],
            row["reference_reset"],
            row["initial_reset_kl"],
        )
        for row in metrics
    ] == [(2, 5.0, None, None), (0, None, reset, None), (2, 0.2005, None, 0.001)]
