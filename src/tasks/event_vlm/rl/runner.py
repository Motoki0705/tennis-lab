"""Resumable thinking-mode GRPO training loop for Event VLM."""

from __future__ import annotations

import json
import math
import os
import random
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from time import monotonic
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from src.tasks.event_vlm.evaluation.model_files import model_snapshot
from src.tasks.event_vlm.sft.training.checkpoint import (
    ADAPTER_CONFIG,
    ADAPTER_WEIGHTS,
    STATE,
    read_checkpoint,
    restore_training_state,
    save_checkpoint,
)
from src.tasks.event_vlm.sft.training.config import training_model_spec
from src.tasks.event_vlm.sft.training.loop import epoch_order
from src.tasks.event_vlm.sft.training.model import linear_kernel_bindings
from src.utils.artifact_store.rclone import RcloneArtifactStore
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic

from .config import GrpoConfig
from .dataset import (
    NON_THINK_SUFFIX_TEXT,
    THINK_SUFFIX_TEXT,
    MixedRlDataset,
    PromptItem,
)
from .grpo import (
    GroupRollout,
    PromptUpdateMetrics,
    ScoredRollout,
    accumulate_group_gradients,
    bind_rollout_item,
    encode_prompt_video_once,
    generate_group_rollouts,
    precompute_group_ref_and_old_logprobs,
    score_rollout_candidates,
    summarize_zero_var_metrics,
)
from .model import load_rl_model


@dataclass
class GrpoProgress:
    step: int = 0
    prompts: int = 0
    rollouts: int = 0
    active_tokens: int = 0
    active_groups: int = 0
    skipped_zero_var_groups: int = 0
    update_seconds: float = 0.0
    peak_allocated_bytes: int = 0
    peak_reserved_bytes: int = 0


def _make_grpo_optimizer(
    model: nn.Module, cfg: GrpoConfig, total_steps: int
) -> tuple[AdamW, LambdaLR]:
    optimizer = AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    warmup_steps = (
        max(1, math.ceil(total_steps * cfg.warmup_ratio)) if cfg.warmup_ratio > 0 else 0
    )

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        denom = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return optimizer, LambdaLR(optimizer, lr_lambda)


def _resolve_eos_token_ids(tokenizer: Any) -> list[int]:
    ids: list[int] = []
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        ids.append(eos)
    elif isinstance(eos, (list, tuple)):
        ids.extend(int(v) for v in eos)
    for tok_str in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0 and tid not in ids:
            ids.append(tid)
    if not ids:
        raise ValueError("Tokenizer has no valid EOS token IDs")
    return ids


def _build_step_schedule(
    dataset_len: int,
    *,
    cfg: GrpoConfig,
    smoke_examples: int | None,
) -> list[tuple[int, list[int]]]:
    """Return list of (epoch_1based, prompt_indices) for each optimizer step."""
    schedule: list[tuple[int, list[int]]] = []
    for epoch in range(1, cfg.epochs + 1):
        order = epoch_order(dataset_len, cfg.seed, epoch)
        if smoke_examples is not None:
            order = order[: min(dataset_len, smoke_examples)]
        for start in range(0, len(order), cfg.prompts_per_step):
            schedule.append((epoch, order[start : start + cfg.prompts_per_step]))
    return schedule


def _format_sample_record(
    step: int, epoch: int, rollout: GroupRollout | ScoredRollout
) -> dict[str, Any]:
    ordered = sorted(rollout.candidates, key=lambda c: c.breakdown.reward)
    worst = ordered[0]
    best = ordered[-1]
    if isinstance(rollout, GroupRollout):
        example_id = rollout.item.example_id
        target = rollout.item.target
    else:
        example_id = rollout.example_id
        target = rollout.target
    return {
        "step": step,
        "epoch": epoch,
        "example_id": example_id,
        "source_kind": target.source_kind,
        "question_type": target.question_type,
        "reward_mean": round(rollout.reward_mean, 4),
        "reward_std": round(rollout.reward_std, 4),
        "skipped_zero_var": rollout.skipped_zero_var,
        "best": {
            "reward": best.breakdown.reward,
            "truncated": best.truncated,
            "think_closed": best.breakdown.think_closed,
            "exact": best.breakdown.exact_correct,
            "tokens": int(best.completion_ids.numel()),
            "text": best.completion_text[:1200],
        },
        "worst": {
            "reward": worst.breakdown.reward,
            "truncated": worst.truncated,
            "think_closed": worst.breakdown.think_closed,
            "exact": worst.breakdown.exact_correct,
            "tokens": int(worst.completion_ids.numel()),
            "text": worst.completion_text[:1200],
        },
    }


def _aggregate_step_record(
    *,
    step: int,
    epoch: int,
    metrics_list: list[PromptUpdateMetrics],
    grad_norm: float,
    optimizer_stepped: bool,
    lr: float,
    step_seconds: float,
    peak_allocated_bytes: int,
    peak_reserved_bytes: int,
) -> dict[str, Any]:
    rollouts = sum(m.rollout_count for m in metrics_list)
    active_tokens = sum(m.active_tokens for m in metrics_list)
    active_groups = sum(m.active_groups for m in metrics_list)
    skipped = sum(m.skipped_zero_var_groups for m in metrics_list)
    reward_sum = sum(m.reward_sum for m in metrics_list)
    reward_sq_sum = sum(m.reward_sq_sum for m in metrics_list)
    reward_mean = reward_sum / max(1, rollouts)
    reward_var = max(0.0, reward_sq_sum / max(1, rollouts) - reward_mean * reward_mean)
    kind_support = sum(m.kind_support_count for m in metrics_list)
    a1_rollouts = sum(m.a1_rollouts for m in metrics_list)
    dbqa_rollouts = sum(m.dbqa_rollouts for m in metrics_list)

    return {
        "step": step,
        "epoch": epoch,
        "prompts": len(metrics_list),
        "rollouts": rollouts,
        "active_groups": active_groups,
        "skipped_zero_var_groups": skipped,
        "zero_var_group_rate": round(skipped / max(1, len(metrics_list)), 4),
        "active_tokens": active_tokens,
        "loss": round(sum(m.loss_sum for m in metrics_list) / max(1, active_tokens), 6),
        "kl_mean": round(
            sum(m.kl_sum for m in metrics_list) / max(1, active_tokens), 6
        ),
        "clip_frac": round(
            sum(m.clip_count for m in metrics_list) / max(1, active_tokens), 6
        ),
        "reward_mean": round(reward_mean, 6),
        "reward_std": round(math.sqrt(reward_var), 6),
        "think_closed_rate": round(
            sum(m.think_closed_count for m in metrics_list) / max(1, rollouts), 4
        ),
        "has_reasoning_rate": round(
            sum(m.has_reasoning_count for m in metrics_list) / max(1, rollouts), 4
        ),
        "format_valid_rate": round(
            sum(m.format_valid_count for m in metrics_list) / max(1, rollouts), 4
        ),
        "label_valid_rate": round(
            sum(m.label_valid_count for m in metrics_list) / max(1, rollouts), 4
        ),
        "exact_acc": round(
            sum(m.exact_correct_count for m in metrics_list) / max(1, rollouts), 4
        ),
        "kind_acc": round(
            sum(m.kind_correct_count for m in metrics_list) / max(1, kind_support), 4
        )
        if kind_support > 0
        else None,
        "truncated_rate": round(
            sum(m.truncated_count for m in metrics_list) / max(1, rollouts), 4
        ),
        "avg_completion_tokens": round(
            sum(m.completion_tokens_sum for m in metrics_list) / max(1, rollouts), 2
        ),
        "avg_reasoning_chars": round(
            sum(m.reasoning_chars_sum for m in metrics_list) / max(1, rollouts), 1
        ),
        "avg_unique_per_group": round(
            sum(m.unique_completions_sum for m in metrics_list)
            / max(1, len(metrics_list)),
            3,
        ),
        "a1_reward_mean": round(
            sum(m.a1_reward_sum for m in metrics_list) / max(1, a1_rollouts), 4
        )
        if a1_rollouts > 0
        else None,
        "a1_exact_acc": round(
            sum(m.a1_exact_count for m in metrics_list) / max(1, a1_rollouts), 4
        )
        if a1_rollouts > 0
        else None,
        "dbqa_reward_mean": round(
            sum(m.dbqa_reward_sum for m in metrics_list) / max(1, dbqa_rollouts), 4
        )
        if dbqa_rollouts > 0
        else None,
        "dbqa_exact_acc": round(
            sum(m.dbqa_exact_count for m in metrics_list) / max(1, dbqa_rollouts), 4
        )
        if dbqa_rollouts > 0
        else None,
        "grad_norm": round(grad_norm, 6),
        "optimizer_stepped": optimizer_stepped,
        "lr": lr,
        "step_seconds": round(step_seconds, 2),
        "peak_allocated_bytes": peak_allocated_bytes,
        "peak_reserved_bytes": peak_reserved_bytes,
    }


def _make_artifact_store(
    output_root: Path, drive_output: str | None
) -> RcloneArtifactStore | None:
    if not drive_output:
        return None
    remote, root = drive_output.split(":", maxsplit=1)
    return RcloneArtifactStore(
        output_root,
        remote=remote,
        remote_root=root,
        config_path=Path(os.environ["RCLONE_CONFIG"]),
        timeout_seconds=600,
    )


def _publish_checkpoint(
    directory: Path,
    *,
    store: RcloneArtifactStore | None,
    extra_files: tuple[Path, ...] = (),
) -> None:
    if store is None:
        return
    for name in (ADAPTER_WEIGHTS, ADAPTER_CONFIG, STATE, "checkpoint.json"):
        store.publish_file(directory / name)
    for path in extra_files:
        if path.is_file():
            store.publish_file(path)


def train_grpo(
    *,
    cfg: GrpoConfig,
    prepared_root: Path,
    prepared_sha256: str,
    a1_data_root: Path,
    a1_manifest_sha256: str,
    db_qa_jsonl: Path,
    cache: Path,
    base_checkpoint: Path | None,
    output: Path,
    commit: str,
    resume: Path | None,
    drive_output: str | None,
    segment_seconds: int,
    smoke_examples: int | None,
    stop_after_step: int | None,
    checkpointing: str,
    attention: str,
    reference_kernels: bool,
    sample_log_every: int,
) -> None:
    started = monotonic()
    spec = training_model_spec(cfg.model)
    if not 1 <= segment_seconds <= 39600:
        raise ValueError("segment_seconds must be in [1, 39600]")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "GRPO training requires one visible BF16-capable CUDA device"
        )

    from transformers import AutoTokenizer

    snapshot = model_snapshot(cache, cfg.model)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    eos_token_ids = _resolve_eos_token_ids(tokenizer)
    non_think_suffix = tuple(
        int(v)
        for v in tokenizer.encode(NON_THINK_SUFFIX_TEXT, add_special_tokens=False)
    )
    think_suffix = tuple(
        int(v) for v in tokenizer.encode(THINK_SUFFIX_TEXT, add_special_tokens=False)
    )

    dataset = MixedRlDataset(
        prepared_root=prepared_root,
        prepared_sha256=prepared_sha256,
        a1_data_root=a1_data_root,
        a1_manifest_sha256=a1_manifest_sha256,
        db_qa_jsonl=db_qa_jsonl,
        model=cfg.model,
        max_length=cfg.max_length,
        max_prompt_tokens=cfg.max_prompt_tokens,
        enable_thinking=cfg.enable_thinking,
        non_think_suffix=non_think_suffix,
        think_suffix=think_suffix,
    )
    schedule = _build_step_schedule(
        len(dataset), cfg=cfg, smoke_examples=smoke_examples
    )
    total_steps = len(schedule)

    # Set deterministic seeds before model/adapter creation.
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    model, targets, init_meta = load_rl_model(
        cache_dir=cache,
        base_checkpoint=base_checkpoint,
        cfg=cfg,
        resume=resume,
        attention=attention,
        checkpointing=checkpointing,
    )
    kernels = linear_kernel_bindings(reference=reference_kernels)
    optimizer, scheduler = _make_grpo_optimizer(model, cfg, total_steps)
    device = torch.device("cuda:0")

    identity: dict[str, Any] = {
        "schema": "event_vlm.grpo.v1",
        "model": spec.repo_id,
        "revision": spec.revision,
        "init_kind": init_meta["init_kind"],
        "base_checkpoint_sha256": init_meta["base_checkpoint_sha256"],
        "prepared_sha256": prepared_sha256,
        "a1_manifest_sha256": a1_manifest_sha256,
        "db_qa_jsonl_sha256": dataset.prepared.manifest["db_qa_jsonl_sha256"],
        "config": asdict(cfg),
        "attention": attention,
        "checkpointing": checkpointing,
        "smoke_examples": smoke_examples,
        "targets": targets,
    }

    progress = GrpoProgress()
    if resume is not None:
        loaded = read_checkpoint(resume, identity)
        progress = GrpoProgress(**loaded)
        restore_training_state(resume, optimizer, scheduler)

    output.mkdir(parents=True, exist_ok=True)
    store = _make_artifact_store(output, drive_output)
    checkpoints_dir = output / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    updates_path = output / "updates.jsonl"
    samples_path = output / "rollout_samples.jsonl"

    run_meta = {
        "schema_version": "event_vlm.grpo_run.v1",
        "commit": commit,
        "identity": identity,
        "total_steps": total_steps,
        "dataset_examples": len(dataset),
        "eos_token_ids": eos_token_ids,
        "kernels": kernels,
        "versions": {
            "torch": torch.__version__,
            "transformers": version("transformers"),
            "peft": version("peft"),
        },
        "gpu": torch.cuda.get_device_name(0),
        "pid": os.getpid(),
        "resumed_from": str(resume) if resume is not None else None,
    }
    write_json_atomic(output / "run.json", run_meta)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    last_ckpt_time = monotonic()
    saved_checkpoints: list[str] = []
    schedule_completed = False
    stopped_reason = "completed"

    for step_idx in range(progress.step, total_steps):
        step_num = step_idx + 1
        epoch_num, prompt_indices = schedule[step_idx]
        step_start = monotonic()
        torch.cuda.reset_peak_memory_stats(device)

        optimizer.zero_grad(set_to_none=True)
        step_metrics: list[PromptUpdateMetrics] = []
        sample_rollouts: list[GroupRollout] = []

        for p_idx in prompt_indices:
            item = dataset[p_idx]
            video_out, video_grid_thw = encode_prompt_video_once(model, item, device)
            rollout = generate_group_rollouts(
                model,
                tokenizer,
                item,
                video_out,
                video_grid_thw,
                cfg=cfg,
                eos_token_ids=eos_token_ids,
                pad_token_id=dataset.pad_token_id,
                device=device,
            )
            metrics = accumulate_group_gradients(
                model,
                rollout,
                video_out,
                video_grid_thw,
                cfg=cfg,
                pad_token_id=dataset.pad_token_id,
                device=device,
            )
            step_metrics.append(metrics)
            if (
                sample_log_every > 0
                and (step_num % sample_log_every == 0 or step_num == 1)
                and len(sample_rollouts) < 2
            ):
                sample_rollouts.append(rollout)
            del video_out, video_grid_thw

        total_active_tokens = sum(m.active_tokens for m in step_metrics)
        grad_norm = 0.0
        optimizer_stepped = False
        if total_active_tokens > 0:
            for param in trainable_params:
                if param.grad is not None:
                    param.grad.div_(float(total_active_tokens))
            grad_norm = float(
                nn.utils.clip_grad_norm_(
                    trainable_params, cfg.grad_clip, error_if_nonfinite=True
                ).item()
            )
            optimizer.step()
            optimizer_stepped = True

        current_lr = float(scheduler.get_last_lr()[0])
        scheduler.step()

        step_elapsed = monotonic() - step_start
        peak_alloc = int(torch.cuda.max_memory_allocated(device))
        peak_resv = int(torch.cuda.max_memory_reserved(device))

        progress.step = step_num
        progress.prompts += len(prompt_indices)
        progress.rollouts += sum(m.rollout_count for m in step_metrics)
        progress.active_tokens += total_active_tokens
        progress.active_groups += sum(m.active_groups for m in step_metrics)
        progress.skipped_zero_var_groups += sum(
            m.skipped_zero_var_groups for m in step_metrics
        )
        progress.update_seconds += step_elapsed
        progress.peak_allocated_bytes = max(progress.peak_allocated_bytes, peak_alloc)
        progress.peak_reserved_bytes = max(progress.peak_reserved_bytes, peak_resv)

        record = _aggregate_step_record(
            step=step_num,
            epoch=epoch_num,
            metrics_list=step_metrics,
            grad_norm=grad_norm,
            optimizer_stepped=optimizer_stepped,
            lr=current_lr,
            step_seconds=step_elapsed,
            peak_allocated_bytes=peak_alloc,
            peak_reserved_bytes=peak_resv,
        )
        with updates_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()

        if sample_rollouts:
            with samples_path.open("a", encoding="utf-8") as sfh:
                for sr in sample_rollouts:
                    sfh.write(
                        json.dumps(
                            _format_sample_record(step_num, epoch_num, sr),
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                sfh.flush()

        print(
            f"[step {step_num}/{total_steps} ep={epoch_num}] "
            f"R={record['reward_mean']:.3f}±{record['reward_std']:.3f} "
            f"exact={record['exact_acc']:.3f} think={record['think_closed_rate']:.2f} "
            f"reason={record['has_reasoning_rate']:.2f} fmt={record['format_valid_rate']:.2f} "
            f"lbl={record['label_valid_rate']:.2f} trunc={record['truncated_rate']:.2f} "
            f"tok={record['avg_completion_tokens']:.0f} zvar={record['zero_var_group_rate']:.2f} "
            f"kl={record['kl_mean']:.4f} gn={grad_norm:.3f} "
            f"t={step_elapsed:.1f}s mem={peak_alloc / (1024**3):.1f}GB",
            flush=True,
        )

        # Determine checkpoint naming and triggers.
        is_last_step = step_num == total_steps
        is_epoch_end = is_last_step or (schedule[step_idx + 1][0] != epoch_num)
        hit_stop_after = stop_after_step is not None and step_num >= stop_after_step
        hit_segment_budget = (monotonic() - started) >= segment_seconds
        hit_step_interval = step_num % cfg.checkpoint_every_steps == 0
        hit_time_interval = (
            monotonic() - last_ckpt_time
        ) >= cfg.checkpoint_every_seconds

        ckpt_name: str | None = None
        if is_epoch_end:
            ckpt_name = f"epoch-{epoch_num:02d}"
        elif hit_stop_after:
            ckpt_name = f"step-{step_num:04d}"
        elif hit_segment_budget:
            ckpt_name = f"segment-step-{step_num:04d}"
        elif hit_step_interval or hit_time_interval:
            ckpt_name = f"step-{step_num:04d}"

        if ckpt_name is not None:
            ckpt_dir = checkpoints_dir / ckpt_name
            if not ckpt_dir.exists():
                save_checkpoint(
                    ckpt_dir, model, optimizer, scheduler, identity, asdict(progress)
                )
                _publish_checkpoint(
                    ckpt_dir,
                    store=store,
                    extra_files=(updates_path, samples_path, output / "run.json"),
                )
                saved_checkpoints.append(ckpt_name)
                last_ckpt_time = monotonic()

        if is_last_step:
            schedule_completed = True
            stopped_reason = "completed"
            break
        if hit_stop_after:
            stopped_reason = "stop_after_step"
            break
        if hit_segment_budget:
            stopped_reason = "segment_seconds"
            break

    summary = {
        "schema_version": "event_vlm.grpo_summary.v1",
        "schedule_completed": schedule_completed,
        "stopped_reason": stopped_reason,
        "total_steps": total_steps,
        "progress": asdict(progress),
        "saved_checkpoints": saved_checkpoints,
        "attempt_seconds": round(monotonic() - started, 2),
        "init_kind": init_meta["init_kind"],
    }
    summary_path = output / "summary.json"
    write_json_atomic(summary_path, summary)
    if store is not None:
        for path in (summary_path, updates_path, samples_path, output / "run.json"):
            if path.is_file():
                store.publish_file(path)


@dataclass(frozen=True)
class RoundPlan:
    """Deterministic prompt-slice and step boundaries for one chunked GRPO round."""

    round_index: int
    epoch: int
    epoch_round_index: int
    is_epoch_end: bool
    is_last_round: bool
    prompt_indices: tuple[int, ...]
    step_start: int
    steps_in_round: int
    total_rounds: int
    total_steps: int
    round_seed: int


def build_round_schedule(
    dataset_len: int,
    *,
    cfg: GrpoConfig,
    smoke_examples: int | None,
) -> list[RoundPlan]:
    """Build deterministic chunked-round schedule across all configured epochs."""
    raw_rounds: list[tuple[int, int, bool, tuple[int, ...], int, int]] = []
    step_cursor = 0
    for epoch in range(1, cfg.epochs + 1):
        order = epoch_order(dataset_len, cfg.seed, epoch)
        if smoke_examples is not None:
            order = order[: min(dataset_len, smoke_examples)]
        starts = list(range(0, len(order), cfg.prompts_per_round))
        for epoch_round_idx, start in enumerate(starts):
            indices = tuple(order[start : start + cfg.prompts_per_round])
            steps_per_ppo = math.ceil(len(indices) / cfg.prompts_per_step)
            steps_in_round = steps_per_ppo * cfg.ppo_epochs
            is_epoch_end = epoch_round_idx == len(starts) - 1
            raw_rounds.append(
                (
                    epoch,
                    epoch_round_idx,
                    is_epoch_end,
                    indices,
                    step_cursor,
                    steps_in_round,
                )
            )
            step_cursor += steps_in_round

    total_rounds = len(raw_rounds)
    total_steps = step_cursor
    schedule: list[RoundPlan] = []
    for round_idx, (
        epoch,
        epoch_round_idx,
        is_epoch_end,
        indices,
        step_start,
        steps_in_round,
    ) in enumerate(raw_rounds):
        schedule.append(
            RoundPlan(
                round_index=round_idx,
                epoch=epoch,
                epoch_round_index=epoch_round_idx,
                is_epoch_end=is_epoch_end,
                is_last_round=(round_idx == total_rounds - 1),
                prompt_indices=indices,
                step_start=step_start,
                steps_in_round=steps_in_round,
                total_rounds=total_rounds,
                total_steps=total_steps,
                round_seed=cfg.seed + round_idx * 1009,
            )
        )
    return schedule


def plan_grpo_round(
    *,
    cfg: GrpoConfig,
    prepared_root: Path,
    prepared_sha256: str,
    output: Path,
    smoke_examples: int | None,
    max_rounds: int | None = None,
    max_epochs: int | None = None,
) -> dict[str, Any]:
    """Determine the next chunked GRPO round and write its deterministic plan JSON."""
    manifest = read_pinned_json(
        prepared_root / "tool_call" / "manifest.json", prepared_sha256
    )
    dataset_len = len(manifest["metadata"])
    schedule = build_round_schedule(dataset_len, cfg=cfg, smoke_examples=smoke_examples)

    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "round_state.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        next_round_idx = int(state["next_round_index"])
        latest_checkpoint: str | None = state.get("latest_checkpoint")
        latest_adapter: str | None = state.get("latest_adapter")
    else:
        next_round_idx = 0
        latest_checkpoint = None
        latest_adapter = None

    stop_reason: str | None = None
    if next_round_idx >= len(schedule):
        stop_reason = "completed"
    elif max_rounds is not None and next_round_idx >= max_rounds:
        stop_reason = "max_rounds"
    elif max_epochs is not None and schedule[next_round_idx].epoch > max_epochs:
        stop_reason = "max_epochs"

    if stop_reason is not None:
        payload: dict[str, Any] = {
            "schema_version": "event_vlm.grpo_round_plan.v1",
            "done": True,
            "stop_reason": stop_reason,
            "completed_rounds": next_round_idx,
            "total_rounds": len(schedule),
            "latest_checkpoint": latest_checkpoint,
            "latest_adapter": latest_adapter,
        }
        write_json_atomic(output / "current_round.json", payload)
        return payload

    plan = schedule[next_round_idx]
    round_dir = output / "rounds" / f"round-{plan.round_index + 1:04d}"
    round_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "event_vlm.grpo_round_plan.v1",
        "done": False,
        "stop_reason": None,
        "round_index": plan.round_index,
        "round_number": plan.round_index + 1,
        "epoch": plan.epoch,
        "epoch_round_index": plan.epoch_round_index,
        "is_epoch_end": plan.is_epoch_end,
        "is_last_round": plan.is_last_round,
        "step_start": plan.step_start,
        "steps_in_round": plan.steps_in_round,
        "total_rounds": plan.total_rounds,
        "total_steps": plan.total_steps,
        "round_seed": plan.round_seed,
        "smoke_examples": smoke_examples,
        "indices": list(plan.prompt_indices),
        "resume_checkpoint": latest_checkpoint,
        "adapter_dir": latest_adapter,
        "round_dir": str(round_dir),
        "plan_file": str(round_dir / "plan.json"),
        "rollouts_file": str(round_dir / "rollouts.jsonl"),
    }
    write_json_atomic(round_dir / "plan.json", payload)
    write_json_atomic(output / "current_round.json", payload)
    return payload


def _gen_prefetched_items(
    dataset: MixedRlDataset,
    indices: list[int],
    *,
    executor: ThreadPoolExecutor,
    prefetch_depth: int = 4,
) -> Iterator[tuple[int, PromptItem]]:
    """Stream (index, PromptItem) with bounded background NFS prefetch."""
    pending: list[tuple[int, Future[PromptItem]]] = []
    it = iter(indices)
    for _ in range(prefetch_depth):
        try:
            idx = next(it)
        except StopIteration:
            break
        pending.append((idx, executor.submit(dataset.__getitem__, idx)))

    while pending:
        idx, fut = pending.pop(0)
        try:
            next_idx = next(it)
        except StopIteration:
            pass
        else:
            pending.append((next_idx, executor.submit(dataset.__getitem__, next_idx)))
        yield idx, fut.result()


def train_grpo_round(
    *,
    cfg: GrpoConfig,
    prepared_root: Path,
    prepared_sha256: str,
    a1_data_root: Path,
    a1_manifest_sha256: str,
    db_qa_jsonl: Path,
    cache: Path,
    base_checkpoint: Path | None,
    output: Path,
    plan_file: Path,
    rollouts_file: Path,
    commit: str,
    drive_output: str | None,
    checkpointing: str,
    attention: str,
    reference_kernels: bool,
    sample_log_every: int,
    drive_sync_every_rounds: int = 2,
) -> dict[str, Any]:
    """Run optimized precompute + multi-PPO-epoch GRPO update for one vLLM rollout round."""
    started = monotonic()
    spec = training_model_spec(cfg.model)
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "GRPO training requires one visible BF16-capable CUDA device"
        )

    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    if plan.get("done"):
        raise ValueError(f"Round plan {plan_file} is already marked done")
    round_index = int(plan["round_index"])
    round_number = int(plan["round_number"])
    epoch_num = int(plan["epoch"])
    indices: list[int] = [int(v) for v in plan["indices"]]
    step_start = int(plan["step_start"])
    total_rounds = int(plan["total_rounds"])
    total_steps = int(plan["total_steps"])
    round_seed = int(plan["round_seed"])
    smoke_examples: int | None = plan.get("smoke_examples")
    is_epoch_end = bool(plan["is_epoch_end"])
    is_last_round = bool(plan["is_last_round"])
    resume = (
        Path(plan["resume_checkpoint"])
        if plan.get("resume_checkpoint") is not None
        else None
    )

    from transformers import AutoTokenizer

    snapshot = model_snapshot(cache, cfg.model)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    non_think_suffix = tuple(
        int(v)
        for v in tokenizer.encode(NON_THINK_SUFFIX_TEXT, add_special_tokens=False)
    )
    think_suffix = tuple(
        int(v) for v in tokenizer.encode(THINK_SUFFIX_TEXT, add_special_tokens=False)
    )

    dataset = MixedRlDataset(
        prepared_root=prepared_root,
        prepared_sha256=prepared_sha256,
        a1_data_root=a1_data_root,
        a1_manifest_sha256=a1_manifest_sha256,
        db_qa_jsonl=db_qa_jsonl,
        model=cfg.model,
        max_length=cfg.max_length,
        max_prompt_tokens=cfg.max_prompt_tokens,
        enable_thinking=cfg.enable_thinking,
        non_think_suffix=non_think_suffix,
        think_suffix=think_suffix,
    )

    # 1. Parse and score all vLLM rollouts on CPU before loading any vision tensors.
    raw_rows = [
        json.loads(line)
        for line in rollouts_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(raw_rows) != len(indices):
        raise ValueError(
            f"Rollout count mismatch in {rollouts_file}: got {len(raw_rows)}, "
            f"expected {len(indices)}"
        )

    scored_by_idx: dict[int, ScoredRollout] = {}
    for expected_idx, row in zip(indices, raw_rows, strict=True):
        row_idx = int(row["index"])
        if row_idx != expected_idx:
            raise ValueError(
                f"Rollout order mismatch: expected index {expected_idx}, got {row_idx}"
            )
        target = dataset.targets[expected_idx]
        if row["example_id"] != target.example_id:
            raise ValueError(
                f"Rollout example_id mismatch at {expected_idx}: "
                f"{row['example_id']} != {target.example_id}"
            )
        scored_by_idx[expected_idx] = score_rollout_candidates(
            expected_idx, target, row["completions"], cfg=cfg
        )

    active_indices = [idx for idx in indices if not scored_by_idx[idx].skipped_zero_var]
    zvar_count = len(indices) - len(active_indices)
    round_rewards = [
        c.breakdown.reward for idx in indices for c in scored_by_idx[idx].candidates
    ]
    round_exact = sum(
        1
        for idx in indices
        for c in scored_by_idx[idx].candidates
        if c.breakdown.exact_correct
    )
    print(
        f"[round {round_number}/{total_rounds} ep={epoch_num}] scored {len(indices)} prompts: "
        f"active={len(active_indices)} zero_var={zvar_count} "
        f"R={sum(round_rewards) / max(1, len(round_rewards)):.3f} "
        f"exact={round_exact / max(1, len(round_rewards)):.3f}",
        flush=True,
    )

    # 2. Load model and restore training state.
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    model, targets, init_meta = load_rl_model(
        cache_dir=cache,
        base_checkpoint=base_checkpoint,
        cfg=cfg,
        resume=resume,
        attention=attention,
        checkpointing=checkpointing,
    )
    kernels = linear_kernel_bindings(reference=reference_kernels)
    optimizer, scheduler = _make_grpo_optimizer(model, cfg, total_steps)
    device = torch.device("cuda:0")

    identity: dict[str, Any] = {
        "schema": "event_vlm.grpo_chunked.v1",
        "model": spec.repo_id,
        "revision": spec.revision,
        "init_kind": init_meta["init_kind"],
        "base_checkpoint_sha256": init_meta["base_checkpoint_sha256"],
        "prepared_sha256": prepared_sha256,
        "a1_manifest_sha256": a1_manifest_sha256,
        "db_qa_jsonl_sha256": dataset.prepared.manifest["db_qa_jsonl_sha256"],
        "config": asdict(cfg),
        "attention": attention,
        "checkpointing": checkpointing,
        "smoke_examples": smoke_examples,
        "targets": targets,
    }

    progress = GrpoProgress()
    if resume is not None:
        loaded = read_checkpoint(resume, identity)
        progress = GrpoProgress(**loaded)
        restore_training_state(resume, optimizer, scheduler)
    if progress.step != step_start:
        raise ValueError(
            f"Resume step mismatch for round {round_number}: "
            f"checkpoint step={progress.step} != plan step_start={step_start}"
        )

    output.mkdir(parents=True, exist_ok=True)
    store = _make_artifact_store(output, drive_output)
    checkpoints_dir = output / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    updates_path = output / "updates.jsonl"
    samples_path = output / "rollout_samples.jsonl"

    if not (output / "run.json").is_file():
        run_meta = {
            "schema_version": "event_vlm.grpo_chunked_run.v1",
            "commit": commit,
            "identity": identity,
            "total_rounds": total_rounds,
            "total_steps": total_steps,
            "dataset_examples": len(dataset),
            "kernels": kernels,
            "versions": {
                "torch": torch.__version__,
                "transformers": version("transformers"),
                "peft": version("peft"),
            },
            "gpu": torch.cuda.get_device_name(0),
        }
        write_json_atomic(output / "run.json", run_meta)

    # 3. Precompute (logp_ref, logp_old) once for all active prompts in this round.
    t_precomp = monotonic()
    precomputed: dict[int, tuple[list[Tensor | None], list[Tensor | None]]] = {}
    policy_equals_ref = resume is None
    with ThreadPoolExecutor(max_workers=2) as pool:
        for idx, item in _gen_prefetched_items(dataset, active_indices, executor=pool):
            video_out, video_grid_thw = encode_prompt_video_once(model, item, device)
            rollout = bind_rollout_item(scored_by_idx[idx], item)
            precomputed[idx] = precompute_group_ref_and_old_logprobs(
                model,
                rollout,
                video_out,
                video_grid_thw,
                cfg=cfg,
                pad_token_id=dataset.pad_token_id,
                device=device,
                policy_equals_ref=policy_equals_ref,
            )
            del video_out, video_grid_thw
    precompute_seconds = monotonic() - t_precomp
    print(
        f"[round {round_number}/{total_rounds}] precomputed ref/old logprobs for "
        f"{len(active_indices)} active groups in {precompute_seconds:.1f}s "
        f"(policy_equals_ref={policy_equals_ref})",
        flush=True,
    )

    # 4. Run cfg.ppo_epochs inner epochs over mini-batches of cfg.prompts_per_step.
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    step_num = progress.step

    with ThreadPoolExecutor(max_workers=2) as pool:
        for ppo_ep in range(1, cfg.ppo_epochs + 1):
            round_order = list(indices)
            if ppo_ep > 1:
                random.Random(round_seed + ppo_ep).shuffle(round_order)

            for start in range(0, len(round_order), cfg.prompts_per_step):
                step_num += 1
                step_indices = round_order[start : start + cfg.prompts_per_step]
                step_start_t = monotonic()
                torch.cuda.reset_peak_memory_stats(device)

                optimizer.zero_grad(set_to_none=True)
                step_metrics: list[PromptUpdateMetrics] = []
                active_in_step: list[int] = []
                for idx in step_indices:
                    scored = scored_by_idx[idx]
                    if scored.skipped_zero_var:
                        step_metrics.append(summarize_zero_var_metrics(scored))
                    else:
                        active_in_step.append(idx)

                for idx, item in _gen_prefetched_items(
                    dataset, active_in_step, executor=pool
                ):
                    video_out, video_grid_thw = encode_prompt_video_once(
                        model, item, device
                    )
                    rollout = bind_rollout_item(scored_by_idx[idx], item)
                    logp_ref, logp_old = precomputed[idx]
                    metrics = accumulate_group_gradients(
                        model,
                        rollout,
                        video_out,
                        video_grid_thw,
                        cfg=cfg,
                        pad_token_id=dataset.pad_token_id,
                        device=device,
                        precomputed_logp_ref=logp_ref,
                        precomputed_logp_old=logp_old,
                    )
                    step_metrics.append(metrics)
                    del video_out, video_grid_thw

                total_active_tokens = sum(m.active_tokens for m in step_metrics)
                grad_norm = 0.0
                optimizer_stepped = False
                if total_active_tokens > 0:
                    for param in trainable_params:
                        if param.grad is not None:
                            param.grad.div_(float(total_active_tokens))
                    grad_norm = float(
                        nn.utils.clip_grad_norm_(
                            trainable_params, cfg.grad_clip, error_if_nonfinite=True
                        ).item()
                    )
                    optimizer.step()
                    optimizer_stepped = True

                current_lr = float(scheduler.get_last_lr()[0])
                scheduler.step()

                step_elapsed = monotonic() - step_start_t
                peak_alloc = int(torch.cuda.max_memory_allocated(device))
                peak_resv = int(torch.cuda.max_memory_reserved(device))

                progress.step = step_num
                if ppo_ep == 1:
                    progress.prompts += len(step_indices)
                    progress.rollouts += sum(m.rollout_count for m in step_metrics)
                progress.active_tokens += total_active_tokens
                progress.active_groups += sum(m.active_groups for m in step_metrics)
                progress.skipped_zero_var_groups += sum(
                    m.skipped_zero_var_groups for m in step_metrics
                )
                progress.update_seconds += step_elapsed
                progress.peak_allocated_bytes = max(
                    progress.peak_allocated_bytes, peak_alloc
                )
                progress.peak_reserved_bytes = max(
                    progress.peak_reserved_bytes, peak_resv
                )

                record = _aggregate_step_record(
                    step=step_num,
                    epoch=epoch_num,
                    metrics_list=step_metrics,
                    grad_norm=grad_norm,
                    optimizer_stepped=optimizer_stepped,
                    lr=current_lr,
                    step_seconds=step_elapsed,
                    peak_allocated_bytes=peak_alloc,
                    peak_reserved_bytes=peak_resv,
                )
                record["round_number"] = round_number
                record["ppo_epoch"] = ppo_ep
                if ppo_ep == 1 and start == 0:
                    record["precompute_seconds"] = round(precompute_seconds, 2)

                with updates_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    fh.flush()

                if (
                    ppo_ep == 1
                    and sample_log_every > 0
                    and (step_num % sample_log_every == 0 or step_num == 1)
                ):
                    with samples_path.open("a", encoding="utf-8") as sfh:
                        for s_idx in step_indices[:2]:
                            sfh.write(
                                json.dumps(
                                    _format_sample_record(
                                        step_num, epoch_num, scored_by_idx[s_idx]
                                    ),
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                        sfh.flush()

                print(
                    f"[r{round_number} ppo{ppo_ep} step {step_num}/{total_steps} ep={epoch_num}] "
                    f"R={record['reward_mean']:.3f}±{record['reward_std']:.3f} "
                    f"exact={record['exact_acc']:.3f} think={record['think_closed_rate']:.2f} "
                    f"reason={record['has_reasoning_rate']:.2f} fmt={record['format_valid_rate']:.2f} "
                    f"trunc={record['truncated_rate']:.2f} tok={record['avg_completion_tokens']:.0f} "
                    f"zvar={record['zero_var_group_rate']:.2f} kl={record['kl_mean']:.4f} "
                    f"clip={record['clip_frac']:.3f} gn={grad_norm:.3f} "
                    f"t={step_elapsed:.1f}s mem={peak_alloc / (1024**3):.1f}GB",
                    flush=True,
                )

    # 5. Save round/epoch checkpoint and advance round_state.json atomically.
    ckpt_name = (
        f"epoch-{epoch_num:02d}" if is_epoch_end else f"round-{round_number:04d}"
    )
    ckpt_dir = checkpoints_dir / ckpt_name
    save_checkpoint(ckpt_dir, model, optimizer, scheduler, identity, asdict(progress))

    prev_epoch_done = 0
    state_path = output / "round_state.json"
    if state_path.is_file():
        prev_epoch_done = int(
            json.loads(state_path.read_text(encoding="utf-8")).get(
                "latest_epoch_completed", 0
            )
        )
    round_state = {
        "schema_version": "event_vlm.grpo_round_state.v1",
        "completed_rounds": round_number,
        "next_round_index": round_index + 1,
        "total_rounds": total_rounds,
        "total_steps": total_steps,
        "latest_step": progress.step,
        "latest_epoch_completed": epoch_num if is_epoch_end else prev_epoch_done,
        "schedule_completed": is_last_round,
        "latest_checkpoint": str(ckpt_dir),
        "latest_adapter": str(ckpt_dir / "adapter"),
        "round_seconds": round(monotonic() - started, 2),
        "precompute_seconds": round(precompute_seconds, 2),
    }
    write_json_atomic(state_path, round_state)

    should_publish_ckpt = (
        is_epoch_end
        or is_last_round
        or (drive_sync_every_rounds > 0 and round_number % drive_sync_every_rounds == 0)
    )
    if store is not None:
        extra = (updates_path, samples_path, output / "run.json", state_path)
        if should_publish_ckpt:
            _publish_checkpoint(ckpt_dir, store=store, extra_files=extra)
        else:
            for path in extra:
                if path.is_file():
                    store.publish_file(path)

    return round_state
