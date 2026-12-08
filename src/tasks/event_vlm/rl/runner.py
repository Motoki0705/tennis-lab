"""Resumable thinking-mode GRPO training loop for Event VLM."""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from time import monotonic
from typing import Any

import numpy as np
import torch
from torch import nn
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
from src.utils.io import write_json_atomic

from .config import GrpoConfig
from .dataset import (
    NON_THINK_SUFFIX_TEXT,
    THINK_SUFFIX_TEXT,
    MixedRlDataset,
)
from .grpo import (
    GroupRollout,
    PromptUpdateMetrics,
    accumulate_group_gradients,
    encode_prompt_video_once,
    generate_group_rollouts,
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
    count = dataset_len if smoke_examples is None else min(dataset_len, smoke_examples)
    schedule: list[tuple[int, list[int]]] = []
    for epoch in range(1, cfg.epochs + 1):
        order = epoch_order(count, cfg.seed, epoch)
        for start in range(0, len(order), cfg.prompts_per_step):
            schedule.append((epoch, order[start : start + cfg.prompts_per_step]))
    return schedule


def _format_sample_record(
    step: int, epoch: int, rollout: GroupRollout
) -> dict[str, Any]:
    ordered = sorted(rollout.candidates, key=lambda c: c.breakdown.reward)
    worst = ordered[0]
    best = ordered[-1]
    return {
        "step": step,
        "epoch": epoch,
        "example_id": rollout.item.example_id,
        "source_kind": rollout.item.target.source_kind,
        "question_type": rollout.item.target.question_type,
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
