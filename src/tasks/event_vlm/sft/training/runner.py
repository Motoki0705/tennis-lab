"""Fine-tune a pinned adapter on the verified A1 training partition."""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import asdict, dataclass
from functools import partial
from importlib.metadata import version
from itertools import chain, islice
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.utils.artifact_store.rclone import RcloneArtifactStore
from src.utils.io import write_json_atomic

from .batches import collate_chats, micro_batches
from .bundle import SOURCE_SHA256, load_train_release, training_rows
from .checkpoint import (
    ADAPTER_CONFIG,
    ADAPTER_WEIGHTS,
    STATE,
    read_checkpoint,
    restore_training_state,
    save_checkpoint,
)
from .config import TrainingConfig, training_model_spec
from .loop import epoch_order, make_optimizer, train_update
from .mixed import MixedPreparedInputs
from .model import linear_kernel_bindings, load_model
from .prepared import PreparedInputs
from .text import AnswerFormat


@dataclass
class Progress:
    step: int = 0
    examples: int = 0
    tokens: int = 0
    supervised_tokens: int = 0
    visual_tokens: int = 0
    update_seconds: float = 0.0
    peak_allocated_bytes: int = 0
    peak_reserved_bytes: int = 0


def train(
    *,
    cfg: TrainingConfig,
    data_root: Path,
    prepared_root: Path,
    prepared_sha256: str,
    answer_format: AnswerFormat,
    cache: Path,
    output: Path,
    manifest_sha256: str,
    commit: str,
    precision: str,
    resume: Path | None,
    drive_output: str | None,
    segment_seconds: int,
    smoke_examples: int | None,
    checkpoint_at_step: int | None,
    stop_after_step: int | None,
    micro_batch: int,
    checkpointing: str,
    attention: str,
    reference_kernels: bool,
    data_workers: int,
    mixed_mode: bool = False,
) -> None:
    started = monotonic()
    spec = training_model_spec(cfg.model)
    if (mixed_mode or smoke_examples is None) and answer_format != "tool_call":
        raise ValueError("Full A1 training requires the shared tool-call format")
    if not 1 <= segment_seconds <= 36000:
        raise ValueError("A training segment must allow at most 10 hours of updates")
    if not 1 <= micro_batch <= cfg.gradient_accumulation or data_workers < 1:
        raise ValueError(
            "Use a positive micro-batch within the effective batch and at least one loader worker"
        )
    dataset: PreparedInputs | MixedPreparedInputs
    if mixed_mode:
        dataset = MixedPreparedInputs(
            prepared_root,
            prepared_sha256,
            cfg.max_length,
            a1_train_manifest_sha256=manifest_sha256,
            model=cfg.model,
        )
        manifest_sha256 = dataset.manifest["a1_train_manifest_sha256"]
    else:
        release = load_train_release(data_root, manifest_sha256)
        rows = training_rows(release)
        dataset = PreparedInputs(
            prepared_root,
            prepared_sha256,
            manifest_sha256,
            [row.candidate.candidate_id for row in rows],
            cfg.max_length,
            model=cfg.model,
            answer_format=answer_format,
        )
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires one visible BF16-capable CUDA device")
    lengths = [entry.tokens.total for entry in dataset.entries]
    population = list(range(len(dataset)))
    if smoke_examples is not None:
        if not 1 <= smoke_examples < len(dataset):
            raise ValueError("Smoke size must be smaller than the full train partition")
        population = epoch_order(len(dataset), cfg.seed, 0)[:smoke_examples]
    updates_per_epoch = math.ceil(len(population) / cfg.gradient_accumulation)
    total_steps = updates_per_epoch * cfg.epochs
    end_step = total_steps if stop_after_step is None else stop_after_step
    if not 1 <= end_step <= total_steps:
        raise ValueError("Stop step is outside the training schedule")

    versions = {
        name: version(name)
        for name in (
            "torch",
            "transformers",
            "peft",
            "accelerate",
            "numpy",
            "tokenizers",
            "huggingface-hub",
        )
    }
    if precision == "nf4":
        versions["bitsandbytes"] = version("bitsandbytes")
    if not reference_kernels:
        versions.update(
            {
                name: version(name)
                for name in (
                    "flash-linear-attention",
                    "fla-core",
                    "causal-conv1d",
                    "triton",
                )
            }
        )
    if attention == "flash_attention_2":
        versions["flash-attn"] = version("flash-attn")
        # Transformers controls the FlashAttention backward kernel separately
        # from PyTorch's deterministic-algorithm setting.
        os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "1"
    kernels = linear_kernel_bindings(reference=reference_kernels)
    identity = {
        "git_commit": commit,
        "model": spec.repo_id,
        "revision": spec.revision,
        "variant": "mixed_a1_db_qa" if mixed_mode else "a1",
        "answer_format": answer_format,
        "precision": precision,
        "config": cfg.model_dump(exclude={"model"}),
        "source_manifest_sha256": SOURCE_SHA256,
        "train_manifest_sha256": manifest_sha256,
        "prepared_manifest_sha256": prepared_sha256,
        "examples_per_epoch": len(population),
        "total_steps": total_steps,
        "micro_batch": micro_batch,
        "checkpointing": checkpointing,
        "attention": attention,
        "linear_kernels": kernels,
        "versions": versions,
    }
    if attention == "flash_attention_2":
        identity["flash_attention_deterministic"] = True
    progress = Progress(**read_checkpoint(resume, identity)) if resume else Progress()
    if progress.step >= end_step:
        raise ValueError("No optimizer update remains in this segment")
    if (
        checkpoint_at_step is not None
        and not progress.step < checkpoint_at_step <= end_step
    ):
        raise ValueError(
            "The explicit checkpoint step is outside this segment's schedule"
        )

    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    store = None
    if drive_output is not None:
        remote, root = drive_output.split(":", maxsplit=1)
        store = RcloneArtifactStore(
            output,
            remote=remote,
            remote_root=root,
            config_path=Path(os.environ["RCLONE_CONFIG"]),
            timeout_seconds=600,
        )
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)

    model, targets = load_model(
        cache, cfg, precision, resume, attention=attention, checkpointing=checkpointing
    )
    model.train()
    base_model = model.get_base_model()
    base_model.model.visual.eval()
    optimizer, scheduler = make_optimizer(model, cfg, total_steps)
    if resume is not None:
        restore_training_state(resume, optimizer, scheduler)

    run_file = output / "run.json"
    metrics_file = output / "updates.jsonl"
    run = {
        **identity,
        "device": torch.cuda.get_device_name(device),
        "lsf_job_id": os.environ.get("LSB_JOBID"),
        "resumed_at_step": progress.step if resume else None,
        "lora_targets": targets,
        "trainable_parameters": sum(
            param.numel() for param in model.parameters() if param.requires_grad
        ),
    }
    write_json_atomic(run_file, run)
    print(
        json.dumps(
            {"linear_kernels": kernels, "attention": attention, "versions": versions}
        ),
        flush=True,
    )
    if store is not None:
        store.publish_file(run_file)

    last_checkpoint = monotonic()
    longest_update = 0.0
    longest_save = 0.0
    checkpoint_seconds = 0.0
    for epoch in range(progress.step // updates_per_epoch, cfg.epochs):
        order = [
            population[index] for index in epoch_order(len(population), cfg.seed, epoch)
        ]
        groups = micro_batches(order, lengths, cfg.gradient_accumulation, micro_batch)
        start = progress.step % updates_per_epoch
        remaining = groups[start : start + end_step - progress.step]
        loader = iter(
            DataLoader(
                dataset,
                batch_sampler=list(chain.from_iterable(remaining)),
                collate_fn=partial(collate_chats, pad_token_id=dataset.pad_token_id),
                num_workers=data_workers,
                multiprocessing_context="spawn",
                pin_memory=True,
                prefetch_factor=2,
                generator=torch.Generator().manual_seed(cfg.seed + epoch),
            )
        )
        for batch, group in enumerate(remaining, start=start):
            lr = float(optimizer.param_groups[0]["lr"])
            before_update = monotonic()
            update = train_update(
                base_model, optimizer, scheduler, islice(loader, len(group)), device
            )
            torch.cuda.synchronize(device)
            elapsed = monotonic() - before_update
            longest_update = max(longest_update, elapsed)
            progress.step += 1
            progress.examples += update.examples
            progress.tokens += update.tokens
            progress.supervised_tokens += update.supervised_tokens
            progress.visual_tokens += update.visual_tokens
            progress.update_seconds += elapsed
            progress.peak_allocated_bytes = max(
                progress.peak_allocated_bytes, torch.cuda.max_memory_allocated(device)
            )
            progress.peak_reserved_bytes = max(
                progress.peak_reserved_bytes, torch.cuda.max_memory_reserved(device)
            )
            metrics = {
                "step": progress.step,
                "epoch": epoch + 1,
                "learning_rate": lr,
                "update_seconds": elapsed,
                **asdict(update),
            }
            with metrics_file.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(metrics, allow_nan=False) + "\n")
            print(json.dumps(metrics, allow_nan=False), flush=True)

            now = monotonic()
            epoch_end = batch == updates_per_epoch - 1
            stop = (
                progress.step == end_step
                or now - started + longest_update >= segment_seconds
            )
            periodic = (
                now - last_checkpoint + longest_update + longest_save
                >= cfg.checkpoint_every_seconds
            )
            if not (
                epoch_end or stop or periodic or progress.step == checkpoint_at_step
            ):
                continue
            name = (
                f"epoch-{epoch + 1:02d}" if epoch_end else f"step-{progress.step:06d}"
            )
            directory = output / "checkpoints" / name
            save_checkpoint(
                directory, model, optimizer, scheduler, identity, asdict(progress)
            )
            if store is not None:
                for path in (ADAPTER_WEIGHTS, ADAPTER_CONFIG, STATE, "checkpoint.json"):
                    store.publish_file(directory / path)
                store.publish_file(metrics_file)
            saved_at = monotonic()
            save_seconds = saved_at - now
            checkpoint_seconds += save_seconds
            longest_save = max(longest_save, save_seconds)
            print(
                json.dumps({"checkpoint": name, "save_seconds": save_seconds}),
                flush=True,
            )
            if saved_at - last_checkpoint > 1800:
                raise RuntimeError(
                    "Checkpoint interval exceeded 30 minutes at the optimizer boundary"
                )
            last_checkpoint = saved_at
            if stop:
                summary_file = output / "summary.json"
                write_json_atomic(
                    summary_file,
                    {
                        **asdict(progress),
                        "examples_per_second": progress.examples
                        / progress.update_seconds,
                        "tokens_per_second": progress.tokens / progress.update_seconds,
                        "attempt_checkpoint_seconds": checkpoint_seconds,
                        "attempt_seconds": monotonic() - started,
                        "schedule_completed": progress.step == total_steps,
                        "checkpoint": name,
                    },
                )
                if store is not None:
                    store.publish_file(summary_file)
                return
