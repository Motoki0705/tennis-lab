"""Fine-tune the pinned M4 adapter on the verified A1 training partition."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from src.tasks.event_vlm.sft.adapters import EncodedChat, ModelAdapter
from src.tasks.event_vlm.sft.chat import prepare_chat
from src.utils.artifact_store.rclone import RcloneArtifactStore
from src.utils.io import write_json_atomic

from .bundle import SOURCE_SHA256, load_train_release, training_rows
from .checkpoint import (
    ADAPTER_CONFIG,
    ADAPTER_WEIGHTS,
    STATE,
    read_checkpoint,
    restore_training_state,
    save_checkpoint,
)
from .config import TrainingConfig
from .loop import epoch_order, make_optimizer, train_update
from .model import MODEL, load_model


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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "data-root", "cache", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--precision", choices=("bf16", "nf4"), default="bf16")
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--drive-output", help="Write checkpoints and logs to this rclone URI"
    )
    parser.add_argument("--segment-seconds", type=int, default=36000)
    parser.add_argument("--smoke-examples", type=int)
    parser.add_argument("--checkpoint-at-step", type=int)
    parser.add_argument("--stop-after-step", type=int)
    return parser.parse_args()


def main() -> None:
    started = monotonic()
    args = _parse_args()
    cfg = TrainingConfig.model_validate_json(args.config.read_bytes())
    if not 1 <= args.segment_seconds <= 36000:
        raise ValueError("A training segment must allow at most 10 hours of updates")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires one visible BF16-capable CUDA device")
    release = load_train_release(args.data_root, args.manifest_sha256)
    rows = training_rows(release)
    if args.smoke_examples is not None:
        if not 1 <= args.smoke_examples < len(rows):
            raise ValueError("Smoke size must be smaller than the full train partition")
        indices = epoch_order(len(rows), cfg.seed, 0)[: args.smoke_examples]
        rows = [rows[index] for index in indices]
    updates_per_epoch = math.ceil(len(rows) / cfg.gradient_accumulation)
    total_steps = updates_per_epoch * cfg.epochs
    end_step = total_steps if args.stop_after_step is None else args.stop_after_step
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
    if args.precision == "nf4":
        versions["bitsandbytes"] = version("bitsandbytes")
    identity = {
        "git_commit": args.commit,
        "model": MODEL.repo_id,
        "revision": MODEL.revision,
        "variant": "a1",
        "precision": args.precision,
        "config": cfg.model_dump(),
        "source_manifest_sha256": SOURCE_SHA256,
        "train_manifest_sha256": args.manifest_sha256,
        "examples_per_epoch": len(rows),
        "total_steps": total_steps,
        "versions": versions,
    }
    resume = args.resume
    progress = Progress(**read_checkpoint(resume, identity)) if resume else Progress()
    if progress.step >= end_step:
        raise ValueError("No optimizer update remains in this segment")
    if (
        args.checkpoint_at_step is not None
        and not progress.step < args.checkpoint_at_step <= end_step
    ):
        raise ValueError(
            "The explicit checkpoint step is outside this segment's schedule"
        )

    output: Path = args.output
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    store = None
    if args.drive_output:
        remote, root = args.drive_output.split(":", maxsplit=1)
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

    adapter = ModelAdapter.load("M4", args.cache)
    model, targets = load_model(args.cache, cfg, args.precision, resume)
    model.train()
    model.get_base_model().model.visual.eval()
    optimizer, scheduler = make_optimizer(model, cfg, total_steps)
    if resume is not None:
        restore_training_state(resume, optimizer, scheduler)

    def encode(index: int) -> EncodedChat:
        row = rows[index]
        chat = prepare_chat(row, "a1", for_training=True)
        return adapter.encode(
            chat, release.media_root(row, for_training=True), max_length=cfg.max_length
        )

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
    if store is not None:
        store.publish_file(run_file)

    last_checkpoint = monotonic()
    longest_update = 0.0
    longest_save = 0.0
    for epoch in range(progress.step // updates_per_epoch, cfg.epochs):
        order = epoch_order(len(rows), cfg.seed, epoch)
        for batch in range(progress.step % updates_per_epoch, updates_per_epoch):
            offset = batch * cfg.gradient_accumulation
            indices = order[offset : offset + cfg.gradient_accumulation]
            lr = float(optimizer.param_groups[0]["lr"])
            before_update = monotonic()
            update = train_update(model, optimizer, scheduler, indices, encode, device)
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
                or now - started + longest_update >= args.segment_seconds
            )
            periodic = (
                now - last_checkpoint + longest_update + longest_save
                >= cfg.checkpoint_every_seconds
            )
            if not (
                epoch_end
                or stop
                or periodic
                or progress.step == args.checkpoint_at_step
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
            longest_save = max(longest_save, saved_at - now)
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
                        "attempt_seconds": monotonic() - started,
                        "schedule_completed": progress.step == total_steps,
                        "checkpoint": name,
                    },
                )
                if store is not None:
                    store.publish_file(summary_file)
                return


if __name__ == "__main__":
    main()
