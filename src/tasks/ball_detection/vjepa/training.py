"""Train the decoder for a fixed number of updates and keep the last weights.

There is no validation, checkpoint selection or resume: an interrupted run
starts again in a new output directory.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import psutil  # type: ignore[import-untyped]
import torch
from torch import Tensor

from src.tasks.ball_detection.checkpoints.temporal import save_torch
from src.tasks.ball_detection.training.heatmap_objective import heatmap_objective
from src.tasks.ball_detection.vjepa.decoder import (
    DecoderConfig,
    VJEPABallDecoder,
    decode_logits,
    decoder_payload,
)
from src.tasks.ball_detection.vjepa.features import FeatureFile, FeaturePins
from src.tasks.ball_detection.vjepa.mixing import (
    MixingBuffer,
    Pairs,
    chunk_order,
    draw,
    load_chunk,
    plan_chunks,
    read_ahead,
    require_host_memory,
)
from src.tasks.ball_detection.vjepa.targets import PairTargets, summary
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json
from src.utils.resource_guard import GIB

RUN_SCHEMA = "ball_vjepa_training.v1"
WEIGHTS = "decoder.pt"


def warmup_cosine(update: int, *, updates: int, warmup: int, minimum: float) -> float:
    """Share of the maximum rate at a zero-based update: linear warmup, then cosine to the last one."""
    if update < warmup:
        return (update + 1) / warmup
    progress = (update - warmup) / max(updates - 1 - warmup, 1)
    return minimum + (1 - minimum) * (1 + math.cos(math.pi * progress)) / 2


@dataclass(frozen=True)
class TrainingConfig:
    """The E002 recipe of #4894. A pair is one V-JEPA time step."""

    seed: int
    updates: int = 3200
    batch_pairs: int = 64
    buffer_pairs: int = 3072
    chunk_pairs: int = 16
    prefetch_chunks: int = 2
    memory_reserve_gib: float = 6.0
    learning_rate: float = 3e-4
    warmup_updates: int = 160
    minimum_lr_ratio: float = 0.01
    weight_decay: float = 0.01
    gradient_clip: float = 1.0
    sigma_ratio: float = 0.012
    gamma: float = 2.0
    decoder_channels: int = 128

    def __post_init__(self) -> None:
        counts = ("updates", "batch_pairs", "buffer_pairs", "chunk_pairs", "prefetch_chunks", "decoder_channels")
        positive = ("learning_rate", "gradient_clip", "sigma_ratio")
        nonnegative = ("memory_reserve_gib", "weight_decay", "gamma")
        if (
            min(getattr(self, name) for name in counts) < 1
            or not all(0 < getattr(self, name) < math.inf for name in positive)
            or not all(0 <= getattr(self, name) < math.inf for name in nonnegative)
            or not 0 <= self.minimum_lr_ratio <= 1
            or not 0 <= self.seed < 2**32
        ):
            raise ValueError(f"Invalid training configuration: {self}")
        if not 0 <= self.warmup_updates < self.updates:
            raise ValueError("Warmup must be shorter than the run")
        if max(self.batch_pairs, self.chunk_pairs) > self.buffer_pairs:
            raise ValueError("The mixing buffer must hold a batch and a chunk")

    def lr(self, update: int) -> float:
        return self.learning_rate * warmup_cosine(
            update, updates=self.updates, warmup=self.warmup_updates, minimum=self.minimum_lr_ratio
        )


def observed_loss(logits: Tensor, pairs: Pairs, config: TrainingConfig) -> Tensor:
    """The shared heatmap objective over observed frames; the others are never taught as absent."""
    loss, _ = heatmap_objective(
        logits, dict(uv=pairs.uv, position_valid=pairs.valid, heatmap_valid=pairs.valid),
        sigma_ratio=config.sigma_ratio, gamma=config.gamma,
    )
    return loss


def process_seconds() -> float:
    """Age of this process: how long the job has held its place on the GPU."""
    return time.time() - float(psutil.Process().create_time())


def train_decoder(
    files: Sequence[FeatureFile],
    targets: Sequence[PairTargets],
    config: TrainingConfig,
    *,
    pins: FeaturePins,
    output: Path,
    device: torch.device,
    provenance: dict[str, Any],
    stop_after_update: int | None = None,
) -> dict[str, Any]:
    """Run the recipe, or only its first ``stop_after_update`` updates as a trial.

    A trial follows the same order, schedule and memory use, and saves its
    measurements without weights.
    """
    planned = config.updates if stop_after_update is None else stop_after_update
    if not 1 <= planned <= config.updates:
        raise ValueError("A trial must stop within the configured updates")
    chunks = plan_chunks(targets, config.chunk_pairs)
    usable = sum(len(chunk.pairs) for chunk in chunks)
    if config.buffer_pairs > usable:
        raise ValueError(f"The mixing buffer ({config.buffer_pairs}) exceeds the {usable} pairs with a teacher")
    shape = files[0].shape[1:]
    if any(file.shape[1:] != shape for file in files) or len(files) != len(targets):
        raise ValueError("Every view needs features of one layout and its own targets")
    memory = require_host_memory(
        # In flight: finished or running reads, the chunk being inserted, and the batch.
        pairs=config.buffer_pairs + (config.prefetch_chunks + 1) * config.chunk_pairs + config.batch_pairs,
        pair_bytes=files[0].pair_bytes,
        reserve_bytes=int(config.memory_reserve_gib * GIB),
    )
    output.mkdir(parents=True)
    torch.manual_seed(config.seed)
    height, width, channels = shape
    model = VJEPABallDecoder(DecoderConfig((height, width), channels, config.decoder_channels)).to(device)
    recipe = dict(
        schema=RUN_SCHEMA, config=asdict(config), features=asdict(pins), data=summary(targets),
        chunks=len(chunks), device=str(device), precision="bf16" if device.type == "cuda" else "fp32",
        parameters=sum(p.numel() for p in model.parameters()),
        untrained_parameters=model.untrained_parameters,
        host_memory=memory, stop_after_update=stop_after_update, torch=str(torch.__version__),
        provenance=provenance,
    )
    save_json(recipe, output / "run.json")
    print(json.dumps(recipe), flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    buffer = MixingBuffer(config.buffer_pairs, shape)
    batch = torch.empty((config.batch_pairs, *shape), dtype=torch.bfloat16, pin_memory=device.type == "cuda")
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    rows: list[dict[str, float]] = []
    reads = read_ahead(
        lambda chunk: load_chunk(chunk, files, targets), chunk_order(chunks, config.seed),
        config.prefetch_chunks,
    )
    setup_seconds, started = process_seconds(), time.perf_counter()
    try:
        while not buffer.full:
            buffer.insert(next(reads))
        fill_seconds = time.perf_counter() - started
        print(json.dumps(dict(setup_seconds=setup_seconds, fill_seconds=fill_seconds)), flush=True)
        model.train()
        with (output / "train.jsonl").open("w") as log:
            for update in range(planned):
                start = time.perf_counter()
                fresh = next(reads)
                read = time.perf_counter()
                buffer.insert(fresh)
                pairs = buffer.take(
                    draw(config.seed, update, buffer=config.buffer_pairs, batch=config.batch_pairs),
                    features=batch,
                )
                mixed = time.perf_counter()
                logits = decode_logits(model, pairs.features, device)
                loss = observed_loss(logits, pairs, config)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config.gradient_clip, error_if_nonfinite=True
                )
                for group in optimizer.param_groups:
                    group["lr"] = config.lr(update)
                optimizer.step()
                if cuda:
                    torch.cuda.synchronize(device)
                row = dict(
                    update=update + 1, loss=loss.item(), learning_rate=config.lr(update),
                    gradient_norm=norm.item(), new_pairs=len(fresh.valid),
                    teacher_points=int(pairs.valid.sum()), seconds=time.perf_counter() - start,
                    data_wait_seconds=read - start, mixing_seconds=mixed - read,
                )
                rows.append(row)
                log.write(json.dumps(row) + "\n")
                log.flush()
                if row["update"] % 50 == 0 or row["update"] == planned:
                    print(json.dumps(row), flush=True)
    finally:
        reads.close()
    result = _measurements(rows, config)
    result.update(
        complete=stop_after_update is None, setup_seconds=setup_seconds, fill_seconds=fill_seconds,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
        peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(device) if cuda else None,
    )
    if stop_after_update is None:
        training = dict(update=planned, recipe=recipe)
        save_torch(output / WEIGHTS, decoder_payload(model, pins, training))
        result["weights"] = dict(path=WEIGHTS, sha256=file_sha256(output / WEIGHTS))
    else:
        result["projected_run_seconds"] = (
            setup_seconds + fill_seconds + config.updates * result["steady_seconds_per_update"]
        )
    result["process_seconds"] = process_seconds()
    save_json(result, output / "summary.json")
    return result


def _measurements(rows: Sequence[dict[str, float]], config: TrainingConfig) -> dict[str, Any]:
    """Train loss and time only. The steady part leaves out the first half of the updates."""

    def total(name: str, part: Sequence[dict[str, float]]) -> float:
        return sum(row[name] for row in part)

    steady, edge = rows[len(rows) // 2:], max(1, len(rows) // 10)
    return dict(
        updates=len(rows), planned_updates=config.updates,
        update_seconds=total("seconds", rows),
        seconds_per_update=statistics.fmean(row["seconds"] for row in rows),
        steady_seconds_per_update=statistics.fmean(row["seconds"] for row in steady),
        data_wait_ratio=total("data_wait_seconds", rows) / total("seconds", rows),
        steady_data_wait_ratio=total("data_wait_seconds", steady) / total("seconds", steady),
        mixing_ratio=total("mixing_seconds", rows) / total("seconds", rows),
        new_pairs_per_update=statistics.fmean(row["new_pairs"] for row in rows),
        first_loss=statistics.fmean(row["loss"] for row in rows[:edge]),
        last_loss=statistics.fmean(row["loss"] for row in rows[-edge:]),
    )
