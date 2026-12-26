"""Train both arms in one process on the same frames, with one pass of the frozen CNN.

Each update reads one second of one view, adds its V-JEPA and CNN features to
the mixing buffer and draws the same frames for both arms. The arms share no
trainable parameter: each has its own loss, gradient clip and optimizer. There
is no augmentation, validation, checkpoint selection or resume.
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

import torch
from torch import Tensor

from src.tasks.ball_detection.checkpoints.temporal import save_torch
from src.tasks.ball_detection.training.runtime.compilation import (
    compile_coordinate_model,
    coordinate_compile_scope,
)
from src.tasks.ball_detection.training.temporal.packs import supervised_loss_sum
from src.tasks.ball_detection.vjepa.features import FeatureFile, FeaturePins
from src.tasks.ball_detection.vjepa.fusion.cnn import FrozenCNN
from src.tasks.ball_detection.vjepa.fusion.data import (
    FrameBatch,
    FusionBuffer,
    TrainingView,
    decode_images,
    frame_bytes,
    image_decoder,
    read_chunk,
)
from src.tasks.ball_detection.vjepa.fusion.decoder import (
    AdapterConfig,
    ArmDecoder,
    arm_logits,
    arms_payload,
    build_arms,
)
from src.tasks.ball_detection.vjepa.grid import PAIR
from src.tasks.ball_detection.vjepa.mixing import (
    chunk_order,
    plan_chunks,
    read_ahead,
    require_host_memory,
)
from src.tasks.ball_detection.vjepa.targets import summary
from src.tasks.ball_detection.vjepa.training import process_seconds, warmup_cosine
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json
from src.utils.resource_guard import GIB

RUN_SCHEMA = "ball_vjepa_fusion_training.v1"
WEIGHTS = "arms.pt"


@dataclass(frozen=True)
class FusionConfig:
    """The E006 recipe of #4894."""

    seed: int
    updates: int
    batch_frames: int = 128
    microbatch_frames: int = 32
    buffer_pairs: int = 1536
    chunk_pairs: int = 16
    prefetch_chunks: int = 2
    memory_reserve_gib: float = 5.0
    decoder_learning_rate: float = 7.4e-5
    adapter_learning_rate: float = 3e-4
    warmup_ratio: float = 0.05
    minimum_lr_ratio: float = 0.01
    weight_decay: float = 0.01
    gradient_clip: float = 1.0
    sigma_ratio: float = 0.012
    gamma: float = 2.0
    adapter_width: int = 256

    def __post_init__(self) -> None:
        counts = ("updates", "batch_frames", "microbatch_frames", "buffer_pairs", "chunk_pairs",
                  "prefetch_chunks", "adapter_width")
        positive = ("decoder_learning_rate", "adapter_learning_rate", "gradient_clip", "sigma_ratio")
        nonnegative = ("memory_reserve_gib", "weight_decay", "gamma")
        if (
            min(getattr(self, name) for name in counts) < 1
            or not all(0 < getattr(self, name) < math.inf for name in positive)
            or not all(0 <= getattr(self, name) < math.inf for name in nonnegative)
            or not 0 <= self.minimum_lr_ratio <= 1
            or not 0 <= self.warmup_ratio < 1
            or not 0 <= self.seed < 2**32
        ):
            raise ValueError(f"Invalid training configuration: {self}")
        if self.batch_frames % self.microbatch_frames:
            # Compiled decoders take one shape.
            raise ValueError("The batch must be a multiple of the microbatch")
        if max(self.batch_frames, self.chunk_pairs) > self.buffer_pairs:
            # Every pair has a teacher in at least one of its two frames.
            raise ValueError("The mixing buffer must hold a chunk and a batch of different frames")

    def lr_scale(self, update: int) -> float:
        """Share of the maximum rate at the zero-based update, for every parameter group."""
        scale: float = warmup_cosine(
            update, updates=self.updates, warmup=round(self.warmup_ratio * self.updates),
            minimum=self.minimum_lr_ratio,
        )
        return scale


class ArmTrainer:
    """One arm with its optimizer. The adapter is clipped apart from the decoder.

    So the decoder follows the same rule in both arms, whatever the size of the
    gradient of the adapter.
    """

    def __init__(self, name: str, arm: ArmDecoder, config: FusionConfig) -> None:
        self.name, self.arm, self.config = name, arm, config
        self.groups = dict(decoder=[*arm.decoder.parameters(), *arm.head.parameters()])
        self.rates = dict(decoder=config.decoder_learning_rate)
        if arm.adapter is not None:
            self.groups["adapter"] = list(arm.adapter.parameters())
            self.rates["adapter"] = config.adapter_learning_rate
        self.optimizer = torch.optim.AdamW(
            [dict(params=parameters, lr=self.rates[group]) for group, parameters in self.groups.items()],
            weight_decay=config.weight_decay,
        )
        self.loss: Tensor | float = 0.0

    def start(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        self.loss = 0.0

    def backward(self, part: FrameBatch, total: int, device: torch.device) -> None:
        """Add the gradient of one microbatch; the loss is the mean over ``total`` frames."""
        adapted = self.arm.adapter is not None
        with coordinate_compile_scope(self.arm):
            logits = arm_logits(
                self.arm, part.levels, part.saved if adapted else None, part.second if adapted else None, device
            )
            seen = torch.ones((1, len(part.uv)), dtype=torch.bool, device=device)
            loss, _ = supervised_loss_sum(
                logits[None], dict(uv=part.uv[None], position_valid=seen, heatmap_valid=seen),
                sigma_ratio=self.config.sigma_ratio, gamma=self.config.gamma,
            )
            (loss / total).backward()
        self.loss = self.loss + loss.detach() / total

    def step(self, update: int) -> dict[str, float]:
        scale = self.config.lr_scale(update)
        norms = {
            group: torch.nn.utils.clip_grad_norm_(parameters, self.config.gradient_clip, error_if_nonfinite=True)
            for group, parameters in self.groups.items()
        }
        for group, rate in zip(self.optimizer.param_groups, self.rates.values(), strict=True):
            group["lr"] = rate * scale
        self.optimizer.step()
        return {
            f"{self.name}_loss": float(self.loss),
            **{f"{self.name}_{group}_gradient_norm": norm.item() for group, norm in norms.items()},
        }


def train_update(
    trainers: Sequence[ArmTrainer], batch: FrameBatch, config: FusionConfig, update: int, device: torch.device
) -> dict[str, float]:
    """One optimizer step of every arm on the same frames."""
    for trainer in trainers:
        trainer.start()
    for part in batch.split(config.microbatch_frames):
        moved = FrameBatch(
            tuple(level.to(device, non_blocking=True) for level in part.levels),
            part.saved.to(device, non_blocking=True), part.second.to(device), part.uv.to(device),
        )
        for trainer in trainers:
            trainer.backward(moved, len(batch.uv), device)
    row: dict[str, float] = {}
    for trainer in trainers:
        row.update(trainer.step(update))
    return row


@dataclass(frozen=True)
class Budget:
    """The rule that fixes the number of updates from the measured time alone."""

    uses_per_point: float
    seconds: float  # process time of one seed

    def updates(self, *, points: int, batch: int, start_up: float, per_update: float) -> dict[str, int]:
        wanted = math.ceil(self.uses_per_point * points / batch)
        possible = math.floor((self.seconds - start_up) / per_update)
        return dict(updates_for_uses=wanted, updates_in_time=possible, updates_by_rule=min(wanted, possible))


def train_arms(
    cnn: FrozenCNN,
    files: Sequence[FeatureFile],
    views: Sequence[TrainingView],
    config: FusionConfig,
    *,
    pins: FeaturePins,
    output: Path,
    compile_mode: str,
    provenance: dict[str, Any],
    trial: tuple[int, Budget] | None = None,
) -> dict[str, Any]:
    """Run the recipe, or measure its first updates.

    A trial is ``(updates to run, budget)``. It follows the same order, schedule
    and memory use, saves no weights and reports the number of updates that the
    budget allows.
    """
    planned = config.updates if trial is None else trial[0]
    if not 1 <= planned <= config.updates:
        raise ValueError("A trial must stop within the configured updates")
    device, cuda = cnn.device, cnn.device.type == "cuda"
    chunks = plan_chunks([view.targets for view in views], config.chunk_pairs)
    usable = sum(len(chunk.pairs) for chunk in chunks)
    if config.buffer_pairs > usable:
        raise ValueError(f"The mixing buffer ({config.buffer_pairs}) exceeds the {usable} pairs with a teacher")
    grid = files[0].shape[1:]
    if any(file.shape[1:] != grid for file in files) or len(files) != len(views):
        raise ValueError("Every view needs features of one layout and its own targets")
    cnn_bytes = frame_bytes(cnn.level_shapes)
    # In flight: finished or running reads, the chunk being inserted, and the batch.
    waiting = (config.prefetch_chunks + 1) * config.chunk_pairs
    memory = require_host_memory(
        pairs=config.buffer_pairs, pair_bytes=files[0].pair_bytes + PAIR * cnn_bytes,
        reserve_bytes=int(config.memory_reserve_gib * GIB) + waiting * files[0].pair_bytes
        + config.batch_frames * (files[0].pair_bytes + cnn_bytes),
    )
    output.mkdir(parents=True)
    torch.manual_seed(config.seed)
    adapter = AdapterConfig((grid[0], grid[1]), grid[2], config.adapter_width)
    arms = build_arms(cnn, adapter)
    data = summary([view.targets for view in views])
    recipe = dict(
        schema=RUN_SCHEMA, config=asdict(config), adapter=asdict(adapter), features=asdict(pins),
        cnn=dict(path=str(cnn.reference.path), sha256=cnn.reference.sha256), data=data, chunks=len(chunks),
        device=str(device), precision="bf16" if cuda else "fp32", compile_mode=compile_mode,
        image_decode=image_decoder(device), augmentation=None,
        parameters={name: sum(p.numel() for p in arm.parameters()) for name, arm in arms.items()},
        host_memory=memory, trial=None if trial is None else dict(updates=planned, budget=asdict(trial[1])),
        torch=str(torch.__version__), provenance=provenance,
    )
    save_json(recipe, output / "run.json")
    print(json.dumps(recipe), flush=True)

    trainers = [ArmTrainer(name, arm.train(), config) for name, arm in arms.items()]
    for arm in arms.values():
        compile_coordinate_model(arm, mode=compile_mode)
    buffer = FusionBuffer(config.buffer_pairs, grid, cnn.level_shapes)
    batch = buffer.allocate(config.batch_frames, pin=cuda)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)

    def insert() -> dict[str, float]:
        """Read the next chunk, run the CNN on its windows and replace the oldest pairs."""
        start = time.perf_counter()
        chunk = next(reads)
        read = time.perf_counter()
        levels = cnn.encode_frames(chunk.plan, decode_images(chunk.jpegs, cnn.image_size, device))
        encoded = time.perf_counter()
        buffer.insert(chunk.pairs, levels)
        return dict(
            new_pairs=len(chunk.pairs.valid), new_frames=len(chunk.plan.time), windows=len(chunk.plan.windows),
            data_wait_seconds=read - start, cnn_seconds=encoded - read,
        )

    reads = read_ahead(
        lambda chunk: read_chunk(chunk, files, views, cnn.frames), chunk_order(chunks, config.seed),
        config.prefetch_chunks,
    )
    setup_seconds, started = process_seconds(), time.perf_counter()
    rows: list[dict[str, float]] = []
    try:
        while not buffer.full:
            insert()
        fill_seconds = time.perf_counter() - started
        print(json.dumps(dict(setup_seconds=setup_seconds, fill_seconds=fill_seconds)), flush=True)
        with (output / "train.jsonl").open("w") as log:
            for update in range(planned):
                start = time.perf_counter()
                fresh = insert()
                inserted = time.perf_counter()
                buffer.take(config.seed, update, batch)
                mixed = time.perf_counter()
                losses = train_update(trainers, batch, config, update, device)
                if cuda:
                    torch.cuda.synchronize(device)
                row = dict(
                    update=update + 1, **losses, learning_rate_scale=config.lr_scale(update), **fresh,
                    mixing_seconds=mixed - inserted, seconds=time.perf_counter() - start,
                )
                rows.append(row)
                log.write(json.dumps(row) + "\n")
                log.flush()
                if row["update"] % 50 == 0 or row["update"] == planned:
                    print(json.dumps(row), flush=True)
    finally:
        reads.close()
    result = _measurements(rows, config, data["teacher_points"])
    result.update(
        complete=trial is None, setup_seconds=setup_seconds, fill_seconds=fill_seconds,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
        peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(device) if cuda else None,
    )
    if trial is None:
        payload = arms_payload(arms, cnn, adapter, pins, dict(update=planned, recipe=recipe))
        save_torch(output / WEIGHTS, payload)
        result["weights"] = dict(path=WEIGHTS, sha256=file_sha256(output / WEIGHTS))
    else:
        steady = result["steady_seconds_per_update"]
        start_up = setup_seconds + fill_seconds + result["first_half_extra_seconds"]
        planned_updates = trial[1].updates(
            points=data["teacher_points"], batch=config.batch_frames, start_up=start_up, per_update=steady
        )
        chosen = planned_updates["updates_by_rule"]
        result.update(
            planned_updates, start_up_seconds=start_up,
            projected_run_seconds=start_up + chosen * steady,
            projected_uses_per_point=chosen * config.batch_frames / data["teacher_points"],
        )
    result["process_seconds"] = process_seconds()
    save_json(result, output / "summary.json")
    return result


def _measurements(rows: Sequence[dict[str, float]], config: FusionConfig, points: int) -> dict[str, Any]:
    """Train loss and time only. The steady part leaves out the first half of the updates.

    The first half contains the compilation; its extra time is part of the start-up.
    """

    def total(name: str, part: Sequence[dict[str, float]]) -> float:
        return sum(row[name] for row in part)

    first, steady, edge = rows[:len(rows) // 2], rows[len(rows) // 2:], max(1, len(rows) // 10)
    per_update = statistics.fmean(row["seconds"] for row in steady)
    losses = [name for name in rows[0] if name.endswith("_loss")]
    return dict(
        updates=len(rows), configured_updates=config.updates,
        uses_per_point=len(rows) * config.batch_frames / points,
        update_seconds=total("seconds", rows),
        steady_seconds_per_update=per_update,
        first_half_extra_seconds=max(0.0, total("seconds", first) - per_update * len(first)),
        **{
            f"steady_{name}_ratio": total(f"{name}_seconds", steady) / total("seconds", steady)
            for name in ("data_wait", "cnn", "mixing")
        },
        new_frames_per_update=statistics.fmean(row["new_frames"] for row in rows),
        first_losses={name: statistics.fmean(row[name] for row in rows[:edge]) for name in losses},
        last_losses={name: statistics.fmean(row[name] for row in rows[-edge:]) for name in losses},
    )
