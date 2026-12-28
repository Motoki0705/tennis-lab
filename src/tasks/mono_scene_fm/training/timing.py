"""Estimate training throughput from the S2 pair or a full pinned train epoch."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterable, Iterator
from statistics import fmean, median

import torch

from src.tennis_scene.analytics.ingest.input_files import json_object

from ..configuration.flow import FlowConfig
from ..features.inputs import Row, VideoInputs
from ..models.state import Statistics
from .data import S2_KEYS, Dataset, Example, statistics
from .disk import reading
from .runner import Updater, example_index, network, updates, weights_finite

PAIRS = 20
SKIP_PAIRS = 2


def timing_config(raw: bytes) -> FlowConfig:
    values = json_object(raw, "s3time config")
    warmup = values.get("warmup_updates")
    if values.get("purpose") != "production" or type(warmup) is not int:
        raise ValueError("s3time requires a production config with warmup_updates")
    # During warmup the measured steps use j/W regardless of the cosine endpoint.
    values["updates"] = max(2 * PAIRS, warmup + 1)
    cfg: FlowConfig = FlowConfig.model_validate_json(json.dumps(values))
    return cfg


def peaks(rows: list[Row]) -> Row:
    return {
        key: max((row[key] for row in rows if key in row), default=None)
        for key in ("peak_allocated", "peak_reserved")
    }


def summarize(rows: list[Row], manifest: list[Row]) -> Row:
    frames = [row["frames"] for row in manifest if row["split"] == "train"]
    if len(frames) != 176 or min(frames) <= 0:
        raise ValueError("Expected 176 train examples with positive frame counts")
    if len(rows) != 2 * PAIRS:
        raise ValueError("Expected two updates per timing pair")
    measured = rows[2 * SKIP_PAIRS :]
    examples: dict[str, Row] = {}
    for index in (0, 1):
        group = measured[index::2]
        first = group[0]
        seconds = [row["seconds"] for row in group]
        if any(
            row["name"] != first["name"] or row["frames"] != first["frames"]
            for row in group
        ) or any(t <= 0 or not math.isfinite(t) for t in seconds):
            raise ValueError("Expected alternating examples with positive timings")
        examples[first["name"]] = dict(
            frames=first["frames"],
            measured_updates=len(group),
            median_seconds=median(seconds),
            mean_seconds=fmean(seconds),
            **peaks(group),
        )
    short, long = examples.values()
    if short["frames"] >= long["frames"]:
        raise ValueError("Expected short then long timing examples")
    b = (long["mean_seconds"] - short["mean_seconds"]) / (
        long["frames"] - short["frames"]
    )
    a = short["mean_seconds"] - b * short["frames"]
    predicted = [a + b * f for f in frames]
    if min(predicted) <= 0:
        raise ValueError("Non-positive predicted update duration")
    epoch = math.fsum(predicted)
    mean = epoch / len(frames)
    return dict(
        updates=len(rows),
        excluded_updates=len(rows) - len(measured),
        examples=examples,
        **peaks(rows),
        linear_fit=dict(a=a, b=b),
        train_examples=len(frames),
        train_frames=sum(frames),
        predicted_epoch_seconds=epoch,
        predicted_update_seconds=mean,
        updates_in_8h=math.floor(8 * 3600 / mean),
    )


def train_statistics(
    cfg: FlowConfig, data: Dataset, examples: list[Example]
) -> Statistics:
    """Those of a common teacher, else from the labels, as in ``runner.train``."""
    if data.stats is not None:
        return data.stats
    if cfg.teacher_version is not None:
        raise ValueError("The runs on a common teacher share one set of statistics")
    return statistics(examples, temporal=bool(cfg.temporal_weight))


def time_updates(
    cfg: FlowConfig,
    data: Dataset,
    source: VideoInputs,
    device: torch.device,
    *,
    ready: Callable[[], object] | None = None,
) -> Row:
    if data.pinned:
        return time_pinned_epoch(cfg, data, device, ready)
    # GPU timing keeps the full production train set resident during all trials.
    pair = sorted((e for e in data.train if e.name in S2_KEYS), key=lambda e: e.frames)
    if (
        cfg.purpose != "production"
        or (not data.identity["smoke"] and not data.resident)
        or len(pair) != 2
        or {e.name for e in pair} != S2_KEYS
    ):
        raise ValueError("Timing requires production settings and the S2 pair")
    torch.manual_seed(cfg.seed)
    rng = torch.Generator(device=device).manual_seed(cfg.seed)
    stats = train_statistics(cfg, data, pair).to(device)
    updater = Updater(network(cfg, device).to(device), stats, rng)
    sequence = updates(updater, pair, [0, 1] * PAIRS, resident=data.resident)
    rows = [next(sequence) for _ in range(2 * SKIP_PAIRS)]
    if ready is not None:
        ready()
    start = time.monotonic()
    rows.extend(sequence)
    end = time.monotonic()
    return dict(
        seed=cfg.seed,
        **({"start": start, "end": end} if ready is not None else {}),
        first_learning_rate=rows[0]["learning_rate"],
        last_learning_rate=rows[-1]["learning_rate"],
        **(
            {
                "prefetch_wait_seconds": sum(
                    row["prefetch_wait_seconds"] for row in rows[2 * SKIP_PAIRS :]
                ),
                "feature_bytes": sum(
                    row["feature_bytes"] for row in rows[2 * SKIP_PAIRS :]
                ),
            }
            if cfg.features
            else {}
        ),
        **summarize(rows, source.rows),
    )


def time_pinned_epoch(
    cfg: FlowConfig,
    data: Dataset,
    device: torch.device,
    ready: Callable[[], object] | None,
) -> Row:
    """Measure the entire shuffled train split, including pipeline fill and drain.

    With three-camera examples, their share of the updates comes on top of the split.
    """
    if cfg.purpose != "production" or data.identity["smoke"] or not data.train:
        raise ValueError("Pinned timing requires the full training split")
    torch.manual_seed(cfg.seed)
    rng = torch.Generator(device=device).manual_seed(cfg.seed)
    stats = train_statistics(cfg, data, data.train).to(device)
    model = network(cfg, device).to(device)
    updater = Updater(model, stats, rng, mixed=bool(data.meiji_train))
    samples = data.update_examples(cfg)
    pool = [*samples, *data.meiji_train]
    sizes = len(samples), 0, len(data.meiji_train)
    base, extra = cfg.meiji_mix or (1, 0)
    n = math.ceil(len(samples) * (base + extra) / base)
    skip = 2 * SKIP_PAIRS

    def order(steps: Iterable[int]) -> Iterator[int]:
        return (example_index(i, sizes, cfg.meiji_mix, cfg.seed) for i in steps)

    def run(steps: Iterable[int]) -> list[Row]:
        return list(
            updates(updater, pool, order(steps), pinned=True, staging=data.staging)
        )

    initial = run(range(n, n + skip))
    # Start a fresh pipeline at the barrier so no measured copy runs before it.
    if ready is not None:
        ready()
    start = time.monotonic()
    rows = run(range(n))
    end = time.monotonic()
    if not weights_finite(model):
        raise FloatingPointError(f"Weights non-finite after {rows[-1]['name']}")
    longest = max(rows, key=lambda r: (r["frames"], r["seconds"]))
    elapsed = end - start
    copied = math.fsum(r["transfer_seconds"] for r in rows)
    size = sum(r["feature_bytes"] for r in rows)
    return dict(
        seed=cfg.seed,
        start=start,
        end=end,
        updates=n + skip,
        excluded_updates=skip,
        first_learning_rate=initial[0]["learning_rate"],
        last_learning_rate=rows[-1]["learning_rate"],
        train_examples=len(pool),
        **(
            {"meiji_updates": sum(r["example_kind"] == "meiji_3d" for r in rows)}
            if extra
            else {}
        ),
        train_frames=sum(r["frames"] for r in rows),
        feature_bytes=size,
        transfer_seconds=copied,
        prefetch_wait_seconds=math.fsum(r["prefetch_wait_seconds"] for r in rows),
        transfer_gb_per_s=size / (1e9 * copied) if copied else None,
        effective_gb_per_s=size / (1e9 * elapsed),
        **({"disk": reading(rows)} if data.staging is not None else {}),
        predicted_epoch_seconds=elapsed,
        predicted_update_seconds=elapsed / n,
        updates_in_8h=math.floor(8 * 3600 * n / elapsed),
        # One update: the slowest among the views of the longest clip.
        longest_update={
            key: longest[key]
            for key in ("name", "frames", "seconds", "peak_allocated", "peak_reserved")
            if key in longest
        },
        **peaks(initial + rows),
    )
