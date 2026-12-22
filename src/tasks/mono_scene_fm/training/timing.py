"""Estimate the training budget from two S2 examples without writing weights."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from statistics import fmean, median

import torch

from src.tennis_scene.analytics.ingest.input_files import json_object

from ..configuration.flow import FlowConfig
from ..features.inputs import Row, VideoInputs
from ..models.transformer import Velocity
from .data import S2_KEYS, Dataset, statistics
from .runner import Updater, updates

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


def time_updates(
    cfg: FlowConfig,
    data: Dataset,
    source: VideoInputs,
    device: torch.device,
    *,
    ready: Callable[[], object] | None = None,
) -> Row:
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
    stats = statistics(pair, temporal=bool(cfg.temporal_weight)).to(device)
    updater = Updater(Velocity(cfg).to(device), stats, rng)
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
