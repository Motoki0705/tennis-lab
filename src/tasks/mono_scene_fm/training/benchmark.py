"""Compare total update throughput for 1, 2 and 3 synchronized A100 processes."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import subprocess
from pathlib import Path
from typing import Any

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.utils.io import save_json

from ..configuration.experiments import experiments
from ..features.inputs import Row, VideoInputs
from ..features.paths import feature_directory
from .data import load_dataset
from .timing import time_updates


def _worker(index: int, name: str, teacher: str, directory: Path, barrier: Any) -> None:
    from ..scripts.flow import gpu_device

    device = gpu_device()
    cfg = experiments()[name]
    root = Path("/hpc_share") / os.environ["USER"] / "data"
    source = VideoInputs(root / "4891-match001-v1")
    data = load_dataset(
        source,
        tuple(feature_directory(f.version) for f in cfg.features),
        root / "mono_scene_fm" / teacher / "teacher",
        smoke=True,
        specs=cfg.features,
    )
    cfg = data.bind(cfg)
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        measurement = time_updates(cfg, data, source, device, ready=barrier.wait)
    save_json(
        dict(**measurement, dataset=data.identity, config=cfg.model_dump()),
        directory / f"{index}.json",
    )


def throughput(workers: list[Row]) -> Row:
    elapsed = max(w["end"] for w in workers) - min(w["start"] for w in workers)
    total = sum(w["updates"] - w["excluded_updates"] for w in workers)
    return dict(
        processes=len(workers),
        workers=workers,
        elapsed_seconds=elapsed,
        seconds_per_update=elapsed * len(workers) / total,
        updates_per_second=total / elapsed,
        predicted_train_updates_per_second=sum(
            1 / w["predicted_update_seconds"] for w in workers
        ),
    )


def benchmark(name: str, teacher: str, output: Path, parallel: int) -> None:
    summary: Row = dict(
        experiment=name,
        config=experiments()[name].model_dump(),
        teacher=teacher,
        job=os.environ["LSB_JOBID"],
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        results=[],
    )
    for n in range(1, parallel + 1):
        directory = output / f"workers-{n}"
        directory.mkdir()
        barrier = mp.get_context("spawn").Barrier(n, timeout=120)
        torch.multiprocessing.spawn(
            _worker, args=(name, teacher, directory, barrier), nprocs=n, join=True
        )
        result = throughput(
            [json.loads((directory / f"{i}.json").read_bytes()) for i in range(n)]
        )
        summary["config"] = result["workers"][0]["config"]
        result["projected_update_hours"] = (
            summary["config"]["updates"]
            / result["predicted_train_updates_per_second"]
            * n
            / 3600
        )
        summary["results"].append(result)
        result["speedup"] = (
            result["predicted_train_updates_per_second"]
            / summary["results"][0]["predicted_train_updates_per_second"]
        )
        save_json(summary, output / "summary.json")
