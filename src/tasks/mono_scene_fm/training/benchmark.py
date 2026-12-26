"""Compare total update throughput for 1, 2 and 3 synchronized A100 processes."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.synchronize import Semaphore
from pathlib import Path

from torch.nn.attention import SDPBackend, sdpa_kernel

from src.utils.io import save_json

from ..configuration.experiments import experiments
from ..features.inputs import Row, VideoInputs
from .placement import PreparedData, spawn_and_join
from .timing import time_updates

# Each worker registers all shared pages with CUDA before it reports: up to 193 GB.
READY_SECONDS = 300


def _worker(
    index: int,
    name: str,
    directory: Path,
    arrived: Semaphore,
    start: Semaphore,
    source: VideoInputs,
    prepared: PreparedData,
) -> None:
    from ..scripts.flow import gpu_device

    device = gpu_device()

    def ready() -> None:
        arrived.release()
        start.acquire()

    with (
        prepared.worker(device) as (data, placement),
        sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]),
    ):
        cfg = data.bind(experiments()[name])
        measurement = time_updates(cfg, data, source, device, ready=ready)
    save_json(
        dict(
            **measurement,
            dataset=data.identity,
            config=cfg.model_dump(),
            **placement,
        ),
        directory / f"{index}.json",
    )


def _trial(
    n: int, directory: Path, name: str, source: VideoInputs, prepared: PreparedData
) -> Row:
    # No shared condition lock: a dead worker must not strand the other consumers.
    ctx = mp.get_context("spawn")
    arrived, start = ctx.Semaphore(0), ctx.Semaphore(0)

    def run(index: int) -> int:
        try:
            code = spawn_and_join(
                _worker, index, name, directory, arrived, start, source, prepared
            )
        except Exception as exc:
            print(f"Failed to launch timing worker {index}: {exc}", file=sys.stderr)
            code = 1
        if code:
            # Also signal early exits that never finished warmup. The trial is invalid.
            arrived.release()
        return code

    with ThreadPoolExecutor(max_workers=n) as pool:
        workers = [pool.submit(run, i) for i in range(n)]
        synchronized = all(arrived.acquire(timeout=READY_SECONDS) for _ in workers)
        for _ in workers:
            start.release()
        codes = [worker.result() for worker in workers]
    if any(codes) or not synchronized:
        return dict(
            processes=n, failed=True, returncodes=codes, ready_timeout=not synchronized
        )
    return throughput(
        [json.loads((directory / f"{i}.json").read_bytes()) for i in range(n)]
    )


def throughput(workers: list[Row]) -> Row:
    elapsed = max(w["end"] for w in workers) - min(w["start"] for w in workers)
    total = sum(w["updates"] - w["excluded_updates"] for w in workers)
    result = dict(
        processes=len(workers),
        workers=workers,
        elapsed_seconds=elapsed,
        seconds_per_update=elapsed * len(workers) / total,
        updates_per_second=total / elapsed,
        predicted_train_updates_per_second=sum(
            1 / w["predicted_update_seconds"] for w in workers
        ),
    )

    if all("transfer_seconds" in w for w in workers):
        size = sum(w["feature_bytes"] for w in workers)
        copied = sum(w["transfer_seconds"] for w in workers)
        result.update(
            feature_bytes=size,
            transfer_seconds=copied,
            prefetch_wait_seconds=sum(w["prefetch_wait_seconds"] for w in workers),
            transfer_gb_per_s=size / (1e9 * copied) if copied else None,
            effective_gb_per_s=size / (1e9 * elapsed),
        )
    return result


def benchmark(
    name: str,
    teacher: str,
    output: Path,
    parallel: int,
    source: VideoInputs,
    prepared: PreparedData,
) -> None:
    summary: Row = dict(
        experiment=name,
        config=experiments()[name].model_dump(),
        teacher=teacher,
        job=os.environ["LSB_JOBID"],
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        results=[],
        failed=False,
        **prepared.summary(),
    )
    for n in range(1, parallel + 1):
        directory = output / f"workers-{n}"
        directory.mkdir()
        result = _trial(n, directory, name, source, prepared)
        summary["results"].append(result)
        if result.get("failed"):
            summary["failed"] = True
        else:
            summary["config"] = result["workers"][0]["config"]
            rate = result["predicted_train_updates_per_second"]
            result["projected_update_hours"] = (
                summary["config"]["updates"] * n / rate / 3600
            )
            baseline = summary["results"][0].get("predicted_train_updates_per_second")
            result["speedup"] = rate / baseline if baseline else None
        save_json(summary, output / "summary.json")
    if summary["failed"]:
        raise SystemExit(1)
