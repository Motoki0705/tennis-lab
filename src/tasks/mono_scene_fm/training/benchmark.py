"""Compare total update throughput for 1, 2 and 3 synchronized A100 processes.

With pinned features, also measure the memory of each trial, and let the processes of the
largest one stop and restart a short run side by side, see ``recovery``.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.synchronize import Semaphore
from pathlib import Path
from tempfile import TemporaryDirectory

from torch.nn.attention import SDPBackend, sdpa_kernel

from src.utils.io import save_json

from ..configuration.experiments import experiments
from ..features.inputs import Row, VideoInputs
from .placement import PreparedData, spawn_and_join
from .recovery import check_recovery
from .timing import time_updates
from .usage import process_memory, watch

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
    recovery: bool,
) -> None:
    try:
        _measure(index, name, directory, arrived, start, source, prepared, recovery)
    except Exception as exc:
        # The notes name the example of a non-finite update.
        text = "".join(traceback.format_exception_only(exc))
        (directory / f"{index}-error.txt").write_text(text)
        raise


def _measure(
    index: int,
    name: str,
    directory: Path,
    arrived: Semaphore,
    start: Semaphore,
    source: VideoInputs,
    prepared: PreparedData,
    recovery: bool,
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
        report = dict(
            **time_updates(cfg, data, source, device, ready=ready),
            dataset=data.identity,
            config=cfg.model_dump(),
            **placement,
        )
        save_json(report, directory / f"{index}.json")
        if recovery:
            # Weights of the check never reach the results of the job.
            with TemporaryDirectory(
                dir=os.environ["TENNIS_MEIJI_IA_INPUT_DIR"]
            ) as temp:
                report["recovery"] = check_recovery(cfg, data, device, Path(temp))
        report["memory"] = process_memory()
        save_json(report, directory / f"{index}.json")
    if recovery and report["recovery"]["failed"]:
        raise RuntimeError(f"Recovery: {'; '.join(report['recovery']['failures'])}")


def _trial(
    n: int,
    directory: Path,
    name: str,
    source: VideoInputs,
    prepared: PreparedData,
    recovery: bool,
) -> Row:
    # No shared condition lock: a dead worker must not strand the other consumers.
    ctx = mp.get_context("spawn")
    arrived, start = ctx.Semaphore(0), ctx.Semaphore(0)

    def run(index: int) -> int:
        try:
            code: int = spawn_and_join(
                _worker,
                index,
                name,
                directory,
                arrived,
                start,
                source,
                prepared,
                recovery,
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
    files = [directory / f"{i}.json" for i in range(n)]
    reports = [json.loads(p.read_bytes()) for p in files if p.exists()]
    if any(codes) or not synchronized:
        errors = {p.name: p.read_text() for p in sorted(directory.glob("*-error.txt"))}
        return dict(
            processes=n,
            failed=True,
            returncodes=codes,
            ready_timeout=not synchronized,
            errors=errors,
            workers=reports,
        )
    result = throughput(reports)
    updates = [
        w["updates"] + w.get("recovery", {}).get("updates", 0)
        for w in result["workers"]
    ]
    result["updates_per_process"] = updates
    if len(set(updates)) != 1:
        result["failed"] = True
    return result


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
    cfg = experiments()[name]
    summary: Row = dict(
        experiment=name,
        config=cfg.model_dump(),
        teacher=teacher,
        job=os.environ["LSB_JOBID"],
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        results=[],
        failed=False,
        **prepared.summary(),
    )
    pinned = summary["feature_placement"] == "pinned"
    if pinned:
        from ..scripts.flow import gpu_device

        device = gpu_device()
        summary["recovery_check"] = (
            f"{parallel} processes at the same time"
            if cfg.ball_2d
            else "not done: the views are chosen by their 2D detections"
        )
    for n in range(1, parallel + 1):
        directory = output / f"workers-{n}"
        directory.mkdir()
        recovery = pinned and cfg.ball_2d and n == parallel
        if pinned:
            with watch(device) as usage:
                result = _trial(n, directory, name, source, prepared, recovery)
            result["memory"] = dict(usage, parent=process_memory())
        else:
            result = _trial(n, directory, name, source, prepared, recovery)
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
