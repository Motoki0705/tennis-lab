"""Measure fixed triangulation and S1 placement work at 1, 2, 4 and 8 workers."""

from __future__ import annotations

import argparse
import os
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, fields, is_dataclass, replace
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import psutil
import torch
from run import (
    CONDITION,
    REPO,
    artifact,
    cpu_only,
    cpu_placement,
    head,
    process_component,
    replay_nodes,
    runtime,
    snapshot,
    source_of,
    timed,
)

from src.utils.io import write_json_atomic

TRIANGULATION = "player_triangulation"
PLACEMENT = "body_placement"
WORKERS = (1, 2, 4, 8)
PLACEMENT_CLIPS = ("clip_027", "clip_037", "clip_007", "clip_030")


@dataclass(frozen=True)
class Trial:
    label: str
    node: Any
    inputs: Any
    references: dict[str, Any]


def trial_inputs(i2363: Path, cfg, stage: str) -> list[Trial]:
    trials = []
    clips = (
        list(CONDITION["clips"])
        if stage == TRIANGULATION
        else [f"video_000/{name}" for name in PLACEMENT_CLIPS]
    )
    for clip in clips:
        saved, _ = snapshot(i2363, clip)
        source = source_of(saved)
        nodes = {node.name: node for node in replay_nodes(cfg, source)}
        node = nodes[stage]
        values = {
            port: artifact(
                saved,
                name,
                nodes[name].io.output_schema,
                nodes[name].io.version,
                nodes[name].io.output_type,
            )
            for port, name in node.bindings.items()
        }
        inputs = node.assembler.assemble(node.context, values)
        refs = {name: saved.references[name] for name in node.bindings.values()}
        component = node.component
        if stage == PLACEMENT:
            cpu_placement(component)
            trials.extend(
                Trial(f"{clip}/rep{repeat}", component, inputs, refs)
                for repeat in (1, 2)
            )
            continue
        start = source.num_frames // 2 - 16
        samples = [slice(start, start + 32)]
        if clip.endswith("clip_035"):
            samples.append(slice(source.num_frames // 4, source.num_frames // 4 + 32))
        grouped = inputs.observations
        for frames in samples:
            sliced = replace(
                grouped,
                **{
                    name: getattr(grouped, name)[:, :, frames]
                    for name in ("uv_px", "confidence", "visibility", "raw_indices")
                },
            )
            trials.append(
                Trial(
                    f"{clip}/frames-{frames.start}-{frames.stop}",
                    component,
                    replace(inputs, observations=sliced),
                    refs,
                )
            )
    return trials


def hashes(value: Any, prefix: str = "") -> dict[str, str]:
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        digest = sha256(f"{array.dtype}:{array.shape}".encode())
        digest.update(memoryview(array).cast("B") if array.size else b"")
        return {prefix: digest.hexdigest()}
    if is_dataclass(value):
        pairs = ((field.name, getattr(value, field.name)) for field in fields(value))
    elif isinstance(value, Mapping):
        pairs = value.items()
    elif isinstance(value, (tuple, list)):
        pairs = enumerate(value)
    else:
        return {}
    return {
        name: checksum
        for key, item in pairs
        for name, checksum in hashes(item, f"{prefix}/{key}").items()
    }


def compute(trial: Trial, track_memory: bool) -> dict[str, Any]:
    clocks: dict[str, Any] = {}
    started = perf_counter()
    output = timed(clocks, "compute", process_component, trial.node, trial.inputs)
    finished = perf_counter()
    if torch.cuda.is_initialized() or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Worker unexpectedly initialized CUDA")
    layout = psutil.Process().memory_full_info() if track_memory else None
    return {
        "label": trial.label,
        "pid": os.getpid(),
        "started": started,
        "finished": finished,
        "timing": clocks["compute"],
        "array_sha256": hashes(output),
        "memory_after_compute": (
            {"rss": layout.rss, "pss": layout.pss, "uss": layout.uss}
            if layout
            else None
        ),
        "cuda_initialized": False,
    }


def child_compute(trial: Trial) -> dict[str, Any]:
    with cpu_only(threads="1"):
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        return compute(trial, True)


def run_pool(trials: list[Trial], workers: int, mode: str) -> dict[str, Any]:
    load = os.getloadavg()
    started = perf_counter()
    if mode == "process":
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn")
        ) as pool:
            rows = list(pool.map(child_compute, trials))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(compute, trials, [False] * len(trials)))
    elapsed = perf_counter() - started
    distinct = {row["pid"] for row in rows}
    # Process peak RSS is cumulative within a worker. This is an upper bound
    # from task peaks and includes the interpreter and model load in each process.
    upper_rss = sum(
        max(
            row["timing"]["process_peak_rss_bytes"] for row in rows if row["pid"] == pid
        )
        for pid in distinct
    )
    return {
        "workers": workers,
        "mode": mode,
        "pool_wall_s": elapsed,
        "compute_window_s": max(row["finished"] for row in rows)
        - min(row["started"] for row in rows),
        "summed_peak_rss_upper_bytes": upper_rss,
        "processes_seen": len(distinct),
        "cpu_load_at_start": load,
        "cpu_load_at_end": os.getloadavg(),
        "tasks": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--i2363", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", action="append", choices=(TRIANGULATION, PLACEMENT))
    parser.add_argument("--workers", action="append", type=int, choices=WORKERS)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to((REPO / "outputs").resolve()):
        parser.error("Use a new scratch directory under worktree outputs")
    with cpu_only(threads="1"):
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        revision = head()
        args.output.mkdir(parents=True)
        cfg, _ = runtime(args.i2363, args.output)
        stages = args.stage or [TRIANGULATION, PLACEMENT]
        for stage in stages:
            result = {
                "head": revision,
                "main_commit": CONDITION["main_commit"],
                "threads": {key: os.environ[key] for key in CONDITION["threads"]},
                "torch_threads": torch.get_num_threads(),
                "opencv_threads": cv2.getNumThreads(),
                "affinity": sorted(os.sched_getaffinity(0)),
                "memory_total_bytes": psutil.virtual_memory().total,
                "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
                "cuda_initialized": torch.cuda.is_initialized(),
                "argv": os.sys.argv,
                "runs": [],
            }
            trials = trial_inputs(args.i2363, cfg, stage)
            result["input_refs"] = {trial.label: trial.references for trial in trials}
            baseline = None
            modes = ("thread", "process") if stage == TRIANGULATION else ("process",)
            for mode in modes:
                for workers in args.workers or WORKERS:
                    run = run_pool(trials, workers, mode)
                    current = {
                        row["label"]: row["array_sha256"] for row in run["tasks"]
                    }
                    if not all(current.values()):
                        raise ValueError(f"Missing output arrays in {stage}")
                    if baseline is None:
                        baseline = current
                    run["changed_arrays"] = {
                        label: sorted(
                            key
                            for key in arrays.keys() | baseline[label].keys()
                            if arrays.get(key) != baseline[label].get(key)
                        )
                        for label, arrays in current.items()
                        if arrays != baseline[label]
                    }
                    result["runs"].append(run)
                    write_json_atomic(args.output / f"{stage}.json", result)
                    print(
                        f"{stage} {mode} {workers}: {run['pool_wall_s']:.3f}s",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
