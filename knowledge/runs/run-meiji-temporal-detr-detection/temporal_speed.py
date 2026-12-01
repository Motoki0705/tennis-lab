"""Measure stateful detectors on the same fixed video windows as the controls."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns
from typing import Any, TypeVar

import numpy as np
import torch
from media_plan import decode_frames, open_series
from numpy.typing import NDArray
from run_sequence import configure_threads, execution
from sequence_contract import SequentialDetector, SeriesKey, StepOutput
from speed import _series_at, _short_batches, speed_manifest, summarize_steady
from temporal_conditions import CONDITIONS, DECISION, open_detector

from src.utils.checksum import dual_sha256
from src.utils.inference_benchmark import (
    Backend,
    BatchSample,
    BatchStages,
    Stage,
    StageSample,
    _cuda_measurements,
    _CudaMeasurements,
)
from src.utils.io import write_json_atomic

T = TypeVar("T")
Step = Callable[
    [NDArray[np.uint8], int, bool], tuple[list[StepOutput], tuple[StageSample, ...]]
]


class FrameTiming:
    """Reuse the synchronized stage boundaries and CUDA events of the baseline."""

    def __init__(self, cuda: _CudaMeasurements, backend: Backend) -> None:
        self.cuda = cuda
        self.backend = backend
        self.stages: BatchStages | None = None

    def forward(self, name: str, operation: Callable[[], T]) -> T:
        if self.stages is None:
            raise RuntimeError("A forward was called outside a timed step")
        return self.stages.measure_forward(self.backend, operation, name=name)

    def preprocess(self, operation: Callable[[], T]) -> T:
        if self.stages is None:
            raise RuntimeError("Preprocessing was called outside a timed step")
        return self.stages.stage(Stage.PREPROCESS, operation)

    def step(
        self,
        detector: SequentialDetector,
        image: NDArray[np.uint8],
        frame: int,
        timed: bool,
    ) -> tuple[list[StepOutput], tuple[StageSample, ...]]:
        stages = BatchStages(self.cuda, self.backend, timed=timed)
        self.stages = stages
        try:
            output = detector.step(image, frame)
            return output, stages._finish()
        finally:
            self.stages = None


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def measure_window(
    detector: SequentialDetector,
    window: Mapping[str, Any],
    frames: Iterable[tuple[int, NDArray[np.uint8]]],
    step: Step,
    *,
    block: int,
    synchronize: Callable[[], None],
    sample_memory: Callable[[], dict[str, int]],
    collect_samples: bool,
    clock: Callable[[], int] = perf_counter_ns,
) -> tuple[list[BatchSample], dict[str, Any]]:
    """Measure one independent window, including reset and final synchronization."""
    if detector.lookahead_frames != 0:
        raise ValueError("The fixed speed conditions require online emissions")
    key = SeriesKey(window["clip_id"], window["camera_id"])
    indices = range(window["start"], window["stop_exclusive"])
    if not indices:
        raise ValueError("The timing window must have at least one input")
    anchors = set(window.get("sample_at_processed_counts", ()))
    synchronize()
    wall_clock_start = _utc_now()
    wall_start = clock()
    detector.reset(key)
    synchronize()
    reset_ms = (clock() - wall_start) / 1_000_000
    samples = []
    offsets_ms = []
    memory = []
    processing_ms = 0.0
    first_ms = first_since_reset_ms = 0.0
    sampled_peak = 0
    for count, (expected, (frame, image)) in enumerate(
        zip(indices, frames, strict=True), start=1
    ):
        if frame != expected:
            raise ValueError(f"Speed window did not decode {key} frame {expected}")
        started = clock()
        (output,), stages = step(image, frame, collect_samples)
        synchronize()
        ended = clock()
        if (output.source_frame, output.last_consumed_frame) != (frame, frame):
            raise ValueError(f"Unexpected speed output at {key} frame {frame}")
        elapsed_ms = (ended - started) / 1_000_000
        processing_ms += elapsed_ms
        if count == 1:
            first_ms = elapsed_ms
            first_since_reset_ms = (ended - wall_start) / 1_000_000
        if collect_samples:
            samples.append(
                BatchSample(
                    block,
                    (f"{key.clip_id}/{key.camera_id}/{frame}",),
                    1,
                    1,
                    elapsed_ms,
                    stages,
                )
            )
            offsets_ms.append((started - wall_start) / 1_000_000)
        if collect_samples or count in anchors:
            snapshot = sample_memory()
            sampled_peak = max(sampled_peak, snapshot["nvml_used_bytes"])
            if count in anchors:
                memory.append(
                    {"source_frame": frame, "processed_frames": count, **snapshot}
                )
    delayed = detector.flush()
    synchronize()
    elapsed_ms = (clock() - wall_start) / 1_000_000
    if delayed or len(memory) != len(anchors):
        raise ValueError("Unexpected delayed output or missing memory checkpoint")
    return samples, {
        "window": dict(window),
        "processed_frames": len(indices),
        "started_at_utc": wall_clock_start,
        "finished_at_utc": _utc_now(),
        "reset_ms": reset_ms,
        "first_output_ms_from_first_step": first_ms,
        "first_output_ms_from_reset_start": first_since_reset_ms,
        "total_step_ms_without_decode": processing_ms,
        "whole_window_ms": elapsed_ms,
        "step_start_offsets_ms": offsets_ms,
        "sampled_nvml_peak_bytes": sampled_peak,
        "memory_by_source_position": memory,
    }


def _host_snapshot() -> dict[str, Any]:
    processes = subprocess.check_output(
        ["ps", "-eo", "pid,ppid,pcpu,comm", "--sort=-pcpu"], text=True
    ).splitlines()
    return {
        "at_utc": _utc_now(),
        "loadavg": os.getloadavg(),
        "logical_processors_available": len(os.sched_getaffinity(0)),
        "top_processes_by_cpu_since_start": processes[:13],
    }


def _measure(args: argparse.Namespace, manifest: dict[str, Any]) -> dict[str, Any]:
    condition = CONDITIONS[args.condition]
    series = open_series(args.cohort, args.source)
    if manifest != speed_manifest(series):
        raise ValueError("Speed inputs differ from the pinned contiguous windows")
    started = _utc_now()
    batches = iter(_short_batches(series, manifest))
    host_before = _host_snapshot()
    environment: dict[str, object] = {}
    device = torch.device("cuda:0")
    with _cuda_measurements(device, environment, dedicated_stream=True) as cuda:
        before_load = cuda.memory_used_bytes()
        load_start = perf_counter_ns()
        timer = FrameTiming(cuda, Backend(condition.backend.upper()))
        detector, evidence = open_detector(
            condition, args.assets, graphs=args.graphs, parity=args.parity, timing=timer
        )
        cuda.synchronize()
        load_ms = (perf_counter_ns() - load_start) / 1_000_000
        after_load = cuda.memory_used_bytes()
        if (detector.model_id, detector.backend) != (
            condition.model,
            condition.backend,
        ):
            raise ValueError("The timed detector differs from the selected condition")

        def timed_step(
            image: NDArray[np.uint8], frame: int, timed: bool
        ) -> tuple[list[StepOutput], tuple[StageSample, ...]]:
            return timer.step(detector, image, frame, timed)

        def memory() -> dict[str, int]:
            return {
                "nvml_used_bytes": cuda.memory_used_bytes(),
                "torch_allocated_bytes": torch.cuda.memory_allocated(device),
                "torch_reserved_bytes": torch.cuda.memory_reserved(device),
            }

        short_samples = []
        short_windows = []
        for block, window in enumerate(manifest["blocks"], 1):
            frames = (
                (index, next(batches).data[0])
                for index in range(window["start"], window["stop_exclusive"])
            )
            samples, measured = measure_window(
                detector,
                window,
                frames,
                timed_step,
                block=block,
                synchronize=cuda.synchronize,
                sample_memory=memory,
                collect_samples=True,
            )
            short_samples.extend(samples)
            short_windows.append(measured)
        if next(batches, None) is not None:
            raise ValueError("Extra predecoded short speed inputs")
        short_peak = cuda.torch_peak_bytes()
        host_between = _host_snapshot()
        torch.cuda.reset_peak_memory_stats(device)
        long_before = memory()
        window = manifest["long"]
        indices = range(window["start"], window["stop_exclusive"])
        _, long = measure_window(
            detector,
            window,
            decode_frames(_series_at(series, window), indices),
            timed_step,
            block=1,
            synchronize=cuda.synchronize,
            sample_memory=memory,
            collect_samples=False,
        )
        long_peak = cuda.torch_peak_bytes()
        long_memory = long["memory_by_source_position"]
        steady_start = next(row for row in long_memory if row["processed_frames"] == 30)
        steady_end = long_memory[-1]
        settings = detector.describe()
    host_after = _host_snapshot()

    return {
        "schema": "meiji_temporal_detection_speed_v1",
        "condition": args.condition,
        "decision": DECISION,
        "overrides": condition.overrides(),
        "manifest_sha256": dual_sha256(args.manifest),
        "environment": {**execution(), **environment},
        "detector": settings,
        "assets": evidence,
        "started_at_utc": started,
        "finished_at_utc": _utc_now(),
        "host_load": {
            "before": host_before,
            "between": host_between,
            "after": host_after,
        },
        "boundary": {
            "per_step": "preprocess, transfers, learned frame and memory, host lifecycle, terminal CUDA sync",
            "short_decode": "predecoded before timing",
            "long_decode": "streamed inside whole-window time, outside individual steps",
            "lookahead_source_frames": 0,
            "cuda_events": "PT frame and memory calls or TRT engine calls including its device input transfers",
        },
        "load_ms": load_ms,
        "short": {
            "samples": [asdict(sample) for sample in short_samples],
            "steady": summarize_steady(short_samples, manifest),
            "windows": short_windows,
            "nvml_before_load_bytes": before_load,
            "nvml_after_load_bytes": after_load,
            "nvml_sampled_peak_delta_bytes": max(
                after_load, *(row["sampled_nvml_peak_bytes"] for row in short_windows)
            )
            - before_load,
            "torch_peak_allocated_bytes": short_peak[0],
            "torch_peak_reserved_bytes": short_peak[1],
        },
        "long": {
            **long,
            "memory_before_reset": long_before,
            "nvml_sampled_peak_delta_from_before_reset_bytes": (
                long["sampled_nvml_peak_bytes"] - long_before["nvml_used_bytes"]
            ),
            "memory_change_after_first_30_frames": {
                name: steady_end[name] - steady_start[name] for name in long_before
            },
            "torch_peak_allocated_bytes": long_peak[0],
            "torch_peak_reserved_bytes": long_peak[1],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--condition",
        required=True,
        choices=[
            name for name, condition in CONDITIONS.items() if condition.stride == 1
        ],
    )
    for name in ("cohort", "source", "assets", "manifest", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--graphs", type=Path)
    parser.add_argument("--parity", type=Path)
    args = parser.parse_args()
    configure_threads()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        manifest = json.loads(args.manifest.read_bytes())
        write_json_atomic(args.output / "speed.json", _measure(args, manifest))
    except Exception as error:
        write_json_atomic(
            args.output / "failure.json",
            {"type": type(error).__name__, "error": str(error), **execution()},
        )
        raise


if __name__ == "__main__":
    main()
