"""Measure the single-frame controls on the fixed contiguous video windows."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import cv2
import torch
from media_plan import MediaSeries, decode_frames, open_series
from protocol import (
    BASELINE_CONDITIONS,
    EVALUATION_SHA256,
    FPS_DENOMINATOR,
    FPS_NUMERATOR,
    SOURCE_SHA256,
)

from src.utils.checksum import dual_sha256
from src.utils.inference_benchmark import (
    Backend,
    Batch,
    BatchSample,
    BatchStages,
    BenchmarkAdapter,
    BenchmarkCase,
    BenchmarkProtocol,
    Status,
    _cuda_measurements,
    _summarize,
    benchmark,
)
from src.utils.inference_benchmark_inputs import timed_batch_sha256
from src.utils.io import write_json_atomic

SHORT_WINDOWS = (("003", "cam0", 0), ("004", "cam3", 200), ("028", "cam1", 550))
SHORT_PROTOCOL = BenchmarkProtocol(
    batch_sizes=(1,), warmup=30, iterations_per_block=130, blocks=3
)
PREFIX_FRAMES = 30
STEADY_FRAMES = 100
LONG_SERIES = ("028", "cam3")
LONG_SAMPLE_AT_COUNTS = (1, 30, 130, 330, 640, 1288)
PARITY_REASON = "Reuses published single-frame backends; PT32 timing is outside the agreed comparison."


def speed_manifest(series: Sequence[MediaSeries]) -> dict[str, Any]:
    sources = {(item.clip_id, item.camera_id): item for item in series}

    def interval(suffix: str, camera: str, start: int, count: int) -> dict[str, Any]:
        item = sources[f"video_000/clip_{suffix}", camera]
        if start + count > item.frame_count:
            raise ValueError(
                f"Speed window exceeds the pinned source length at {item.key(start)}"
            )
        return {
            "clip_id": item.clip_id,
            "camera_id": camera,
            "media": dict(item.media_pin),
            "start": start,
            "stop_exclusive": start + count,
        }

    blocks = [
        {
            **interval(clip, camera, first, PREFIX_FRAMES + STEADY_FRAMES),
            "warmup_frames": PREFIX_FRAMES,
        }
        for clip, camera, first in SHORT_WINDOWS
    ]
    long = interval(*LONG_SERIES, 0, LONG_SAMPLE_AT_COUNTS[-1])
    return {
        "schema": "meiji_temporal_detection_speed_input_v1",
        "source_manifest_sha256": SOURCE_SHA256,
        "evaluation_manifest_sha256": EVALUATION_SHA256,
        "source_fps": [FPS_NUMERATOR, FPS_DENOMINATOR],
        "stride": 1,
        "batch_size": 1,
        "harness_warmup_frames": SHORT_PROTOCOL.warmup,
        "measured_before_warmup_filter": sum(
            row["stop_exclusive"] - row["start"] for row in blocks
        ),
        "steady_frames": STEADY_FRAMES * len(blocks),
        "state_boundary": "independent sequence per block",
        "blocks": blocks,
        "long": {**long, "sample_at_processed_counts": list(LONG_SAMPLE_AT_COUNTS)},
        "short_order_sha256": timed_batch_sha256(
            expected_ids(blocks), len(blocks) * (PREFIX_FRAMES + STEADY_FRAMES)
        ),
    }


def _input_ids(block: dict[str, Any]) -> tuple[tuple[str], ...]:
    return tuple(
        (f"{block['clip_id']}/{block['camera_id']}/{index}",)
        for index in range(block["start"], block["stop_exclusive"])
    )


def expected_ids(blocks: Sequence[dict[str, Any]]) -> tuple[tuple[str], ...]:
    return tuple(ids for row in blocks for ids in _input_ids(row))


def summarize_steady(
    samples: Sequence[BatchSample], manifest: dict[str, Any]
) -> dict[str, Any]:
    planned = [
        (index, ids, offset >= block["warmup_frames"])
        for index, block in enumerate(manifest["blocks"], start=1)
        for offset, ids in enumerate(_input_ids(block))
    ]
    if len(samples) != len(planned) or any(
        sample.block != block or sample.ids != ids or sample.items != 1
        for sample, (block, ids, _) in zip(samples, planned, strict=True)
    ):
        raise ValueError(
            "Measured frame count, block or order differs from the speed manifest"
        )
    steady = [
        sample for sample, (_, _, timed) in zip(samples, planned, strict=True) if timed
    ]
    if len(steady) != manifest["steady_frames"]:
        raise ValueError("Steady sample count differs from the speed manifest")
    return {
        "summary": _summarize(steady),
        "ordered_ids_sha256": timed_batch_sha256(
            tuple(sample.ids for sample in steady), len(steady)
        ),
        "blocks": [
            {
                "block": block,
                "first_output_wall_ms": next(
                    sample.wall_ms for sample in samples if sample.block == block
                ),
                "whole_window_wall_ms_no_decode": sum(
                    sample.wall_ms for sample in samples if sample.block == block
                ),
            }
            for block in range(1, len(manifest["blocks"]) + 1)
        ],
    }


def _series_at(series: Sequence[MediaSeries], window: dict[str, Any]) -> MediaSeries:
    (result,) = [
        item
        for item in series
        if (item.clip_id, item.camera_id) == (window["clip_id"], window["camera_id"])
    ]
    return result


def _short_batches(
    series: Sequence[MediaSeries], manifest: dict[str, Any]
) -> list[Batch]:
    batches = []
    for window in manifest["blocks"]:
        item = _series_at(series, window)
        for source_frame, bgr in decode_frames(
            item, range(window["start"], window["stop_exclusive"])
        ):
            batches.append(
                Batch((f"{item.clip_id}/{item.camera_id}/{source_frame}",), (bgr,))
            )
    if tuple(batch.ids for batch in batches) != expected_ids(manifest["blocks"]):
        raise ValueError("Decoded short input differs from the pinned sequence")
    return batches


def _ms_since(start: int) -> float:
    return (perf_counter_ns() - start) / 1_000_000


def _long_profile(
    adapter: BenchmarkAdapter, series: MediaSeries, window: dict[str, Any]
) -> dict[str, Any]:
    environment: dict[str, object] = {}
    device = torch.device("cuda:0")
    indices = range(window["start"], window["stop_exclusive"])
    with _cuda_measurements(device, environment, dedicated_stream=True) as cuda:
        before = cuda.memory_used_bytes()
        started = perf_counter_ns()
        infer = adapter.load()
        cuda.synchronize()
        load_ms = _ms_since(started)
        after_load = cuda.memory_used_bytes()
        measurements = []
        processing_ms = 0.0
        first_output_ms = None
        anchors = set(window["sample_at_processed_counts"])
        started = perf_counter_ns()
        count = 0
        for count, (source_frame, bgr) in enumerate(
            decode_frames(series, indices), start=1
        ):
            start = perf_counter_ns()
            stages = BatchStages(cuda, adapter.backend, timed=False)
            infer((bgr,), stages)
            stages._finish()
            cuda.synchronize()
            elapsed = _ms_since(start)
            processing_ms += elapsed
            if count == 1:
                first_output_ms = elapsed
            if count in anchors:
                measurements.append(
                    {
                        "source_frame": source_frame,
                        "processed_frames": count,
                        "nvml_used_bytes": cuda.memory_used_bytes(),
                        "torch_allocated_bytes": torch.cuda.memory_allocated(device),
                        "torch_reserved_bytes": torch.cuda.memory_reserved(device),
                    }
                )
        elapsed = _ms_since(started)
        if count != len(indices) or len(measurements) != len(anchors):
            raise ValueError(
                "Long sequence did not cover its full planned interval and memory samples"
            )
        allocated, reserved = cuda.torch_peak_bytes()
        peak = max(after_load, *(row["nvml_used_bytes"] for row in measurements))
        return {
            "window": window,
            "environment": environment,
            "processed_frames": count,
            "load_ms": load_ms,
            "first_output_wall_ms_no_decode": first_output_ms,
            "total_processing_wall_ms_no_decode": processing_ms,
            "whole_clip_wall_ms_with_decode_and_snapshots": elapsed,
            "nvml_before_load_bytes": before,
            "nvml_after_load_bytes": after_load,
            "nvml_peak_minus_before_load_bytes": max(0, peak - before),
            "torch_peak_allocated_bytes": allocated,
            "torch_peak_reserved_bytes": reserved,
            "memory_by_source_position": measurements,
        }


def _case(args: argparse.Namespace) -> None:
    from speed_assets import open_adapter

    destination = args.output / args.model / args.backend
    destination.mkdir(parents=True, exist_ok=False)
    phase = "preflight"
    try:
        series = open_series(args.cohort, args.source)
        plan = args.manifest or args.output / "speed-manifest.json"
        manifest = json.loads(plan.read_bytes())
        if manifest != speed_manifest(series) or dual_sha256(plan) != args.plan_sha256:
            raise ValueError(
                "The speed manifest differs from the reproducible pinned plan"
            )
        if (args.model, args.backend) not in BASELINE_CONDITIONS:
            raise ValueError(
                "The selected condition is outside the eight pinned controls"
            )
        backend = Backend(args.backend.upper())
        torch.set_num_threads(4)
        cv2.setNumThreads(1)
        adapter, provenance = open_adapter(args.artifacts, args.model, backend)
        phase = "short"
        if args.paired_short:
            from temporal_speed import measure_control

            write_json_atomic(
                destination / "paired-speed.json",
                measure_control(
                    adapter,
                    series,
                    manifest,
                    args.plan_sha256,
                    f"{args.model}/{args.backend}",
                    provenance,
                ),
            )
            return
        case = BenchmarkCase(
            args.model,
            backend,
            1,
            "image",
            args.plan_sha256,
            {
                "execution_head": _head(),
                "host_threads": torch.get_num_threads(),
                "opencv_threads": cv2.getNumThreads(),
                "opencv_version": cv2.__version__,
                "input_decode": "predecoded OpenCV BGR",
                "state": "single-frame adapter",
                **provenance,
            },
        )
        report = benchmark(
            case,
            _short_batches(series, manifest),
            {backend: adapter},
            protocol=SHORT_PROTOCOL,
            dedicated_stream=True,
            parity_not_evaluated_reason=PARITY_REASON,
        )
        write_json_atomic(destination / "short.json", report.to_dict())
        if report.status is not Status.OK:
            raise RuntimeError(f"Short benchmark returned {report.status}")
        write_json_atomic(
            destination / "steady.json", summarize_steady(report.samples, manifest)
        )
        phase = "long"
        torch.cuda.empty_cache()
        window = manifest["long"]
        write_json_atomic(
            destination / "long.json",
            _long_profile(adapter, _series_at(series, window), window),
        )
    except Exception as error:
        write_json_atomic(
            destination / "failure.json",
            {"phase": phase, "error": str(error), "type": type(error).__name__},
        )
        raise


def _head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def _suite(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=False)
    plan = args.output / "speed-manifest.json"
    write_json_atomic(plan, speed_manifest(open_series(args.cohort, args.source)))
    plan_sha256 = dual_sha256(plan)
    common = [
        sys.executable,
        "-B",
        "-u",
        str(Path(__file__).resolve()),
        "--cohort",
        str(args.cohort),
        "--source",
        str(args.source),
        "--artifacts",
        str(args.artifacts),
        "--output",
        str(args.output),
        "case",
        "--plan-sha256",
        plan_sha256,
    ]
    outcomes = {}
    for model, backend in BASELINE_CONDITIONS:
        code = subprocess.run(
            [*common, "--model", model, "--backend", backend], check=False
        ).returncode
        outcomes[f"{model}/{backend}"] = code
        print(f"{model}/{backend}: exit {code}", flush=True)
    write_json_atomic(
        args.output / "suite.json",
        {
            "speed_manifest_sha256": plan_sha256,
            "execution_head": _head(),
            "exit_codes": outcomes,
        },
    )
    if any(outcomes.values()):
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "source", "artifacts", "output"):
        parser.add_argument(
            f"--{name}", required=True, type=lambda item: Path(item).resolve()
        )
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("suite")
    actions.add_parser("manifest")
    case = actions.add_parser("case")
    case.add_argument("--model", required=True)
    case.add_argument("--backend", choices=("pt16", "trt16"), required=True)
    case.add_argument("--plan-sha256", required=True)
    case.add_argument("--manifest", type=Path)
    case.add_argument("--paired-short", action="store_true")
    args = parser.parse_args()
    if args.action == "suite":
        _suite(args)
    elif args.action == "case":
        _case(args)
    else:
        write_json_atomic(
            args.output, speed_manifest(open_series(args.cohort, args.source))
        )


if __name__ == "__main__":
    main()
