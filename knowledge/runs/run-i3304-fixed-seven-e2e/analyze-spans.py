"""Decompose fixed-seven E2E recordings using span intervals and sampled NVML."""

from __future__ import annotations

import argparse
import json
import mmap
import runpy
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import replace
from heapq import heappop, heappush
from itertools import pairwise
from pathlib import Path
from typing import Any

from src.utils.inference_timing import _GpuTimeline

Event = dict[str, Any]
Interval = tuple[int, int]
NS = 1_000_000_000
ALIASES = {
    "DINO": "dino",
    "ViTPose": "vitpose",
    "HMR2": "hmr2",
    "CLIP-ReID": "clip",
    "GVHMR": "gvhmr",
    "GVHMR-network": "gvhmr",
}
MODELS = ("dino", "vitpose", "clip", "hmr2", "gvhmr")
EVENT_PREFIX = b'{"id":'
CPU_STAGES = {
    "artifact_load",
    "cuda_sync",
    "decode",
    "decode_queue_wait",
    "inference",
    "measurement",
    "model_load",
    "model_unload",
    "planning",
    "postprocess",
    "preprocess",
    "progress_write",
    "publication",
    "save",
    "transfer",
    "video_read",
}


def header(path: Path) -> tuple[Event, list[Event], int]:
    with (
        path.open("rb") as file,
        mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as trace,
    ):
        sample = trace.find(b',"resource_samples":[')
        timings = trace.find(b'],"timings":', sample + 1)
        events = trace.find(b',"events":[', timings + 1)
        if not 0 < sample < timings < events or trace[-3:] != b"]}\n":
            raise ValueError(f"Incomplete recording {path}")
        info = json.loads(trace[:sample] + trace[timings + 1 : events] + b"}")
        samples = json.loads(trace[sample + len(b',"resource_samples":') : timings + 1])
    if (
        info["schema"] != "inference_recording_v1"
        or info["status"] != "complete"
        or info["measurement_errors"]
    ):
        raise ValueError(f"Recording did not complete cleanly {path}")
    return info, samples, events + len(b',"events":[')


def events_from(path: Path, offset: int) -> Iterator[Event]:
    # The recorder writes top-level events in ID order, as in the i2363 analyzer.
    with path.open("rb") as stream:
        stream.seek(offset)
        if stream.read(len(EVENT_PREFIX)) != EVENT_PREFIX:
            raise ValueError(f"Expected events in {path}")
        tail = b""
        last_id = -1
        while block := stream.read(4 * 1024 * 1024):
            chunks = (tail + block).split(b"}," + EVENT_PREFIX)
            tail = chunks.pop()
            for raw in chunks:
                event = json.loads(EVENT_PREFIX + raw + b"}")
                if event["id"] <= last_id:
                    raise ValueError(f"Event IDs are not increasing in {path}")
                last_id = event["id"]
                yield event
        last = json.loads(EVENT_PREFIX + tail[:-3])
        if last["id"] <= last_id:
            raise ValueError(f"Final event ID is not increasing in {path}")
        yield last


def union(intervals: list[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(end, merged[-1][1])
        else:
            merged.append((start, end))
    return merged


def length(intervals: list[Interval]) -> int:
    return sum(end - start for start, end in intervals)


def with_nvml(intervals: list[Interval], gpu: _GpuTimeline) -> dict[str, float]:
    cover = busy = weighted = 0
    for start, end in intervals:
        count, run, utilization = gpu.overlap(start, end)
        cover += count
        busy += run
        weighted += utilization
    return {
        "wall_s": length(intervals) / NS,
        "nvml_observed_s": cover / NS,
        "nvml_active_sample_s": busy / NS,
        "nvml_zero_sample_s": (cover - busy) / NS,
        "nvml_mean_pct_when_observed": weighted / cover if cover else 0.0,
    }


def complement(intervals: list[Interval], end: int) -> list[Interval]:
    edges = [(0, 0), *intervals, (end, end)]
    return [
        (left[1], right[0]) for left, right in pairwise(edges) if left[1] < right[0]
    ]


def category(stage: str, attrs: Event) -> str:
    node = str(attrs.get("node", "")).split("/")[0]
    operation = str(attrs.get("operation", ""))
    if stage in {"postprocess", "preprocess", "inference"} and node:
        return f"{stage}/{node}"
    if (
        stage in {"measurement", "publication", "planning", "postprocess", "preprocess"}
        and operation
    ):
        return f"{stage}/{operation}"
    return stage


def outside_attribution(
    intervals: list[tuple[int, int, int, str]],
    gaps: list[Interval],
    gpu: _GpuTimeline,
) -> dict[str, dict[str, float]]:
    """Assign each gap instant to the deepest active measured span, then the latest."""
    intervals.sort()
    priority: list[tuple[int, int, int, str]] = []
    seconds: Counter[str] = Counter()
    observed: Counter[str] = Counter()
    active: Counter[str] = Counter()
    i = 0
    for left, right in gaps:
        at = left
        while at < right:
            while i < len(intervals) and intervals[i][0] <= at:
                start, end, depth, label = intervals[i]
                if end > at:
                    heappush(priority, (-depth, -start, end, label))
                i += 1
            while priority and priority[0][2] <= at:
                heappop(priority)
            window = min(right, intervals[i][0] if i < len(intervals) else right)
            if priority:
                _, _, end, label = priority[0]
                window = min(window, end)
            else:
                label = "unattributed"
            cover, busy, _ = gpu.overlap(at, window)
            seconds[label] += window - at
            observed[label] += cover
            active[label] += busy
            at = window
        # New events wholly inside a preceding model interval are advanced on the next gap.
    if seconds.total() != length(gaps):
        raise ValueError(
            "The outside-time attribution does not cover the model-free windows"
        )
    return {
        label: {
            "wall_s": value / NS,
            "nvml_observed_s": observed[label] / NS,
            "nvml_active_sample_s": active[label] / NS,
            "nvml_zero_sample_s": (observed[label] - active[label]) / NS,
        }
        for label, value in seconds.most_common()
    }


def summarize(path: Path, cli_s: float, *, recorder_aliases: bool) -> Event:
    info, samples, offset = header(path)
    total_ns = round(NS * info["total_wall_seconds"])
    timeline = _GpuTimeline(samples)
    model_intervals: dict[str, list[Interval]] = defaultdict(list)
    recorder_intervals: dict[str, list[Interval]] = defaultdict(list)
    inference_intervals: dict[str, list[Interval]] = defaultdict(list)
    model_stages: dict[str, list[Interval]] = defaultdict(list)
    cpu_intervals: list[tuple[int, int, int, str]] = []
    count = 0
    for event in events_from(path, offset):
        count += 1
        attrs, stage = event["attributes"], event["stage"]
        start, end = event["start_ns"], event["end_ns"]
        if not 0 <= start <= end <= total_ns:
            raise ValueError(f"Span outside recording clock in {path}: {event['id']}")
        label = attrs.get("model")
        model = ALIASES.get(label, label)
        if model in MODELS:
            bounds = start, end
            model_intervals[model].append(bounds)
            recorder_intervals[model if recorder_aliases else label].append(bounds)
            model_stages[stage].append(bounds)
            if stage == "inference":
                inference_intervals[model].append(bounds)
        elif stage in CPU_STAGES and start < end:
            cpu_intervals.append((start, end, event["depth"], category(stage, attrs)))
    per_model = {}
    model_windows = []
    inference_windows = []
    for label, spans in recorder_intervals.items():
        recorded = info["timings"]["by_model"][label]["wall_seconds"]
        if abs(length(union(spans)) / NS - recorded) > 1e-5:
            raise ValueError(f"Span union for {label} disagrees with recorder {path}")
    for model in MODELS:
        inclusive = model_intervals[model]
        covered = union(inclusive)
        inference = union(inference_intervals[model])
        model_windows.extend(covered)
        inference_windows.extend(inference)
        per_model[model] = {
            "span_count": len(inclusive),
            "span_inclusive_sum_s": length(inclusive) / NS,
            "span_union_s": length(covered) / NS,
            "inference_stage_union_s": length(inference) / NS,
        }
    covered = union(model_windows)
    inference = union(inference_windows)
    outside = complement(covered, total_ns)
    return {
        "events": count,
        "recording_wall_s": total_ns / NS,
        "cli_wall_s": cli_s,
        "outside_recording_wall_s": cli_s - total_ns / NS,
        "models": per_model,
        "span_inclusive_sum_s": sum(
            row["span_inclusive_sum_s"] for row in per_model.values()
        ),
        "sum_of_individual_model_unions_s": length(model_windows) / NS,
        "all_model_span_union": with_nvml(covered, timeline),
        "all_inference_stage_union": with_nvml(inference, timeline),
        "span_union_outside_inference_s": (length(covered) - length(inference)) / NS,
        "model_stage_unions_s": {
            stage: length(union(v)) / NS for stage, v in model_stages.items()
        },
        "no_model_span": with_nvml(outside, timeline),
        "no_model_span_attribution": outside_attribution(
            cpu_intervals, outside, timeline
        ),
    }


def c1_barrier(c1: Path) -> Event:
    module = runpy.run_path(str(c1 / "schedule.py"))
    cpu = json.loads((c1 / "cpu-results.json").read_text())["clips"]
    estimates = json.loads((c1 / "gpu-estimates.json").read_text())["clips"]
    original = json.loads((c1 / "schedule-results.json").read_text())
    task_graph, schedule = module["task_graph"], module["schedule"]
    async_ = task_graph(cpu, estimates, multiview=True, scenario="async")
    separate = {
        key: replace(
            task,
            parents=tuple(
                parent
                for parent in task.parents
                if parent.split("/")[2].startswith("multiview_")
            ),
        )
        for key, task in async_.items()
        if key.split("/")[2].startswith("multiview_")
    }
    # Give the multiview-only run the same four-clip admission limit as the C1 DAG.
    for i, clip in enumerate(cpu):
        if i >= 4:
            earlier = list(cpu)[i - 4]
            key = f"{clip}/multiview_pose"
            separate[key] = replace(
                separate[key], parents=(f"{earlier}/multiview_export",)
            )
    scaled_graph = task_graph(cpu, estimates, multiview=False, scenario="async")
    standard = max(right for _, right in schedule(scaled_graph, 4)[0].values())
    chained = max(right for _, right in schedule(async_, 4)[0].values())
    mv = max(right for _, right in schedule(separate, 4)[0].values())
    for key, wall in (("standard", standard), ("standard_then_multiview", chained)):
        if abs(wall - original[key]["schedules"]["async"]["4"]["makespan_s"]) > 1e-6:
            raise ValueError(f"C1 schedule replay differs for {key}")
    mapping = {model: (model,) for model in MODELS} | {
        "clip": ("clip_observation", "clip_association")
    }
    kernel = {
        model: sum(
            spec[k]["kernel_seconds"] for spec in estimates.values() for k in keys
        )
        for model, keys in mapping.items()
    }
    return {
        "standard_prefetch_shared_copy_wall_s": original["standard"]["schedules"][
            "prefetch"
        ]["4"]["makespan_s"],
        "standard_async_wall_s": standard,
        "multiview_if_started_after_standard_wall_s": mv,
        "original_chained_async_wall_s": chained,
        "chained_async_with_barrier_wall_s": standard + mv,
        "barrier_added_s": standard + mv - chained,
        "standard_async_kernel_estimate_by_model_s": kernel,
        "multiview_kernel_estimate_by_model_s": {
            model: sum(
                spec[f"multiview_{model}"]["kernel_seconds"]
                for spec in estimates.values()
            )
            for model in ("hmr2", "gvhmr")
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    p.add_argument(
        "--c1", type=Path, default=Path("knowledge/runs/run-i3228-scene-timing")
    )
    args = p.parse_args()
    performance = json.loads((args.run_dir / "performance-summary.json").read_text())
    result = {"c1": c1_barrier(args.c1), "after": {}}
    for phase in ("standard", "multiview-run"):
        row = performance["arms"]["after"][phase]
        result["after"][phase] = summarize(
            args.run_dir / row["recording"],
            row["wall_seconds"],
            recorder_aliases=phase == "standard",
        )
        print(phase, result["after"][phase]["events"], "events", flush=True)
    outfile = args.run_dir / "span-decomposition.json"
    outfile.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(outfile)


if __name__ == "__main__":
    main()
