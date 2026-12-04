"""Estimate fixed-seven queue occupancy from C1 and the earlier local runs."""

from __future__ import annotations

import json
import runpy
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import median


def read(path: Path):
    return json.loads(path.read_bytes())


def timing(run: Path) -> dict:
    (recording,) = run.rglob("recording*.json")
    report = read(recording)
    if report["status"] != "complete" or report["measurement_errors"]:
        raise ValueError(f"Incomplete recording: {recording}")
    stages = report["stage_wall_seconds"]
    return {
        "path": str(recording),
        "explicit_cold_overhead_s": sum(
            stages.get(stage, 0.0)
            for stage in ("measurement", "model_load", "model_unload")
        ),
    }


def main() -> None:
    repo = Path.cwd()
    outputs = repo.parents[2] / ".worktree-outputs"
    c1_root = outputs / "parent-3226-issue-3228-primary/i3228-cpu"
    graph_root = outputs / "parent-3226-issue-3300-primary/i3300-in-order"
    graph_replay = outputs / "parent-3226-issue-3303-primary/i3303-triangulation"
    scope = runpy.run_path(str(graph_replay / "external-rss-schedule.py"))
    schedule, graph, tri, reference, _ = scope["model"](graph_root, c1_root)
    bundle = repo / "knowledge/runs/run-i3228-scene-timing"
    saved = read(bundle / "schedule-results.json")
    work = read(bundle / "gpu-estimates.json")["clips"]
    counts = {
        name: sum(clip[name]["items"] for clip in work.values())
        for name in ("dino", "vitpose")
    }
    original_model_seconds = {
        name: sum(task.seconds for task in graph.values() if task.group == name)
        for name in counts
    }

    prefetch = outputs / "parent-3226-issue-3301-primary/i3301"
    runs = prefetch / "invariant-recheck-v2/focused"
    observed = defaultdict(list)
    for result in sorted(runs.glob("*-omp2/summary.json")):
        trial = result.parent.name.split("-")[1]
        rows = read(result)["stages"]
        for name, model in (("dino", "DINO"), ("vitpose", "ViTPose")):
            input_rows = sum(shape[0] for shape in rows[model]["shape_order"])
            if name == "vitpose":
                input_rows /= (
                    2  # The saved shape includes original and reflected crops.
                )
            observed[trial, name].append(rows[model]["wall_s"] / input_rows)
    if set(observed) != {
        (arm, name) for arm in ("base", "candidate") for name in counts
    } or any(len(rates) != 2 for rates in observed.values()):
        raise ValueError(
            "Expected two prior warm trials of each model for each version"
        )
    extrapolated_model_seconds = {
        arm: {name: counts[name] * median(observed[arm, name]) for name in counts}
        for arm in ("base", "candidate")
    }

    split_experiment = read(graph_replay / "external-rss-v1/schedule.json")
    triangulation = split_experiment["cases"]["A"]["per_clip_mean_wall_s"]
    for clip, (key, _, overhead) in tri.items():
        graph[key] = replace(graph[key], seconds=triangulation[clip] + overhead)
    for key, task in graph.items():
        if task.group in counts:
            scale = (
                extrapolated_model_seconds["candidate"][task.group]
                / original_model_seconds[task.group]
            )
            graph[key] = replace(task, seconds=task.seconds * scale)
    windows, _ = schedule(graph, 4)
    improved_service = max(stop for _, stop in windows.values())

    batch = (
        outputs / "parent-3226-issue-3300-primary/i3300-cpu-workers/review-cf3945930-v1"
    )
    cold = {
        "before_standard": timing(prefetch / "clip037-pair-v2/before"),
        "before_multiview": timing(batch / "multiview-w1"),
        "after_standard": timing(batch / "standard-w4"),
        "after_multiview": timing(batch / "multiview-w4"),
    }
    previous = read(repo / "knowledge/runs/run-i2363-trt-player-video/performance.json")
    standard_start_and_finish = (
        (previous["cli_wall_seconds"] - previous["recording_wall_seconds"])
        * 5376
        / 46228
    )
    c1_before = saved["standard_then_multiview"]["serial_s"]["kernel"]
    c1_before_transfer = saved["standard_then_multiview"]["serial_s"]["transfer"]
    c1_after = saved["standard_then_multiview"]["schedules"]["async"]["4"]["makespan_s"]
    before_warm_service = c1_before + sum(
        extrapolated_model_seconds["base"][name] - original_model_seconds[name]
        for name in counts
    )
    before_fixed = sum(
        cold[f"before_{stage}"]["explicit_cold_overhead_s"]
        for stage in ("standard", "multiview")
    )
    after_fixed = sum(
        cold[f"after_{stage}"]["explicit_cold_overhead_s"]
        for stage in ("standard", "multiview")
    )
    before = c1_before_transfer + before_fixed + standard_start_and_finish
    after = improved_service + after_fixed + standard_start_and_finish
    before_warm = before_warm_service + before_fixed + standard_start_and_finish
    cpu_stages = reference["external_stage_wall_s"]
    result = {
        "clips": {key: value["frames"] for key, value in work.items()},
        "c1_seconds": {
            "before": c1_before,
            "after": c1_after,
            "combined": c1_before + c1_after,
        },
        "original_graph_model_seconds": original_model_seconds,
        "fitted_model_seconds": extrapolated_model_seconds,
        "model_items": counts,
        "cold_overhead": cold,
        "standard_startup_and_finish_seconds_per_arm": standard_start_and_finish,
        "improved_service_seconds": improved_service,
        "planning_seconds": {
            "before": before,
            "after": after,
            "combined": before + after,
            "combined_with_old_warm_model_rates": before_warm + after,
            "cpu_only_stages_seconds_per_arm": cpu_stages,
            "combined_excluding_cpu_only_stages": before + after - 2 * cpu_stages,
            "warm_combined_excluding_cpu_only_stages": before_warm
            + after
            - 2 * cpu_stages,
        },
    }
    target = Path(__file__).with_name("estimate.json")
    target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["planning_seconds"], indent=2))


if __name__ == "__main__":
    main()
