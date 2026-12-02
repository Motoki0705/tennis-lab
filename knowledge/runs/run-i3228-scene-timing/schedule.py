"""List-schedule the measured clip DAG with one GPU and bounded CPU concurrency."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from graphlib import TopologicalSorter
from heapq import heappop, heappush
from math import inf
from typing import Any

HOST_RESOURCES = {"cpu", "writer"}


@dataclass(frozen=True)
class Task:
    seconds: float
    resource: str
    parents: tuple[str, ...]
    group: str


def schedule(
    tasks: dict[str, Task], workers: int, *, serial: bool = False
) -> tuple[dict[str, tuple[float, float]], float]:
    """Pick the ready task with the longest remaining dependency path."""
    if workers < 1:
        raise ValueError("The schedule requires at least one CPU worker")
    topo = TopologicalSorter({key: task.parents for key, task in tasks.items()})
    order = tuple(topo.static_order())
    remaining = {key: len(task.parents) for key, task in tasks.items()}
    successors: dict[str, list[str]] = defaultdict(list)
    for key, task in tasks.items():
        for parent in task.parents:
            successors[parent].append(key)
    critical: dict[str, float] = {}
    for key in reversed(order):
        critical[key] = tasks[key].seconds + max(
            (critical[child] for child in successors[key]), default=0.0
        )
    capacity = (
        {"cpu": workers, "writer": 1, "gpu": 1, "copy": 1}
        if not serial
        else {"serial": 1}
    )
    ready: dict[str, list[tuple[float, str]]] = {name: [] for name in capacity}
    pending: list[tuple[float, str, str]] = []
    windows = {}
    now = 0.0

    def enqueue(key: str) -> None:
        resource = "serial" if serial else tasks[key].resource
        heappush(ready[resource], (-critical[key], key))

    for key in order:
        if remaining[key] == 0:
            enqueue(key)
    while len(windows) < len(tasks) or pending:
        for resource, waiting in ready.items():
            while waiting and capacity[resource]:
                _, key = heappop(waiting)
                end = now + tasks[key].seconds
                capacity[resource] -= 1
                windows[key] = (now, end)
                heappush(pending, (end, key, resource))
        if not pending:
            raise RuntimeError("No runnable work in scheduled DAG")
        now = pending[0][0]
        while pending and pending[0][0] == now:
            _, key, resource = heappop(pending)
            capacity[resource] += 1
            for child in successors[key]:
                remaining[child] -= 1
                if remaining[child] == 0:
                    enqueue(child)
    return windows, max(critical.values(), default=0.0)


def cpu_exposure(tasks, windows):
    busy = sorted(windows[key] for key in tasks if tasks[key].resource == "gpu")
    gpu = deque(busy)
    covered: Counter[str] = Counter()
    total: Counter[str] = Counter()
    cpu = sorted(
        (windows[key], task.group)
        for key, task in tasks.items()
        if task.resource in HOST_RESOURCES
    )
    for (start, end), group in cpu:
        while gpu and gpu[0][1] <= start:
            gpu.popleft()
        overlap = 0.0
        for left, right in gpu:
            if left >= end:
                break
            overlap += max(0.0, min(right, end) - max(left, start))
        covered[group] += overlap
        total[group] += end - start
    return {
        group: {
            "wall_s": work,
            "overlap_s": covered[group],
            "exposed_s": work - covered[group],
            "wall_over_overlap": work / covered[group]
            if covered[group] > 1e-6
            else None,
        }
        for group, work in total.items()
    }


def task_graph(
    clips,
    gpu_estimates,
    *,
    multiview: bool,
    scenario: str,
    chunks: int = 8,
    active_clips: int = 4,
    bandwidth: float = 16.0,
    speedups: dict[str, float] | None = None,
    compute_scales: dict[str, float] | None = None,
) -> dict[str, Task]:
    """Build stage dependencies for either standard alone or standard then multiview."""
    if scenario not in {"kernel", "span", "transfer", "prefetch", "async"}:
        raise ValueError(f"Unknown scheduling scenario: {scenario}")
    tasks: dict[str, Task] = {}

    def add_clip(clip, row, after):
        gpu = gpu_estimates[clip]
        standard = row["standard"]
        host = row["host"]

        def add(
            name: str,
            seconds: float,
            parents=(),
            *,
            group: str | None = None,
            resource: str = "cpu",
        ):
            group = name if group is None else group
            if resource in HOST_RESOURCES and speedups and group in speedups:
                seconds /= speedups[group]
            key = f"{clip}/{name}"
            if key in tasks or seconds < 0:
                raise ValueError(f"Invalid scheduled task: {key}, {seconds}")
            tasks[key] = Task(seconds, resource, tuple(parents), group)
            return key

        def progress_task(stage, state, seconds, parents):
            return add(
                f"{stage}/progress/{state}",
                seconds,
                parents,
                group="progress",
                resource="writer",
            )

        def cpu(stage, parents):
            measure = standard[stage]
            write_time = measure["progress"]["wall_s"] / 2
            work = measure["service"]["wall_s"] - 2 * write_time
            if compute_scales and stage in compute_scales:
                work -= measure["compute"]["wall_s"] * (1 - compute_scales[stage])
            start = progress_task(stage, "begin", write_time, parents)
            finish = add(stage, work, (start,))
            return progress_task(stage, "end", write_time, (finish,))

        def model(name, parents, prep, post, batches=1, progress=0.0):
            spec = gpu[name]
            compute = spec["kernel_seconds"]
            transfers = [
                spec[key] / (bandwidth * 1e9) for key in ("h2d_bytes", "d2h_bytes")
            ]
            if scenario == "span":
                compute = spec["recorded_span_seconds_sensitivity"]
                transfers = [0.0, 0.0]
            if scenario == "kernel":
                transfers = [0.0, 0.0]
            count = min(batches, chunks) if scenario in {"prefetch", "async"} else 1
            if progress:
                parents = (progress_task(name, "begin", progress / 2, parents),)
            ready, device, finished = [], [], []
            for index in range(count):
                prefix = f"{name}/{index}"
                prep_deps = (
                    *parents,
                    *ready[-1:],
                    *(finished[index - 2 : index - 1] if index >= 2 else ()),
                )
                front = add(
                    f"{prefix}/pre", prep / count, prep_deps, group=f"{name}/pre"
                )
                ready.append(front)
                compute_deps = (front, *device[-1:])
                if scenario == "async":
                    upload = add(
                        f"{prefix}/h2d",
                        transfers[0] / count,
                        (front,),
                        group=name,
                        resource="copy",
                    )
                    compute_deps = (upload, *device[-1:])
                elapsed = compute if scenario == "async" else compute + sum(transfers)
                body = add(
                    f"{prefix}/gpu",
                    elapsed / count,
                    compute_deps,
                    group=name,
                    resource="gpu",
                )
                device.append(body)
                if scenario == "async":
                    body = add(
                        f"{prefix}/d2h",
                        transfers[1] / count,
                        (body,),
                        group=name,
                        resource="copy",
                    )
                finished.append(
                    add(
                        f"{prefix}/post",
                        post / count,
                        (body, *finished[-1:]),
                        group=f"{name}/post",
                    )
                )
            if progress:
                return progress_task(name, "end", progress / 2, finished[-1:])
            return finished[-1]

        def observed_model(name, parents):
            data = host[name]
            return model(
                name,
                parents,
                data["pre"]["wall_s"],
                data["post"]["wall_s"],
                data["batches"],
                row["model_progress_wall_s"].get(name, 0.0),
            )

        gate = add("admit", 0.0, after)
        court = cpu("court_detection", (gate,))
        calibration = cpu("court_calibration", (court,))
        dino = observed_model("dino", (gate,))
        pose_features = observed_model("vitpose", (dino,))
        appearance = observed_model("clip_observation", (dino, pose_features))
        tracking = cpu("person_tracking", (dino, pose_features, appearance))
        selection = cpu("player_selection", (tracking, calibration))
        poses = cpu("pose_estimation", (selection,))
        side = cpu("court_side", (calibration, selection))
        assoc = row["association"]
        association = model(
            "clip_association",
            (side, selection),
            assoc["pre"]["wall_s"],
            assoc["post"]["wall_s"],
            progress=row["model_progress_wall_s"]["clip_association"],
        )
        alignment = cpu("camera_alignment", (association, poses, side, calibration))
        triangulation = cpu("player_triangulation", (alignment, poses, association))
        views = cpu("body_view_selection", (alignment, poses, association))
        hmr2 = observed_model("hmr2", (views,))
        gvh = model(
            "gvhmr", (hmr2, views), 0, 0, progress=row["model_progress_wall_s"]["gvhmr"]
        )
        placement = cpu("body_placement", (views, triangulation, gvh))
        scene = cpu("scene_assembly", (triangulation, placement, alignment))
        events = cpu("event_detection", (scene,))
        export = add("standard_export", row["export"]["wall_s"], (events,))
        marker = add("standard_marker", row["publication"]["wall_s"], (export,))

        if multiview:
            mv = row["multiview"]
            candidates = add(
                "multiview_pose", mv["multiview_pose"]["wall_s"], (marker,)
            )
            tracks = add(
                "multiview_tracking", mv["multiview_tracking"]["wall_s"], (candidates,)
            )
            prep = add(
                "multiview_prepare", mv["multiview_prepare"]["wall_s"], (tracks,)
            )
            mv_hmr = observed_model("multiview_hmr2", (prep,))
            mv_gvh = model("multiview_gvhmr", (mv_hmr, prep), 0, 0)
            body = add(
                "multiview_placement",
                mv["multiview_placement"]["wall_s"],
                (mv_gvh, tracks, prep),
            )
            assembled = add(
                "multiview_assembly", mv["multiview_assembly"]["wall_s"], (body, tracks)
            )
            marker = add(
                "multiview_export", mv["multiview_export"]["wall_s"], (assembled,)
            )
        return marker

    previous = []
    for clip, row in clips.items():
        dependency = (previous[-active_clips],) if len(previous) >= active_clips else ()
        previous.append(add_clip(clip, row, dependency))
    return tasks


def workload(clips, estimates, *, measured_scales=None) -> dict[str, Any]:
    grouped = {}
    for multiview in (False, True):
        label = "standard_then_multiview" if multiview else "standard"
        args = {"multiview": multiview}
        baseline = task_graph(
            clips, estimates, **args, scenario="kernel", active_clips=len(clips)
        )
        work = {
            "gpu": sum(
                task.seconds for task in baseline.values() if task.resource == "gpu"
            ),
            "cpu": sum(
                task.seconds
                for task in baseline.values()
                if task.resource in HOST_RESOURCES
            ),
        }
        single_clip_paths = {
            clip: schedule(
                {
                    key: task
                    for key, task in baseline.items()
                    if key.startswith(clip + "/")
                },
                4,
            )[1]
            for clip in clips
        }
        sizes = {
            "kernel": schedule(baseline, 1, serial=True)[0],
            "transfer": schedule(
                task_graph(clips, estimates, **args, scenario="transfer"),
                1,
                serial=True,
            )[0],
            "span": schedule(
                task_graph(clips, estimates, **args, scenario="span"), 1, serial=True
            )[0],
        }
        cases = {}
        for scenario in ("kernel", "span", "transfer", "prefetch", "async"):
            graph = task_graph(clips, estimates, **args, scenario=scenario)
            cases[scenario] = {}
            for workers in (1, 2, 4, 6, 8):
                timeline, path = schedule(graph, workers)
                cases[scenario][str(workers)] = {
                    "makespan_s": max(end for _, end in timeline.values()),
                    "critical_path_s": path,
                    "exposure": cpu_exposure(graph, timeline) if workers == 4 else {},
                }
        graph = task_graph(clips, estimates, **args, scenario="async")
        base, _ = schedule(graph, 4)
        initial = max(end for _, end in base.values())
        impacts = {}
        for group in sorted(
            {task.group for task in graph.values() if task.resource in HOST_RESOURCES}
            - {"admit"}
        ):
            impacts[group] = {}
            for ratio in (1.25, 1.5, 2.0, inf):
                variant = task_graph(
                    clips, estimates, **args, scenario="async", speedups={group: ratio}
                )
                timeline, _ = schedule(variant, 4)
                impacts[group][str(ratio)] = initial - max(
                    end for _, end in timeline.values()
                )
        sensitivities = {}
        for bandwidth in (8, 24):
            graph = task_graph(
                clips, estimates, **args, scenario="async", bandwidth=bandwidth
            )
            windows, _ = schedule(graph, 4)
            sensitivities[f"{bandwidth}_GBps"] = max(end for _, end in windows.values())
        for chunk_count in (4, 16):
            graph = task_graph(
                clips, estimates, **args, scenario="async", chunks=chunk_count
            )
            windows, _ = schedule(graph, 4)
            sensitivities[f"{chunk_count}_chunks"] = max(
                end for _, end in windows.values()
            )
        # Alternative ordering changes admission only. Output identity still belongs to each clip.
        descending = dict(sorted(clips.items(), key=lambda pair: -pair[1]["frames"]))
        graph = task_graph(descending, estimates, **args, scenario="async")
        windows, _ = schedule(graph, 4)
        sensitivities["longest_first"] = max(end for _, end in windows.values())
        for stage, ratio in (measured_scales or {}).items():
            graph = task_graph(
                clips,
                estimates,
                **args,
                scenario="async",
                compute_scales={stage: ratio},
            )
            windows, _ = schedule(graph, 4)
            sensitivities[f"{stage}_measured_probe"] = max(
                end for _, end in windows.values()
            )
        grouped[label] = {
            "kernel_gpu_floor_s": work["gpu"],
            "cpu_service_s": work["cpu"],
            "single_clip_critical_path_s": single_clip_paths,
            "serial_s": {
                case: max(end for _, end in timeline.values())
                for case, timeline in sizes.items()
            },
            "schedules": cases,
            "async_4worker_sensitivities_s": sensitivities,
            "async_4worker_counterfactual_savings_s": impacts,
        }
    return grouped
