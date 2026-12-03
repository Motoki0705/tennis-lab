"""Interval statistics for inference recordings."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Literal

Interval = tuple[int, int]
Event = Mapping[str, Any]
TimingClock = Literal["wall", "thread_cpu", "process_cpu"]
_CPU_WORK = {"decode", "video_read", "preprocess", "postprocess", "artifact_load",
             "save", "publication", "planning", "progress_write"}


class _GpuTimeline:
    """Integrate adjacent samples, leaving intervals with missing telemetry unknown."""

    def __init__(self, samples: Sequence[Event]) -> None:
        self._times = [s["at_ns"] for s in samples]
        self._prefix: list[tuple[int, int, int]] = [(0, 0, 0)]
        self._levels: list[tuple[int, int, int]] = []
        for before, after in pairwise(samples):
            left, right = before["gpu"], after["gpu"]
            # NVML utilization measures a preceding window. Attribute the sample at
            # the end of each interval, and require matching devices at both ends.
            utilization = max((gpu["utilization_percent"] for gpu in right.values()), default=0)
            covered = int(bool(right) and right.keys() == left.keys())
            level = (covered, covered * int(utilization > 0), covered * utilization)
            self._levels.append(level)
            ns = after["at_ns"] - before["at_ns"]
            prev_covered, prev_busy, prev_utilization = self._prefix[-1]
            self._prefix.append((prev_covered + covered * ns, prev_busy + level[1] * ns,
                                 prev_utilization + level[2] * ns))

    def _at(self, position: int) -> tuple[int, int, int]:
        index = bisect_right(self._times, position) - 1
        if index < 0:
            return 0, 0, 0
        covered, busy, utilization = self._prefix[index]
        if index < len(self._levels):
            distance = position - self._times[index]
            level = self._levels[index]
            return covered + level[0] * distance, busy + level[1] * distance, utilization + level[2] * distance
        return covered, busy, utilization

    def overlap(self, start: int, end: int) -> tuple[int, int, int]:
        a_covered, a_busy, a_utilization = self._at(start)
        b_covered, b_busy, b_utilization = self._at(end)
        return b_covered - a_covered, b_busy - a_busy, b_utilization - a_utilization


def _clock_interval(event: Event, clock: str) -> Interval:
    start = event[f"{clock}_start_ns"]
    return start, start + event[f"{clock}_ns"]


@dataclass(slots=True)
class _GroupTimes:
    wall_ns: int
    thread_cpu_ns: int
    process_cpu_ns: int
    gpu_observed_ns: int
    gpu_active_ns: int
    gpu_percent_ns: int

    def result(self) -> dict[str, Any]:
        return {
            "wall_seconds": self.wall_ns / 1e9,
            "thread_cpu_seconds": self.thread_cpu_ns / 1e9,
            "process_cpu_seconds": self.process_cpu_ns / 1e9,
            "gpu_observed_wall_seconds": self.gpu_observed_ns / 1e9,
            "gpu_active_fraction": self.gpu_active_ns / self.gpu_observed_ns if self.gpu_observed_ns else None,
            "gpu_mean_utilization_percent": self.gpu_percent_ns / self.gpu_observed_ns if self.gpu_observed_ns else None,
        }


IdleKey = tuple[str, str, str, str, str]


def _idle_cpu(events: Sequence[Event], gpu: _GpuTimeline, model_aliases: Mapping[str, str],
              rows: dict[IdleKey, tuple[float, int]], *, children: Callable[[int], Iterable[Event]]) -> None:
    for event in events:
        stage, attrs = event["stage"], event["attributes"]
        if stage not in _CPU_WORK or str(attrs.get("device", "")).startswith("cuda"):
            continue
        start, end = event["start_ns"], event["end_ns"]
        cpu = event["thread_cpu_ns"]
        exclusive_wall = end - start
        covered, busy, _ = gpu.overlap(start, end)
        idle = covered - busy
        if not idle or not cpu:
            continue
        for child in children(event["id"]):
            if child["native_thread_id"] != event["native_thread_id"]:
                continue
            child_start, child_end = child["start_ns"], child["end_ns"]
            cpu -= child["thread_cpu_ns"]
            exclusive_wall -= child_end - child_start
            child_covered, child_busy, _ = gpu.overlap(child_start, child_end)
            idle -= child_covered - child_busy
        if idle > 0 and cpu > 0 and exclusive_wall > 0:
            model = str(attrs.get("model") or "")
            key = (stage, attrs.get("operation", ""), str(attrs.get("node") or ""),
                   model_aliases.get(model, model), event["thread_role"])
            previous_cpu, previous_wall = rows.get(key, (0., 0))
            rows[key] = previous_cpu + cpu * idle / exclusive_wall, previous_wall + idle


class TimingSummary:
    """Summarize interval unions and GPU sample overlap by inference group."""

    def __init__(self, samples: Sequence[Event], model_aliases: Mapping[str, str]) -> None:
        self.gpu = _GpuTimeline(samples)
        self.model_aliases = model_aliases
        self.stages: dict[str, _GroupTimes] = {}
        self.nodes: dict[str, _GroupTimes] = {}
        self.clip_nodes: dict[str, dict[str, _GroupTimes]] = defaultdict(dict)
        self.models: dict[str, _GroupTimes] = {}
        self.idle: dict[IdleKey, tuple[float, int]] = {}

    def add(self, events: Sequence[Event]) -> None:
        by_parent: dict[int, list[Event]] = defaultdict(list)
        for event in events:
            if event["parent_id"] is not None:
                by_parent[event["parent_id"]].append(event)

        def ordered(clock: TimingClock) -> Iterable[Event]:
            field = "start_ns" if clock == "wall" else f"{clock}_start_ns"
            return sorted(events, key=lambda event: event[field])

        self.add_ordered(ordered, lambda identifier: by_parent.get(identifier, ()))

    def _event_groups(self, event: Event) -> Iterator[tuple[dict[str, _GroupTimes], str]]:
        yield self.stages, event["stage"]
        attrs = event["attributes"]
        if model := attrs.get("model"):
            yield self.models, self.model_aliases.get(model, model)
        addresses = attrs.get("batch_nodes")
        if addresses is None and attrs.get("node"):
            addresses = ((attrs.get("clip_id"), attrs["node"]),)
        if addresses is not None:
            for clip, node in set(map(tuple, addresses)):
                if clip is not None:
                    yield self.clip_nodes[clip], node
            for node in {node for _, node in addresses}:
                yield self.nodes, node

    def add_ordered(self, events: Callable[[TimingClock], Iterable[Event]],
                    children: Callable[[int], Iterable[Event]]) -> None:
        """Fold per-clock start order without retaining complete span groups."""
        for clock in ("wall", "thread_cpu", "process_cpu"):
            latest: dict[tuple[int, str, int], int] = {}
            for event in events(clock):
                if clock == "wall":
                    start, end = event["start_ns"], event["end_ns"]
                    domain = 0
                    _idle_cpu((event,), self.gpu, self.model_aliases, self.idle, children=children)
                else:
                    start, end = _clock_interval(event, clock)
                    domain = (event["native_thread_id"] if clock == "thread_cpu"
                              else event["attributes"].get("worker_pid", 0))
                for output, name in self._event_groups(event):
                    if name not in output:
                        output[name] = _GroupTimes(0, 0, 0, 0, 0, 0)
                    key = id(output), name, domain
                    left = max(start, latest.get(key, start))
                    if end <= left:
                        continue
                    latest[key] = end
                    group = output[name]
                    if clock == "wall":
                        group.wall_ns += end - left
                        covered, active, utilization = self.gpu.overlap(left, end)
                        group.gpu_observed_ns += covered
                        group.gpu_active_ns += active
                        group.gpu_percent_ns += utilization
                    elif clock == "thread_cpu":
                        group.thread_cpu_ns += end - left
                    else:
                        group.process_cpu_ns += end - left

    def result(self) -> dict[str, Any]:
        ranked = [
            {"stage": key[0], "operation": key[1], "node": key[2], "model": key[3], "thread_role": key[4],
             "estimated_thread_cpu_seconds": cpu / 1e9, "thread_wall_seconds": wall / 1e9}
            for key, (cpu, wall) in sorted(self.idle.items(), key=lambda entry: (-entry[1][0], entry[0]))
        ]
        return {
            "by_stage": {key: value.result() for key, value in sorted(self.stages.items())},
            "by_node": {key: value.result() for key, value in sorted(self.nodes.items())},
            "by_model": {key: value.result() for key, value in sorted(self.models.items())},
            "by_clip_node": {
                clip: {key: value.result() for key, value in sorted(group.items())}
                for clip, group in sorted(self.clip_nodes.items())
            },
            "cpu_during_gpu_idle": ranked,
        }


def timing_summary(events: Sequence[Event], samples: Sequence[Event],
                   model_aliases: Mapping[str, str]) -> dict[str, Any]:
    summary = TimingSummary(samples, model_aliases)
    summary.add(events)
    return summary.result()
