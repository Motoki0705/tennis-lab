"""Measure the cheapest change to an observation-aligned confirmation."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field, replace

from src.tennis_scene.analytics.point_outcome.sequence.evaluation import Fact
from src.tennis_scene.analytics.point_outcome.sequence.joint import JointGraph
from src.tennis_scene.analytics.point_outcome.sequence.joint_evaluation import (
    ATTEMPT_FIELDS,
    Layers,
    _attempt_values,
    _covering,
    _fact,
    _same_point,
    arc_projection,
)
from src.tennis_scene.analytics.point_outcome.sequence.lattice import (
    Arc,
    Lattice,
    minimum_prefix_costs,
)

# Reachability charges integer rejection groups. One group is one unit,
# even when its local and player evidence has different likelihood weights.
SINGLE_REJECTION = 1


@dataclass(frozen=True, slots=True)
class Counterexample:
    extra_rejections: int
    value: Hashable
    start: int
    arc: Arc


@dataclass(frozen=True, slots=True)
class RadiusAudit:
    value: Hashable
    correct: bool | None
    alternative: Counterexample | None
    held: bool
    frame: int
    event_id: str | None


Alternatives = dict[str, Counterexample | None]
AttemptKey = tuple[int, str]


@dataclass(frozen=True, slots=True)
class WindowRadii:
    cuts: tuple[int, ...]
    points: tuple[Alternatives, ...]
    attempts: dict[AttemptKey, Alternatives]

    def at_frame(self, frame: int | None) -> Mapping[str, Counterexample | None]:
        if frame is None or not self.cuts or not self.cuts[0] <= frame < self.cuts[-1]:
            return {}
        return self.points[bisect_right(self.cuts, frame) - 1]

    def defers(self, frame: int, name: str) -> bool:
        return is_fragile(self.at_frame(frame)[name])

    def guard(
        self,
        facts: dict[str, Fact],
        frame: int | None,
        *,
        event_id: str | None = None,
        audit: dict[str, RadiusAudit] | None = None,
    ) -> set[str]:
        """Defer fragile singletons while retaining their minimum-path candidates."""
        variants = (
            self.attempts.get((frame, event_id), {})
            if event_id is not None and frame is not None
            else self.at_frame(frame)
        )
        held = set()
        for name, fact in facts.items():
            if not fact.confirmed:
                continue
            if frame is None or name not in variants:
                raise ValueError("Confirmed fact is missing its radius calculation")
            alternate = variants[name]
            defer = is_fragile(alternate)
            if defer:
                facts[name] = replace(fact, complete=False)
                held.add(name)
            if audit is not None:
                audit[name] = RadiusAudit(
                    next(iter(fact.candidates)),
                    None if fact.expected is None else fact.expected in fact.candidates,
                    alternate,
                    defer,
                    frame,
                    event_id,
                )
        return held


def is_fragile(alternative: Counterexample | None) -> bool:
    return alternative is not None and alternative.extra_rejections <= SINGLE_REJECTION


@dataclass(frozen=True, slots=True)
class ConfirmationRadii:
    minimum_rejected: int
    windows: tuple[WindowRadii, ...]


@dataclass(frozen=True, slots=True)
class RejectionDistances:
    minimum: int
    prefix: list[dict[int, int]]
    suffix: list[dict[int, int]]

    def path_through(
        self, lattice: Lattice, start: int, arc: Arc
    ) -> tuple[tuple[int, Arc], ...]:
        """Recover a minimum-cost complete path constrained to one arc."""
        before = []
        layer, state = start, arc.before
        while layer:
            cost = self.prefix[layer][state]
            edge = next(
                (previous, candidate)
                for previous in range(layer - 1, -1, -1)
                for candidate in lattice.layers[previous]
                if candidate.stop == layer
                and candidate.after == state
                and candidate.before in self.prefix[previous]
                and self.prefix[previous][candidate.before] + candidate.cost.rejected
                == cost
            )
            before.append(edge)
            layer, state = edge[0], edge[1].before

        after = []
        layer, state = arc.stop, arc.after
        while layer < len(lattice.layers) - 1:
            cost = self.suffix[layer][state]
            following = next(
                candidate
                for candidate in lattice.layers[layer]
                if candidate.before == state
                and candidate.after in self.suffix[candidate.stop]
                and candidate.cost.rejected
                + self.suffix[candidate.stop][candidate.after]
                == cost
            )
            after.append((layer, following))
            layer, state = following.stop, following.after
        return (*reversed(before), (start, arc), *after)


def rejection_distances(lattice: Lattice) -> RejectionDistances:
    """Compute minimum costs to and from every reachable layer-state pair."""
    prefix = minimum_prefix_costs(lattice)
    finals = set(prefix[-1])
    if lattice.allowed_final is not None:
        finals = finals & lattice.allowed_final
    if not finals:
        raise ValueError("No reachable final state for the confirmation radius")
    minimum = min(prefix[-1][state] for state in finals)
    suffix: list[dict[int, int]] = [{} for _ in lattice.layers]
    suffix[-1].update(dict.fromkeys(finals, 0))
    for start in range(len(lattice.layers) - 2, -1, -1):
        best = suffix[start]
        for arc in lattice.layers[start]:
            remaining = suffix[arc.stop].get(arc.after)
            if remaining is None:
                continue
            candidate = arc.cost.rejected + remaining
            old = best.get(arc.before)
            if old is None or candidate < old:
                best[arc.before] = candidate
    return RejectionDistances(minimum, prefix, suffix)


@dataclass(slots=True)
class _Probe:
    values: dict[str, Hashable]
    alternatives: Alternatives = field(init=False)

    def __post_init__(self) -> None:
        self.alternatives = dict.fromkeys(self.values)

    def observe(
        self,
        values: Mapping[str, Hashable | None],
        extra: int,
        start: int,
        arc: Arc,
    ) -> None:
        for name, confirmed in self.values.items():
            current = self.alternatives[name]
            if current is not None and current.extra_rejections <= extra:
                continue
            alternate = values.get(name)
            if alternate is not None and alternate != confirmed:
                self.alternatives[name] = Counterexample(extra, alternate, start, arc)


def _confirmed_point(graph: JointGraph, arcs: list[Arc]) -> _Probe:
    if not _same_point(graph, arcs):
        return _Probe({})
    projections = (arc_projection(graph, arc) for arc in arcs)
    values = {
        name: value for name, value in next(projections).items() if value is not None
    }
    for projection in projections:
        values = {
            name: value for name, value in values.items() if projection[name] == value
        }
        if not values:
            break
    return _Probe(values)


def _confirmed_attempt(graph: JointGraph, arcs: list[Arc], event_id: str) -> _Probe:
    if not _same_point(graph, arcs):
        return _Probe({})
    data = [_attempt_values(graph, arc, event_id) for arc in arcs]
    if any(values is None for values in data):
        return _Probe({})
    projections = [values for values in data if values is not None]
    return _Probe(
        {
            name: next(iter(fact.candidates))
            for name, values in zip(
                ATTEMPT_FIELDS, zip(*projections, strict=True), strict=True
            )
            if (fact := _fact(None, values, same_point=True)).confirmed
        }
    )


def _window_radii(
    graph: JointGraph,
    support: Layers,
    distances: RejectionDistances,
    window: int,
) -> WindowRadii:
    first, stop = graph.window_layers[window]
    first_choice, stop_choice = graph.window_choices[window]
    choices = graph.choices[first_choice:stop_choice]
    cuts = tuple(
        sorted(
            {
                frame
                for choice in choices
                for frame in (choice.start_frame, choice.stop_frame)
            }
        )
    )
    connected = [arc for row in support[first:stop] for arc in row]
    points = tuple(
        _confirmed_point(graph, _covering(graph, connected, frame))
        for frame in cuts[:-1]
    )
    events = {
        (serve.frame, serve.attempt.source_event_id)
        for index in {arc.choice for arc in connected}
        if (point := graph.choices[index].point) is not None
        for serve in point.serves
    }
    attempts = {
        (frame, event): _confirmed_attempt(
            graph, _covering(graph, connected, frame), event
        )
        for frame, event in sorted(events)
    }
    point_targets = []
    serve_targets = []
    for choice in choices:
        point_targets.append(
            tuple(
                probe
                for frame, probe in zip(cuts[:-1], points, strict=True)
                if probe.values and choice.start_frame <= frame < choice.stop_frame
            )
        )
        serve_targets.append(
            tuple(
                (event, probe)
                for serve in (() if choice.point is None else choice.point.serves)
                if (
                    probe := attempts.get(
                        (serve.frame, event := serve.attempt.source_event_id)
                    )
                )
                is not None
                and probe.values
            )
        )

    for start in range(first, stop):
        prefix = distances.prefix[start]
        for arc in graph.lattice.layers[start]:
            point_probes = point_targets[arc.choice - first_choice]
            serve_probes = serve_targets[arc.choice - first_choice]
            if not point_probes and not serve_probes:
                continue
            before = prefix.get(arc.before)
            after = distances.suffix[arc.stop].get(arc.after)
            if before is None or after is None:
                continue
            extra = before + arc.cost.rejected + after - distances.minimum
            if extra == 0:
                continue
            if point_probes:
                projection = arc_projection(graph, arc)
                for probe in point_probes:
                    probe.observe(projection, extra, start, arc)
            for event, probe in serve_probes:
                values = _attempt_values(graph, arc, event)
                assert values is not None
                probe.observe(
                    dict(zip(ATTEMPT_FIELDS, values, strict=True)), extra, start, arc
                )
    return WindowRadii(
        cuts,
        tuple(probe.alternatives for probe in points),
        {key: probe.alternatives for key, probe in attempts.items()},
    )


def confirmation_radii(
    graph: JointGraph,
    support: Layers,
    distances: RejectionDistances,
    *,
    check_budget: Callable[[], None] | None = None,
) -> ConfirmationRadii:
    """Find the minimum extra rejection cost of each different concrete value.

    Point choices partition the clip along each path, including skip choices.
    A frame selects exactly the same interval as the normal point projection.
    Missing values carry no claim of a different value. Multiple values and
    unresolved point correspondence on minimum paths are already held.
    """
    if graph.relaxed_constraint is not None:
        raise ValueError("Confirmation radii require legal match connections")
    if len(graph.window_choices) != len(graph.window_layers):
        raise ValueError("Confirmation radii require the full clip choices")
    windows = []
    for window in range(len(graph.window_layers)):
        windows.append(_window_radii(graph, support, distances, window))
        if check_budget is not None:
            check_budget()
    return ConfirmationRadii(distances.minimum, tuple(windows))
