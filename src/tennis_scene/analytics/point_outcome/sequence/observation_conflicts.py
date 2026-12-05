"""Find conflicting independent observations on a legal match lattice.

Defer a confirmation when one observation group fixes its value and another
group's minimum-cost paths all give different concrete values at the same
point. The views share the legal lattice and the opening convention.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field, replace
from typing import Literal

from src.tennis_scene.analytics.point_outcome.sequence.confirmation_radius import (
    RejectionDistances,
    rejection_distances,
)
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import Fact
from src.tennis_scene.analytics.point_outcome.sequence.joint import JointGraph
from src.tennis_scene.analytics.point_outcome.sequence.joint_evaluation import (
    Layers,
    _attempt_values,
    _covering,
    arc_projection,
    observed_opening,
)
from src.tennis_scene.analytics.point_outcome.sequence.lattice import Arc, Lattice

Source = Literal["ball_and_contacts", "c16_roster", "other_clips"]
Opening = tuple[int, str]
Anchor = tuple[int, str | None]
Claim = Mapping[str, Hashable | None]
POINT_DIRECT = frozenset({"point_start", "point_end", "terminal_cause"})


@dataclass(frozen=True, slots=True)
class ObservationConflict:
    value: Hashable
    supporters: tuple[Source, ...]
    # One concrete competing value from each source that excludes this value.
    counterexamples: dict[Source, Hashable]


@dataclass(frozen=True, slots=True)
class ConflictAudit:
    conflict: ObservationConflict
    correct: bool | None
    frame: int
    event_id: str | None


@dataclass(frozen=True, slots=True)
class WindowConflicts:
    cuts: tuple[int, ...]
    points: tuple[dict[str, ObservationConflict], ...]
    attempts: dict[Anchor, dict[str, ObservationConflict]]

    def at_frame(self, frame: int | None) -> Mapping[str, ObservationConflict]:
        if frame is None or not self.cuts or not self.cuts[0] <= frame < self.cuts[-1]:
            return {}
        return self.points[bisect_right(self.cuts, frame) - 1]

    def guard(
        self,
        facts: dict[str, Fact],
        frame: int | None,
        *,
        event_id: str | None = None,
    ) -> dict[str, ConflictAudit]:
        if frame is None:
            return {}
        conflicts = (
            self.at_frame(frame)
            if event_id is None
            else self.attempts.get((frame, event_id), {})
        )
        held = {}
        for name, conflict in conflicts.items():
            fact = facts.get(name)
            if fact is None or not fact.confirmed:
                continue
            if fact.candidates != {conflict.value}:
                raise ValueError("Observation conflict is for a different confirmation")
            facts[name] = replace(fact, complete=False)
            held[name] = ConflictAudit(
                conflict,
                None if fact.expected is None else fact.expected == conflict.value,
                frame,
                event_id,
            )
        return held


def _exterior_distances(
    lattice: Lattice, distances: RejectionDistances, first: int, stop: int
) -> tuple[list[dict[int, int]], list[dict[int, int]]]:
    """Carry the prefix and suffix costs across a clip with its costs removed."""
    prefix = [distances.prefix[first], *({} for _ in range(stop - first))]
    suffix = [*({} for _ in range(stop - first)), distances.suffix[stop]]
    for start in range(first, stop):
        previous = prefix[start - first]
        for arc in lattice.layers[start]:
            cost = previous.get(arc.before)
            if cost is not None:
                following = prefix[arc.stop - first]
                old = following.get(arc.after)
                if old is None or cost < old:
                    following[arc.after] = cost
    for start in range(stop - 1, first - 1, -1):
        previous = suffix[start - first]
        for arc in lattice.layers[start]:
            cost = suffix[arc.stop - first].get(arc.after)
            old = previous.get(arc.before)
            if cost is not None and (old is None or cost < old):
                previous[arc.before] = cost
    return prefix, suffix


def _local_costs(
    graph: JointGraph, arc: Arc
) -> tuple[tuple[int, bool], tuple[int, bool]]:
    option = graph.choices[arc.choice]
    point = option.point
    context = graph.point_context(arc)
    assert point is not None and context is not None
    edge = graph.score_edge(arc)
    state = edge.before
    terminal = point.outcome.winner_side
    local_seen = terminal is not None
    local_cost = option.rejected + int(
        terminal is not None and terminal != state.match.end_for(edge.winner)
    )
    for serve in point.serves:
        local_seen |= serve.end is not None or serve.court is not None
        local_cost += int(
            serve.end not in (None, context.court_end)
            or serve.court not in (None, context.service_court)
        )

    # C16's roster, hitter ID and serving pair may share the same inputs.
    # Only the S3 roster spans form this separate player-track vote.
    roster_seen = False
    rejected_spans = set()
    for contact in option.contacts:
        if contact is None:
            continue
        for pair in (-1, 1):
            item = contact.fields.get(f"pair_end_{pair}")
            if item is None:
                continue
            if item.roster_span is None:
                raise ValueError("An independent roster observation needs a span")
            roster_seen = True
            expected = (
                state.match.team_a_end
                if pair == state.opening_a_end
                else -state.match.team_a_end
            )
            if item.value != expected:
                rejected_spans.add(item.roster_span)
    return (local_cost, local_seen), (len(rejected_spans), roster_seen)


@dataclass(slots=True)
class _Fit:
    minimum: int | None = None
    measured: bool = True
    complete: set[str] = field(default_factory=set)
    matching: set[str] = field(default_factory=set)
    alternatives: dict[str, Hashable] = field(default_factory=dict)

    def accepts_cost(self, cost: int) -> bool:
        return (
            self.minimum is None
            or cost < self.minimum
            or (cost == self.minimum and self.measured and bool(self.complete))
        )

    def observe(
        self,
        baseline: Mapping[str, Hashable],
        projection: Claim,
        cost: int,
        measured: bool,
    ) -> None:
        if self.minimum is None or cost < self.minimum:
            self.minimum = cost
            self.measured = measured
            self.complete = set(baseline)
            self.matching.clear()
            self.alternatives.clear()
        if cost != self.minimum:
            return
        self.measured &= measured
        for name, value in baseline.items():
            candidate = projection.get(name)
            if candidate is None:
                self.complete.discard(name)
            elif candidate == value:
                self.matching.add(name)
            else:
                self.alternatives.setdefault(name, candidate)

    def supports(self, name: str) -> bool:
        return self.measured and name in self.complete and name not in self.alternatives

    def refutes(self, name: str) -> bool:
        return self.measured and name in self.complete and name not in self.matching


@dataclass(slots=True)
class _Probe:
    frame: int
    event_id: str | None
    opening: Opening
    baseline: dict[str, Hashable]
    structure: _Fit = field(default_factory=_Fit)
    local: _Fit = field(default_factory=_Fit)
    roster: _Fit = field(default_factory=_Fit)
    exterior: _Fit = field(default_factory=_Fit)

    def conflicts(self) -> dict[str, ObservationConflict]:
        sources: tuple[tuple[Source, _Fit], ...] = (
            ("ball_and_contacts", self.local),
            ("c16_roster", self.roster),
            ("other_clips", self.exterior),
        )
        conflicts = {}
        for name, value in self.baseline.items():
            if self.structure.supports(name):
                continue
            supporters = tuple(source for source, fit in sources if fit.supports(name))
            counterexamples = {
                source: fit.alternatives[name]
                for source, fit in sources
                if fit.refutes(name)
            }
            if supporters and counterexamples:
                conflicts[name] = ObservationConflict(
                    value, supporters, counterexamples
                )
        return conflicts


def _project(graph: JointGraph, arc: Arc, event: str | None) -> Claim:
    if event is None:
        return arc_projection(graph, arc)
    attempt = _attempt_values(graph, arc, event)
    return {} if attempt is None else {"server_side": attempt[-1]}


def _confirmed_probe(
    graph: JointGraph, connected: list[Arc], frame: int, event_id: str | None
) -> _Probe | None:
    arcs = _covering(graph, connected, frame)
    openings = {observed_opening(graph, arc) for arc in arcs}
    if len(openings) != 1:
        return None
    (opening,) = openings
    if opening is None:
        return None
    values = {
        name: value
        for name, value in _project(graph, arcs[0], event_id).items()
        if value is not None and name not in POINT_DIRECT
    }
    for arc in arcs[1:]:
        projected = _project(graph, arc, event_id)
        values = {
            name: value
            for name, value in values.items()
            if projected.get(name) == value
        }
    return _Probe(frame, event_id, opening, values) if values else None


def _window_conflicts(
    graph: JointGraph,
    support: Layers,
    distances: RejectionDistances,
    window: int,
) -> WindowConflicts:
    first, stop = graph.window_layers[window]
    start_choice, stop_choice = graph.window_choices[window]
    choices = graph.choices[start_choice:stop_choice]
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
    events = {
        (serve.frame, serve.attempt.source_event_id)
        for index in {arc.choice for arc in connected}
        if (point := graph.choices[index].point) is not None
        for serve in point.serves
    }
    points = tuple(
        _confirmed_probe(graph, connected, frame, None) for frame in cuts[:-1]
    )
    attempts = {
        key: probe
        for key in sorted(events)
        if (probe := _confirmed_probe(graph, connected, *key)) is not None
    }
    probes = tuple(
        probe for probe in (*points, *attempts.values()) if probe is not None
    )
    if not probes:
        return WindowConflicts(cuts, tuple({} for _ in points), {})

    targets: list[tuple[_Probe, ...]] = []
    for choice in choices:
        if choice.point is None or not choice.point.serves:
            targets.append(())
            continue
        serve = choice.point.serves[0]
        opening = serve.frame, serve.attempt.source_event_id
        targets.append(
            tuple(
                probe
                for probe in probes
                if probe.opening == opening
                and choice.start_frame <= probe.frame < choice.stop_frame
            )
        )
    prefix, suffix = _exterior_distances(graph.lattice, distances, first, stop)
    for start in range(first, stop):
        previous = prefix[start - first]
        for arc in graph.lattice.layers[start]:
            active = targets[arc.choice - start_choice]
            if not active:
                continue
            before = previous.get(arc.before)
            after = suffix[arc.stop - first].get(arc.after)
            if before is None or after is None:
                continue
            local, roster = _local_costs(graph, arc)
            projected: dict[str | None, Claim] = {}
            for probe in active:
                for fit, cost, measured in (
                    (probe.structure, 0, True),
                    (probe.local, *local),
                    (probe.roster, *roster),
                    (probe.exterior, before + after, True),
                ):
                    if not fit.accepts_cost(cost):
                        continue
                    if probe.event_id not in projected:
                        projected[probe.event_id] = _project(graph, arc, probe.event_id)
                    fit.observe(
                        probe.baseline, projected[probe.event_id], cost, measured
                    )
    return WindowConflicts(
        cuts,
        tuple({} if probe is None else probe.conflicts() for probe in points),
        {key: probe.conflicts() for key, probe in attempts.items()},
    )


def observation_conflicts(
    graph: JointGraph,
    support: Layers,
    *,
    check_budget: Callable[[], None] | None = None,
) -> tuple[WindowConflicts, ...]:
    """Compare source fits conditioned on the same observed point correspondence."""
    if graph.relaxed_constraint is not None or len(graph.window_choices) != len(
        graph.window_layers
    ):
        raise ValueError(
            "Observation conflicts require unrestricted legal clip choices"
        )
    distances = rejection_distances(graph.lattice)
    conflicts = []
    for window in range(len(graph.window_layers)):
        conflicts.append(_window_conflicts(graph, support, distances, window))
        if check_budget is not None:
            check_budget()
    return tuple(conflicts)
