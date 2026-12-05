"""Local hold diagnostics for the fixed E001 experiment."""

from __future__ import annotations

from collections.abc import Collection, Hashable, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast
from unittest.mock import patch

import numpy as np

from src.tennis_scene.analytics.geometry import GeometryEvent
from src.tennis_scene.analytics.point_outcome import rules
from src.tennis_scene.analytics.point_outcome.evidence import FlightEvidence
from src.tennis_scene.analytics.point_outcome.sequence.baseline import (
    _local_points,
    opening_roster,
)
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    LocalPoint,
    MatchInput,
    ObservedServe,
)
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    ClipObservation,
)
from src.tennis_scene.ball_events.rules import BallEvent
from src.utils.tennis_scoring import CourtEnd

ITEMS = (
    "winner_side",
    "winner_team",
    "score_after",
    "terminal_cause",
    "deciding_shot",
    "serve_attempts",
    "point_start",
)


@dataclass(frozen=True, slots=True)
class GuardPolicy:
    gap: int = 0
    time: int = 0


# Fix the diagnostic thresholds before inspecting any hold counts.
POLICIES = {
    "current": GuardPolicy(),
    "gap_only": GuardPolicy(gap=8),
    "time_only": GuardPolicy(time=3),
    "design": GuardPolicy(8, 3),
    "gap_4": GuardPolicy(4, 3),
    "gap_16": GuardPolicy(16, 3),
    "time_2": GuardPolicy(8, 2),
    "time_5": GuardPolicy(8, 5),
}


@dataclass(frozen=True, slots=True)
class Gate:
    kind: str
    event_ids: tuple[str, ...]
    frames: tuple[int, ...]
    extent: int
    radii: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class Fact:
    value: Hashable | None
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LocalSnapshot:
    point: LocalPoint | None
    facts: dict[str, Fact]
    gates: tuple[Gate, ...]


def measured_gap(measured: np.ndarray, first: int, last: int) -> tuple[int, ...]:
    if not (0 <= first < last < len(measured) and measured[first] and measured[last]):
        return ()
    return tuple(
        int(index) + first for index in np.flatnonzero(~measured[first : last + 1])
    )


def nearby_match(
    observed: Sequence[BallEvent],
    kind: str,
    lower: float,
    upper: float,
    radius: int,
) -> BallEvent | None:
    candidates = [
        event
        for event in observed
        if event.kind == kind
        and "spans_ball_gap" not in event.flags
        and lower - radius <= event.frame <= upper + radius
    ]
    if len(candidates) == 1 and not lower <= candidates[0].frame <= upper:
        return candidates[0]
    return None


class DiagnosticFlight(FlightEvidence):
    """Recheck only the two registered gates, with the original measured mask."""

    def __init__(
        self,
        *args: Any,
        policy: GuardPolicy,
        gates: list[Gate],
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.policy = policy
        self.gates = gates
        self.outside: dict[str, dict[int, BallEvent]] = {}
        for event in args[1]:
            if event.in_point and event.status == "probable":
                self.outside[event.source_event_id] = {
                    radius: matched
                    for radius in (2, 3, 5)
                    if (
                        matched := nearby_match(
                            self.observed,
                            event.kind,
                            event.lower,
                            event.upper,
                            radius,
                        )
                    )
                    is not None
                }

    def contact_is_supported(self, event: GeometryEvent) -> bool:
        if super().contact_is_supported(event):
            return True
        matches = self.outside.get(event.source_event_id, {})
        for candidate in {item.frame: item for item in matches.values()}.values():
            distance = max(event.lower - candidate.frame, candidate.frame - event.upper)
            self.gates.append(
                Gate(
                    "time_window",
                    (event.source_event_id,),
                    (event.frame, candidate.frame),
                    int(np.ceil(distance)),
                    tuple(
                        radius
                        for radius, match in matches.items()
                        if match.frame == candidate.frame
                    ),
                )
            )
        return self.policy.time in matches

    def window(self, event: GeometryEvent) -> tuple[int, int]:
        candidate = self.outside.get(event.source_event_id, {}).get(self.policy.time)
        if candidate is not None:
            # A unique measured contact supplies its own frame, with no filled samples.
            return candidate.frame, candidate.frame
        return cast(tuple[int, int], super().window(event))

    def link_hold(self, start: GeometryEvent, end: GeometryEvent) -> str | None:
        reason = cast(str | None, super().link_hold(start, end))
        if reason == "tracking_gap" and start.kind == "shot" and end.kind == "bounce":
            missing = measured_gap(self.measured, start.frame, end.frame)
            if missing:
                self.gates.append(
                    Gate(
                        "flight_gap",
                        (start.source_event_id, end.source_event_id),
                        missing,
                        len(missing),
                    )
                )
                if len(missing) <= self.policy.gap:
                    return None
        return reason


def attempt_values(serves: Sequence[ObservedServe]) -> tuple[tuple[Any, ...], ...]:
    return tuple(
        (
            serve.attempt.source_event_id,
            serve.attempt.serve_number,
            serve.attempt.replay_index,
            None if serve.attempt.result == "unknown" else serve.attempt.result,
        )
        for serve in serves
    )


def confirmed_attempts(serves: Sequence[ObservedServe]) -> Hashable | None:
    values = attempt_values(serves)
    return values if values and all(None not in item for item in values) else None


def local_facts(point: LocalPoint | None, a_end: CourtEnd | None) -> dict[str, Fact]:
    if point is None:
        return {
            name: Fact(None, ("point_correspondence_unresolved",)) for name in ITEMS
        }
    outcome = point.outcome
    outcome_reason = outcome.hold_reason or "point_or_value_unobserved"
    winner_team = (
        None
        if point.winning_pair_end is None or a_end is None
        else ("A" if point.winning_pair_end == a_end else "B")
    )
    attempt_reasons = tuple(
        sorted(
            {
                attempt.hold_reason or outcome_reason
                for attempt in outcome.serve_attempts
                if attempt.result == "unknown"
                or attempt.serve_number is None
                or attempt.replay_index is None
            }
        )
    )
    values = {
        "winner_side": (outcome.winner_side, (outcome_reason,)),
        "winner_team": (
            winner_team,
            (
                outcome_reason
                if outcome.winner_side is None
                else "team_mapping_unobserved",
            ),
        ),
        "score_after": (None, ("requires_match_score",)),
        "terminal_cause": (
            None if outcome.terminal_cause == "unknown" else outcome.terminal_cause,
            (outcome.cause_hold_reason or outcome_reason,),
        ),
        "deciding_shot": (outcome.deciding_contact_event_id, (outcome_reason,)),
        "serve_attempts": (
            confirmed_attempts(point.serves),
            attempt_reasons or (outcome_reason,),
        ),
        "point_start": (
            point.serves[0].frame if point.serves else None,
            (outcome_reason,),
        ),
    }
    return {
        name: Fact(value, reasons if value is None else ())
        for name, (value, reasons) in values.items()
    }


def patch_time_edits(
    clip: ClipObservation,
    unedited: ClipObservation,
    match: MatchInput,
    edits: dict[str, Any],
    radius: int,
) -> tuple[ClipObservation, tuple[Gate, ...]]:
    """Audit exact-frame E4 support failures before the local point rules run."""
    if not radius or "destinations" not in edits:
        return clip, ()
    shifted = {
        tuple(item["after"])
        for item in edits["edits"]
        if item["action"] == "shifted" and item["previously_supported"]
    }
    rejected = [
        row
        for row in edits["destinations"]
        if not row["supported"] and (row["frame"], row["kind"]) in shifted
    ]
    if not rejected:
        return clip, ()
    original_events = {event.source_event_id: event for event in unedited.events}
    evidence = FlightEvidence(clip.track, (), match.profile, corroborate=True)
    occupied = {(event.frame, event.kind) for event in clip.events}
    repairs: dict[tuple[int, str], list[GeometryEvent]] = {}
    gates = []
    for row in rejected:
        event = original_events[row["source_event_id"]]
        frame = row["frame"]
        candidate = nearby_match(evidence.observed, event.kind, frame, frame, radius)
        if candidate is None or (candidate.frame, event.kind) in occupied:
            continue
        fixed = replace(event, frame=candidate.frame, fractional_frame=None)
        repairs.setdefault((fixed.frame, fixed.kind), []).append(fixed)
        gates.append(
            Gate(
                "edited_time_window",
                (fixed.source_event_id,),
                (frame, fixed.frame),
                abs(frame - fixed.frame),
            )
        )
    added = [items[0] for items in repairs.values() if len(items) == 1]
    applied = {event.source_event_id for event in added}
    events = tuple(
        sorted(
            (*clip.events, *added),
            key=lambda event: (event.frame, event.source_event_id),
        )
    )
    return replace(clip, events=events), tuple(
        gate for gate in gates if gate.event_ids[0] in applied
    )


def measure_local(
    clip: ClipObservation,
    observed: MatchInput,
    frame: int | None,
    a_end: CourtEnd | None,
    policy: GuardPolicy,
) -> LocalSnapshot:
    gates: list[Gate] = []
    opening = opening_roster(observed)

    def evidence(*args: Any, **kwargs: Any) -> DiagnosticFlight:
        return DiagnosticFlight(*args, policy=policy, gates=gates, **kwargs)

    with patch.object(rules, "FlightEvidence", evidence):
        points = _local_points(clip, observed, opening)
    chosen = [
        point for point in points if frame is None or point.start <= frame < point.end
    ]
    point = chosen[0] if len(chosen) == 1 else None
    return LocalSnapshot(point, local_facts(point, a_end), tuple(dict.fromkeys(gates)))


def hold_kinds(
    local: LocalSnapshot,
    name: str,
    repaired: LocalSnapshot,
    policy: GuardPolicy,
    edit_gates: Collection[Gate] = (),
) -> tuple[str, ...]:
    """Associate a held fact with its own gates, including blocked dependencies."""
    point = local.point
    if local.facts[name].value is not None or point is None:
        return ()
    reasons = set(local.facts[name].reasons)
    ids = set(point.outcome.evidence_event_ids)
    if name == "serve_attempts":
        ids.clear()
    # A held result may depend on an earlier unresolved service attempt.
    for serve in point.serves:
        attempt = serve.attempt
        if attempt.hold_reason in reasons:
            ids.add(attempt.source_event_id)
            if attempt.outcome_event_id is not None:
                ids.add(attempt.outcome_event_id)
    kinds: set[str] = set()
    for gate in local.gates:
        if ids.isdisjoint(gate.event_ids):
            continue
        if (
            gate.kind == "flight_gap"
            and gate.extent <= policy.gap
            and "tracking_gap" in reasons
        ):
            kinds.add(gate.kind)
        if (
            gate.kind == "time_window"
            and policy.time in gate.radii
            and "uncertain_contact" in reasons
        ):
            kinds.add(gate.kind)
    if repaired.facts[name].value is not None:
        if not kinds:
            kinds.update(
                gate.kind
                for gate in repaired.gates
                if (
                    gate.kind == "flight_gap"
                    and gate.extent <= policy.gap
                    or gate.kind == "time_window"
                    and policy.time in gate.radii
                )
            )
        if edit_gates:
            kinds.add("edited_time_window")
    return tuple(sorted(kinds))


def with_dropped_frames(
    control: ClipObservation,
    degraded: ClipObservation,
    frames: Collection[int],
) -> ClipObservation:
    positions = control.track.positions.copy()
    valid = control.track.valid.copy()
    index = sorted(frames)
    positions[index] = degraded.track.positions[index]
    valid[index] = degraded.track.valid[index]
    return replace(
        control, track=replace(control.track, positions=positions, valid=valid)
    )
