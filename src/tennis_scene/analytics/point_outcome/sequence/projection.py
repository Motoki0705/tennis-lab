"""Reference-free records of the complete minimum-rejection match paths."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import asdict, dataclass
from typing import Any

from src.tennis_scene.analytics.identity.pairs import pair_key
from src.tennis_scene.analytics.point_outcome.contact_timing import ContactTiming
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    MatchInput,
    TerminalMode,
)
from src.tennis_scene.analytics.point_outcome.sequence.joint import (
    JointGraph,
    OnePointPerClipError,
    arc_rejection_evidence,
    build_graph,
)
from src.tennis_scene.analytics.point_outcome.sequence.joint_evaluation import (
    arc_projection,
    count_bounds,
    observation_arcs,
    observed_opening,
)
from src.tennis_scene.analytics.point_outcome.sequence.lattice import Arc, reachability
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    ClipObservation,
)
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    PlayerEvidence,
)
from src.tennis_scene.analytics.point_outcome.sequence_settings import (
    ONE_POINT_PER_CLIP_INFEASIBLE,
    SequenceRules,
)
from src.tennis_scene.human_annotation.project import count_to_dict
from src.utils.tennis_scoring import ScoreCount

RESULT_VERSION = "match_sequence.v5"
BOUNDED_RESULT_VERSION = "match_sequence.v6"
ESTIMATOR = "connected_dp"
PLAYER_PINS = {
    "match_default": "1f2f92dcf814bd502f10b1f1673e48fd9d2d9e282fe02bfb2160837af66ceff4",
    "gt_id": "f624c730f559099b712fc5a06e25df08b5bf3834f4a2ba44a57d927b771f102c",
}
FIELDS = (
    "point_start",
    "point_end",
    "server_side",
    "service_court",
    "winner_side",
    "terminal_cause",
    "winner_team",
    "server_team",
    "score_before",
    "score_after",
    "games_before",
    "games_after",
    "game_boundary",
    "scored_transition",
    "server_pair",
    "winner_pair",
    "server_player",
    "receiver_player",
    "deciding_contact_event_id",
    "terminal_event_id",
)
ATTEMPT_FIELDS = ("number", "replay_index", "result", "fault_cause", "server_side")
Record = dict[str, Any]


@dataclass(frozen=True, slots=True)
class SequenceProjection:
    rejected_groups: int
    layer_count: int
    points: tuple[Record, ...]
    options: tuple[Record, ...]
    transitions: tuple[Record, ...]


@dataclass(frozen=True, slots=True)
class JointProjection(SequenceProjection):
    terminal_mode: TerminalMode
    sequence_rules: SequenceRules
    hold_reason: str | None = None


def _record_value(value: Hashable) -> Any:
    if isinstance(value, ScoreCount):
        return count_to_dict(value)
    if isinstance(value, tuple):
        return [_record_value(item) for item in value]
    return value


def _fact(values: Iterable[Hashable | None], same_point: bool) -> Record:
    alternatives = set(values)
    known = alternatives - {None}
    candidates = [_record_value(value) for value in known]
    candidates.sort(key=digest_json)
    missing_value = not alternatives or None in alternatives
    confirmed = same_point and not missing_value and len(candidates) == 1
    return {
        "confirmed": candidates[0] if confirmed else None,
        "candidates": candidates,
        "bounds": count_bounds(known),
        "missing_value": missing_value,
        "hold_reason": (
            None
            if confirmed
            else "point_correspondence_unresolved"
            if not same_point
            else "point_or_value_unobserved"
            if missing_value
            else "multiple_candidates"
        ),
    }


def _pair_facts(
    graph: JointGraph,
    arc: Arc,
    clip: ClipObservation,
    evidence: PlayerEvidence,
) -> dict[str, str]:
    choice = graph.choices[arc.choice]
    if choice.point is None or not choice.point.serves:
        return {}
    first = choice.point.serves[0]
    first_frame, last_frame = first.time_bounds
    roster = clip.roster(first_frame)
    vote = choice.contacts[0]
    if (
        roster is None
        or last_frame >= roster.end
        or (vote is not None and "possible_track_relink" in vote.holds)
    ):
        return {}
    edge = graph.score_edge(arc)
    context = graph.contexts[arc.before]
    assert context is not None
    start_end = edge.before.opening_a_end
    state = edge.before.match
    fields = {}
    for field, team in (("server_pair", edge.server), ("winner_pair", edge.winner)):
        if field == "winner_pair" and choice.latent:
            continue
        pair_end = start_end if team == "A" else -start_end
        members = tuple(
            sorted(
                player for player, (end, _) in evidence.slots.items() if end == pair_end
            )
        )
        if (
            members != roster.members[0 if state.end_for(team) == -1 else 1]
            or not members
        ):
            continue
        fields[field] = pair_key(members)
        if field == "server_pair" and vote is not None:
            player = vote.fields.get("server_player")
            if player is not None and evidence.slots.get(str(player.value)) == (
                pair_end,
                context.server.slot,
            ):
                fields["server_player"] = str(player.value)
            receiver = vote.fields.get("receiver")
            if (
                receiver is not None
                and str(receiver.value)
                in roster.members[1 if context.court_end == -1 else 0]
            ):
                fields["receiver_player"] = str(receiver.value)
    return fields


def _attempts(
    graph: JointGraph,
    arcs: list[Arc],
    matching: list[Arc],
    opening: tuple[int, str],
    source_frames: dict[str, int],
) -> Record:
    events = {
        (serve.frame, serve.attempt.source_event_id)
        for arc in matching
        if (point := graph.choices[arc.choice].point) is not None
        for serve in point.serves
    }
    rows = {}
    for frame, key in sorted(events):
        covering = observation_arcs(graph, arcs, frame)
        values: list[Record] = []
        witness: set[str] = set()
        holds: set[str] = set()
        for arc in covering:
            point = graph.choices[arc.choice].point
            attempt = (
                next(
                    (
                        serve.attempt
                        for serve in point.serves
                        if serve.attempt.source_event_id == key
                    ),
                    None,
                )
                if point is not None
                else None
            )
            if attempt is None:
                values.append({})
                continue
            if attempt.hold_reason:
                holds.add(attempt.hold_reason)
            if attempt.outcome_event_id is not None:
                witness.add(attempt.outcome_event_id)
            context = graph.contexts[arc.before]
            values.append(
                {
                    "number": attempt.serve_number,
                    "replay_index": attempt.replay_index,
                    "result": attempt.result if attempt.result != "unknown" else None,
                    "fault_cause": attempt.fault_cause,
                    "server_side": context.court_end if context is not None else None,
                }
            )
        same = (
            bool(values)
            and all(values)
            and {observed_opening(graph, arc) for arc in covering} == {opening}
        )
        rows[key] = {
            "frame": source_frames.get(key, frame),
            "same_point": same,
            "facts": {
                field: _fact((row.get(field) for row in values), same)
                for field in ATTEMPT_FIELDS
            },
            "hold_reasons": sorted(holds),
            "source_event_ids": sorted(witness | {key}),
        }
    return rows


def _point(
    graph: JointGraph,
    arcs: list[Arc],
    clip: ClipObservation,
    projections: dict[Arc, Record],
    frame: int,
    source_event_id: str | None,
    key: str,
    measured_frames: dict[str, int],
    source_frames: dict[str, int],
) -> Record:
    matching = observation_arcs(graph, arcs, frame)
    opening = (frame, source_event_id) if source_event_id is not None else None
    same_point = opening is not None and {
        observed_opening(graph, arc) for arc in matching
    } == {opening}
    facts = {
        field: _fact((projections[arc].get(field) for arc in matching), same_point)
        for field in FIELDS
    }
    stop = facts["point_end"]["confirmed"]
    anchor_frame = source_frames.get(source_event_id or "", frame)
    source_end = source_frames.get(facts["terminal_event_id"]["confirmed"])
    members = []
    if same_point:
        for event in clip.events:
            observed_frame = measured_frames.get(event.source_event_id, event.frame)
            if (
                event.in_point
                and observed_frame >= frame
                and (stop is None or observed_frame <= stop)
                and event.frame >= anchor_frame
                and (source_end is None or event.frame <= source_end)
            ):
                covering = observation_arcs(graph, arcs, observed_frame)
                if {observed_opening(graph, arc) for arc in covering} == {opening}:
                    members.append(event.source_event_id)
    return {
        "clip_id": clip.clip_id,
        "projection_key": key,
        "anchor_source_event_id": source_event_id,
        "anchor_frame": anchor_frame,
        "facts": facts,
        "attempts": _attempts(graph, arcs, matching, opening, source_frames)
        if opening is not None
        else {},
        "evidence": {
            "same_point": same_point,
            "option_indices": sorted({arc.choice for arc in matching}),
            "member_source_event_ids": members,
            **(
                {"source_end_hold_reason": "terminal_source_event_unresolved"}
                if source_frames and stop is not None and source_end is None
                else {}
            ),
            "hold_reason": (
                None
                if same_point
                else "point_correspondence_unresolved"
                if opening is not None
                else "point_opening_unobserved"
            ),
        },
    }


def _option(
    graph: JointGraph,
    clip: ClipObservation,
    index: int,
    status: str,
    player_evidence: PlayerEvidence,
    contact_timing: tuple[ContactTiming, ...],
) -> Record:
    option = graph.choices[index]
    point = option.point
    contacts: Record
    if option.observation_window is None:
        contacts = {
            "source_event_ids": [
                event.source_event_id
                for event in clip.events_in_window(option.start_frame, option.stop_frame)
            ]
        }
    else:
        source_ids = set(option.source_event_ids)
        contacts = {
            "source_event_ids": list(option.source_event_ids),
            "observation_window": list(option.observation_window),
            "contact_timing": [
                asdict(timing)
                for timing in contact_timing
                if timing.source_event_id in source_ids
            ],
        }
    return {
        "clip_id": clip.clip_id,
        "option_index": index,
        "start_frame": option.start_frame,
        "stop_frame": option.stop_frame,
        "status": status,
        "evidence": {
            "point": point is not None,
            "latent": option.latent,
            "double_fault": option.double_fault,
            "reason": option.reason,
            "rejected_contacts": sorted(option.rejected_contacts),
            **contacts,
            "local_outcome": point.outcome.to_record() if point is not None else None,
            "serves": [asdict(serve) for serve in point.serves]
            if point is not None
            else [],
            "player_holds": list(player_evidence.point_flags.get(clip.clip_id, ())),
        },
    }


def _hold_match(
    observed: MatchInput, terminal_mode: TerminalMode, sequence_rules: SequenceRules
) -> JointProjection:
    reason = ONE_POINT_PER_CLIP_INFEASIBLE
    points = tuple(
        {
            "clip_id": clip.clip_id,
            "projection_key": "window/0",
            "anchor_source_event_id": None,
            "anchor_frame": 0,
            "facts": {
                field: {**_fact((), False), "hold_reason": reason} for field in FIELDS
            },
            "attempts": {},
            "evidence": {
                "same_point": False,
                "option_indices": [],
                "member_source_event_ids": [],
                "hold_reason": reason,
            },
        }
        for clip in observed.clips
    )
    return JointProjection(
        0, len(points) + 1, points, (), (), terminal_mode, sequence_rules, reason
    )


def project_sequence(
    observed: MatchInput,
    evidence: PlayerEvidence,
    *,
    terminal_mode: TerminalMode,
    sequence_rules: SequenceRules,
    check_budget: Callable[[int, int], None] | None = None,
) -> JointProjection:
    try:
        graph = build_graph(
            observed,
            evidence,
            terminal_mode=terminal_mode,
            sequence_rules=sequence_rules,
            check_budget=check_budget,
            retain_roster_history=True,
        )
    except OnePointPerClipError:
        return _hold_match(observed, terminal_mode, sequence_rules)
    support = reachability(graph.lattice)
    points, options, transitions = [], [], []
    windows = zip(observed.clips, graph.window_layers, graph.window_choices, strict=True)
    for window, (clip, (start, stop), (first_choice, stop_choice)) in enumerate(windows):
        timing = graph.contact_timing[window] if graph.contact_timing else ()
        measured_frames = {
            row.source_event_id: row.measured_frame
            for row in timing
            if row.measured_frame is not None
        }
        source_frames = {row.source_event_id: row.nominal_frame for row in timing}
        arcs = [arc for layer in support.connected[start:stop] for arc in layer]
        projections = {
            arc: {
                **arc_projection(graph, arc),
                **_pair_facts(graph, arc, clip, evidence),
            }
            for arc in arcs
        }
        for arc, facts in projections.items():
            point = graph.choices[arc.choice].point
            if point is not None and facts.get("point_end") is not None:
                facts["deciding_contact_event_id"] = (
                    point.outcome.deciding_contact_event_id
                )
                facts["terminal_event_id"] = point.outcome.terminal_event_id
        observed_starts = {
            opening
            for arc in arcs
            if (opening := observed_opening(graph, arc)) is not None
        }
        for frame, source_id in sorted(observed_starts):
            points.append(
                _point(
                    graph,
                    arcs,
                    clip,
                    projections,
                    frame,
                    source_id,
                    f"event/{source_id}",
                    measured_frames,
                    source_frames,
                )
            )
        unobserved = {
            graph.choices[arc.choice].start_frame
            for arc in arcs
            if graph.choices[arc.choice].point is not None
            and observed_opening(graph, arc) is None
        }
        if not observed_starts and not unobserved:
            unobserved.add(0)
        for frame in sorted(unobserved):
            points.append(
                _point(
                    graph, arcs, clip, projections, frame, None, f"window/{frame}",
                    measured_frames, source_frames,
                )
            )

        legal: set[int] = set()
        for layer in range(start, stop):
            legal.update(arc.choice for arc in graph.lattice.layers[layer])
            for arc in support.connected[layer]:
                transitions.append(
                    {
                        "clip_id": clip.clip_id,
                        "option_index": arc.choice,
                        "start_layer": layer,
                        "stop_layer": arc.stop,
                        "before_state": arc.before,
                        "after_state": arc.after,
                        "before": asdict(graph.states[arc.before]),
                        "after": asdict(graph.states[arc.after]),
                        "facts": {
                            field: _record_value(value)
                            for field, value in projections[arc].items()
                        },
                        "evidence": {
                            "cost": asdict(arc.cost),
                            "rejections": arc_rejection_evidence(graph, arc, evidence),
                        },
                    }
                )
        supported = {arc.choice for arc in arcs}
        for index in range(first_choice, stop_choice):
            status = (
                "supported"
                if index in supported
                else "no_complete_minimum_path"
                if index in legal
                else "no_legal_transition"
            )
            options.append(_option(graph, clip, index, status, evidence, timing))
    return JointProjection(
        support.rejected,
        len(graph.lattice.layers),
        tuple(points),
        tuple(options),
        tuple(transitions),
        terminal_mode,
        sequence_rules,
    )
