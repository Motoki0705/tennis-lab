"""Extract observed facts from the frozen C18 checkout before scoring."""

from __future__ import annotations

import argparse
import json
from collections.abc import Hashable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.tennis_scene.analytics.point_outcome.sequence.baseline import opening_roster
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import Fact
from src.tennis_scene.analytics.point_outcome.sequence.hypotheses import clip_options
from src.tennis_scene.analytics.point_outcome.sequence.joint import (
    JointGraph,
    build_graph,
)
from src.tennis_scene.analytics.point_outcome.sequence.joint_evaluation import (
    _counts_bounds,
    _covering,
    _fact,
    _point_opening,
    _projection,
    _same_point,
)
from src.tennis_scene.analytics.point_outcome.sequence.lattice import Arc, reachability
from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
    read_meiji_observations,
)
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    ClipObservation,
)
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    PlayerEvidence,
    RosterSpan,
    load_player_evidence,
)
from src.tennis_scene.clip_studio.project import count_to_dict
from src.tennis_scene.pipeline.provenance.source_identity import source_commit
from src.utils.tennis_scoring import ScoreCount

FROZEN = "78d885b9c7b4e7dddd285b1484d1919fca21004d"
C16 = "1f2f92dcf814bd502f10b1f1673e48fd9d2d9e282fe02bfb2160837af66ceff4"
POINT_FIELDS = (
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


def _value(value: Hashable) -> Any:
    if isinstance(value, ScoreCount):
        return count_to_dict(value)
    if isinstance(value, tuple):
        return [_value(item) for item in value]
    return value


def _evidence(fact: Fact, same_point: bool, *, missing: bool) -> dict[str, Any]:
    candidates = sorted((_value(value) for value in fact.candidates), key=json.dumps)
    if fact.confirmed:
        hold = None
    elif not same_point:
        hold = "point_correspondence_unresolved"
    elif not fact.complete:
        hold = "point_or_value_unobserved"
    else:
        hold = "multiple_candidates"
    return {
        "confirmed": candidates[0] if fact.confirmed else None,
        "candidates": candidates,
        "bounds": _counts_bounds(fact.candidates),
        "missing_value": missing,
        "hold_reason": hold,
    }


def _summarize(values: tuple[Hashable | None, ...], same: bool) -> dict[str, Any]:
    return _evidence(
        _fact(None, values, same_point=same), same, missing=not values or None in values
    )


def _path_facts(
    graph: JointGraph,
    arc: Arc,
    clip: ClipObservation,
    players: PlayerEvidence,
) -> dict[str, Hashable | None]:
    fields = _projection(graph, arc)
    option = graph.choices[arc.choice]
    point = option.point
    if point is None:
        return fields
    if fields["point_end"] is not None:
        for name in ("terminal_event_id", "deciding_contact_event_id"):
            fields[name] = getattr(point.outcome, name)
    if not point.serves:
        return fields
    first = point.serves[0]
    roster = clip.roster(first.frame)
    observation = players.attempts.get((clip.clip_id, first.attempt.source_event_id))
    if roster is None or (
        observation is not None and "possible_track_relink" in observation.holds
    ):
        return fields
    edge = graph.score_edge(arc)
    context = graph.contexts[arc.before]
    assert context is not None
    for team, prefix in ((edge.server, "server"), (edge.winner, "winner")):
        if prefix == "winner" and option.latent:
            continue
        physical_end = edge.before.match.end_for(team)
        opening_end = (
            edge.before.opening_a_end if team == "A" else -edge.before.opening_a_end
        )
        on_end = roster.members[0 if physical_end == -1 else 1]
        named = [
            name
            for name in on_end
            if players.slots.get(name, (None, None))[0] == opening_end
        ]
        expected_size = sum(end == opening_end for end, _ in players.slots.values())
        if not named or len(named) != len(on_end) or len(named) != expected_size:
            continue
        fields[f"{prefix}_pair"] = json.dumps(sorted(named), separators=(",", ":"))
        if prefix == "server" and observation is not None:
            server = observation.fields.get("server_player")
            receiver = observation.fields.get("receiver")
            if server is not None and players.slots.get(str(server.value)) == (
                opening_end,
                context.server.slot,
            ):
                fields["server_player"] = str(server.value)
            if (
                receiver is not None
                and str(receiver.value) in roster.members[0 if physical_end == 1 else 1]
            ):
                fields["receiver_player"] = str(receiver.value)
    return fields


def _rejections(
    graph: JointGraph,
    arc: Arc,
    players: PlayerEvidence,
    earlier: frozenset[RosterSpan],
) -> tuple[list[dict[str, Any]], frozenset[RosterSpan]]:
    option = graph.choices[arc.choice]
    point = option.point
    violations: list[dict[str, Any]] = []
    paid = set(earlier)
    if point is None:
        return violations, earlier
    edge = graph.score_edge(arc)
    context = graph.contexts[arc.before]
    assert context is not None
    if point.outcome.winner_side not in (None, edge.before.match.end_for(edge.winner)):
        violations.append(
            {
                "kind": "terminal_end_conflict",
                "source_event_ids": list(point.outcome.evidence_event_ids),
            }
        )
    opening_end = edge.before.opening_a_end
    serving_end = opening_end if edge.server == "A" else -opening_end
    role_fields = {
        "serve_end": context.court_end,
        "service_court": context.service_court,
        "server_pair": serving_end,
        f"pair_end_{serving_end}": edge.before.match.end_for(edge.server),
        f"pair_end_{-serving_end}": -edge.before.match.end_for(edge.server),
    }
    for serve, player in zip(point.serves, option.contacts, strict=True):
        source = serve.attempt.source_event_id
        local_conflict = (
            source in option.rejected_contacts
            or serve.end not in (None, context.court_end)
            or serve.court not in (None, context.service_court)
            or (
                serve.opening_pair_end not in (None, serving_end)
                and not (player is not None and "possible_track_relink" in player.holds)
            )
        )
        fields = []
        if player is not None:
            for name, candidate in player.fields.items():
                slot = players.slots.get(str(candidate.value))
                if name == "server_player":
                    agrees = slot is None or slot == (serving_end, context.server.slot)
                elif name == "receiver":
                    agrees = slot is None or slot[0] == -serving_end
                else:
                    agrees = candidate.value == role_fields[name]
                if agrees:
                    continue
                span = candidate.roster_span
                if span is None:
                    fields.append(name)
                else:
                    paid.add(span)
                    violations.append(
                        {
                            "kind": "roster_end_conflict",
                            "roster_span": list(span),
                            "field": name,
                            "source_event_id": source,
                            "charged_on_earlier_edge": span in earlier,
                        }
                    )
        if local_conflict or fields:
            violations.append(
                {
                    "kind": "service_contact_conflict",
                    "source_event_id": source,
                    "local_conflict": local_conflict,
                    "player_fields": sorted(fields),
                }
            )
    return violations, frozenset(paid)


def _attempts(
    graph: JointGraph,
    clip_edges: list[Arc],
    openings_at_frame: list[Arc],
    opening: tuple[int, str],
) -> dict[str, Any]:
    sources = {
        (serve.frame, serve.attempt.source_event_id)
        for option_id in {edge.choice for edge in openings_at_frame}
        if (option := graph.choices[option_id]).point is not None
        for serve in option.point.serves
    }
    result = {}
    for frame, source_id in sorted(sources):
        covering = _covering(graph, clip_edges, frame)
        observations = {}
        for edge in covering:
            point = graph.choices[edge.choice].point
            if point is not None:
                for serve in point.serves:
                    if serve.attempt.source_event_id == source_id:
                        observations[edge] = serve.attempt
        same = (
            bool(covering)
            and len(observations) == len(covering)
            and _same_point(graph, covering)
            and _point_opening(graph, covering[0]) == opening
        )
        values: list[tuple[Hashable | None, ...]] = []
        for edge in covering:
            attempt = observations.get(edge)
            context = graph.contexts[edge.before]
            values.append(
                (
                    attempt.serve_number,
                    attempt.replay_index,
                    None if attempt.result == "unknown" else attempt.result,
                    attempt.fault_cause,
                    context.court_end if context is not None else None,
                )
                if attempt is not None
                else (None,) * len(ATTEMPT_FIELDS)
            )
        result[source_id] = {
            "frame": frame,
            "same_point": same,
            "facts": {
                field: _summarize(observed, same)
                for field, observed in zip(
                    ATTEMPT_FIELDS, zip(*values, strict=True), strict=True
                )
            },
            "hold_reasons": sorted(
                {
                    attempt.hold_reason
                    for attempt in observations.values()
                    if attempt.hold_reason
                }
            ),
            "source_event_ids": sorted(
                {source_id}
                | {
                    attempt.outcome_event_id
                    for attempt in observations.values()
                    if attempt.outcome_event_id is not None
                }
            ),
        }
    return result


def extract(root: Path, players: Path) -> dict[str, Any]:
    if source_commit() != FROZEN:
        raise ValueError(
            f"Run the reference exporter from the C18 checkout at {FROZEN}"
        )
    observed = read_meiji_observations(
        root, boundaries="observed", opening="unknown", identity="match_default"
    )
    release = observed.release
    match = observed.match
    evidence = load_player_evidence(
        players,
        C16,
        match,
        dataset=release.dataset_id,
        video=release.video_id,
        manifest=release.manifest_sha256,
        sums=release.sha256sums_sha256,
        condition="match_default",
    )
    graph = build_graph(match, evidence, terminal_mode="unconstrained")
    support = reachability(graph.lattice)
    option_index = 0
    points, options, transitions = [], [], []
    charged: dict[tuple[int, int], frozenset[RosterSpan]] = {
        (0, state): frozenset() for state in graph.lattice.initial
    }
    for clip, (first, stop) in zip(match.clips, graph.window_layers, strict=True):
        arcs = [arc for layer in support.connected[first:stop] for arc in layer]
        arc_facts = {arc: _path_facts(graph, arc, clip, evidence) for arc in arcs}
        event_frames = {event.source_event_id: event.frame for event in clip.events}
        retained = {arc.choice for arc in arcs}
        feasible = {
            arc.choice for layer in graph.lattice.layers[first:stop] for arc in layer
        }
        window = clip_options(clip, match, opening_roster(match), evidence)
        remaining: dict[int, set[RosterSpan]] = {stop: set()}
        for layer, group in reversed(list(enumerate(window, first))):
            remaining[layer] = remaining[layer + 1] | {
                item.roster_span
                for option in group
                for contact in option.contacts
                if contact is not None
                for item in contact.fields.values()
                if item.roster_span is not None
            }
        for group in window:
            for choice in group:
                if choice != graph.choices[option_index]:
                    raise ValueError(f"Option inventory changed in {clip.clip_id}")
                point = choice.point
                options.append(
                    {
                        "clip_id": clip.clip_id,
                        "option_index": option_index,
                        "start_frame": choice.start_frame,
                        "stop_frame": choice.stop_frame,
                        "status": "supported"
                        if option_index in retained
                        else (
                            "no_complete_minimum_path"
                            if option_index in feasible
                            else "no_legal_transition"
                        ),
                        "point": point is not None,
                        "latent": choice.latent,
                        "double_fault": choice.double_fault,
                        "reason": choice.reason,
                        "rejected_contacts": sorted(choice.rejected_contacts),
                        "local_outcome": asdict(point.outcome)
                        if point is not None
                        else None,
                        "serves": [asdict(serve) for serve in point.serves]
                        if point is not None
                        else [],
                        "source_event_ids": [
                            event.source_event_id
                            for event in clip.events
                            if choice.start_frame <= event.frame < choice.stop_frame
                        ],
                        "player_holds": list(
                            evidence.point_flags.get(clip.clip_id, ())
                        ),
                    }
                )
                option_index += 1
        for layer in range(first, stop):
            for arc in support.connected[layer]:
                reasons, paid = _rejections(
                    graph, arc, evidence, charged[layer, arc.before]
                )
                retained_spans = paid & remaining[arc.stop]
                if (
                    charged.setdefault((arc.stop, arc.after), retained_spans)
                    != retained_spans
                ):
                    raise ValueError(
                        "Frozen paths disagree over the same state's roster charges"
                    )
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
                            name: _value(value)
                            for name, value in arc_facts[arc].items()
                        },
                        "cost": asdict(arc.cost),
                        "rejections": reasons,
                    }
                )

        anchors: set[tuple[int, str | None]] = set()
        for arc in arcs:
            choice = graph.choices[arc.choice]
            if choice.point is not None:
                anchors.add(_point_opening(graph, arc) or (choice.start_frame, None))
        for frame, source_id in sorted(
            anchors or {(0, None)}, key=lambda item: (item[0], item[1] or "")
        ):
            covering = _covering(graph, arcs, frame)
            opening = (frame, source_id) if source_id is not None else None
            same = _same_point(graph, covering) and opening == _point_opening(
                graph, covering[0]
            )
            facts = {
                name: _summarize(
                    tuple(arc_facts[arc].get(name) for arc in covering), same
                )
                for name in POINT_FIELDS
            }
            member_ids = []
            last = facts["point_end"]["confirmed"]
            if same:
                for event in clip.events:
                    if (
                        event.in_point
                        and frame <= event.frame
                        and (last is None or event.frame <= last)
                    ):
                        at_event = _covering(graph, arcs, event.frame)
                        if (
                            _same_point(graph, at_event)
                            and _point_opening(graph, at_event[0]) == opening
                        ):
                            member_ids.append(event.source_event_id)
            points.append(
                {
                    "clip_id": clip.clip_id,
                    "anchor_frame": frame,
                    "anchor_source_event_id": source_id,
                    "projected": same,
                    "option_indices": sorted({arc.choice for arc in covering}),
                    "member_source_event_ids": member_ids,
                    "facts": facts,
                    "common_events": {
                        name: [event, event_frames[event]]
                        if (event := facts[name]["confirmed"]) is not None
                        else None
                        for name in ("terminal_event_id", "deciding_contact_event_id")
                    },
                    "attempts": _attempts(graph, arcs, covering, opening)
                    if opening is not None
                    else {},
                }
            )
    return {
        "reference_head": FROZEN,
        "input_pins": {**observed.pins, "c16": C16},
        "clip_ids": [clip.clip_id for clip in match.clips],
        "rejected_groups": support.rejected,
        "layer_count": len(graph.lattice.layers),
        "points": points,
        "options": options,
        "transitions": transitions,
        "generated_arcs": sum(map(len, graph.lattice.layers)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meiji-root", type=Path, required=True)
    parser.add_argument("--players", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            extract(args.meiji_root, args.players), sort_keys=True, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
