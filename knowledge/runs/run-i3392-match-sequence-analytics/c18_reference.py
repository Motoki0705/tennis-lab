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
    _point_facts,
    _point_opening,
    _projection,
    _same_point,
)
from src.tennis_scene.analytics.point_outcome.sequence.lattice import Arc, reachability
from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
    read_meiji_observations,
)
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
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
)
ATTEMPT_FIELDS = ("number", "replay_index", "result", "fault_cause", "server_side")


def _value(value: Hashable) -> Any:
    if isinstance(value, ScoreCount):
        return count_to_dict(value)
    if isinstance(value, tuple):
        return [_value(item) for item in value]
    return value


def _evidence(fact: Fact, same_point: bool) -> dict[str, Any]:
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
        "hold_reason": hold,
    }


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
                field: _evidence(_fact(None, observed, same_point=same), same)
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
    graph = build_graph(match, evidence)
    support = reachability(graph.lattice)
    option_index = 0
    points, options, transitions = [], [], []
    for clip, (first, stop) in zip(match.clips, graph.window_layers, strict=True):
        arcs = [arc for layer in support.connected[first:stop] for arc in layer]
        retained = {arc.choice for arc in arcs}
        feasible = {
            arc.choice for layer in graph.lattice.layers[first:stop] for arc in layer
        }
        for group in clip_options(clip, match, opening_roster(match), evidence):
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
                            for name, value in _projection(graph, arc).items()
                        },
                        "cost": asdict(arc.cost),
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
            facts = _point_facts(graph, covering, dict.fromkeys(POINT_FIELDS))
            member_ids = []
            end = facts["point_end"]
            last = next(iter(end.candidates)) if end.confirmed else None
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
                    "facts": {
                        name: _evidence(fact, same) for name, fact in facts.items()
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
