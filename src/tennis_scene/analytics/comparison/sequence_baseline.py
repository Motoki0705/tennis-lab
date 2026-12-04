"""Project C15's observed local points and retained C4 prefix for comparison."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from src.tennis_scene.analytics.identity.pairs import pair_key
from src.tennis_scene.analytics.point_outcome.sequence.baseline import opening_roster
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    MatchInput,
    MatchPrediction,
    SequenceEdge,
    SequenceState,
)
from src.tennis_scene.analytics.point_outcome.sequence.projection import (
    ATTEMPT_FIELDS,
    FIELDS,
    SequenceProjection,
    _fact,
    _record_value,
)

Row = dict[str, Any]


def _score_facts(edge: SequenceEdge) -> Row:
    before = edge.before.match.count
    after = edge.after.match.count
    return {
        "winner_team": edge.winner,
        "server_team": edge.server,
        "score_before": before,
        "score_after": after,
        "games_before": before.games,
        "games_after": after.games,
        "game_boundary": edge.game_ended,
        "scored_transition": (before, after, edge.server, edge.winner, edge.game_ended),
    }


def project_score_prefix(
    observed: MatchInput, prediction: MatchPrediction
) -> SequenceProjection:
    """Represent the C15 output in the statistics projection's common shape."""
    if [clip.clip_id for clip in observed.clips] != [
        clip.clip_id for clip in prediction.clips
    ]:
        raise ValueError("C15 output does not cover the observed timeline in order")

    opening = opening_roster(observed)
    pair_ids = (
        {-1: pair_key(opening.members[0]), 1: pair_key(opening.members[1])}
        if opening is not None
        else {}
    )
    points: list[Row] = []
    options: list[Row] = []
    transitions: list[Row] = []
    state_ids: dict[SequenceState, int] = {}
    for clip, predicted in zip(observed.clips, prediction.clips, strict=True):
        events = {event.source_event_id: event for event in clip.events}
        for index, step in enumerate(predicted.steps):
            point = predicted.points[index] if predicted.points else None
            start = point.start if point is not None else 0
            stop = point.end if point is not None else len(clip.track.valid)
            window = [event for event in clip.events if start <= event.frame < stop]
            serve = point.serves[0] if point is not None and point.serves else None
            anchor = serve.attempt.source_event_id if serve is not None else None
            frame = serve.frame if serve is not None else start
            if anchor is not None and (
                events[anchor].frame != frame or not start <= frame < stop
            ):
                raise ValueError(f"{clip.clip_id}/{anchor}: invalid local point anchor")

            same_point = anchor is not None
            hold = step.hold_reason
            layer = len(options)
            outcome = point.outcome if point is not None else None
            terminal = outcome.terminal_frame if outcome is not None else None
            local = {
                "point_start": serve.frame if serve is not None else None,
                "point_end": terminal,
                "server_side": serve.end if serve is not None else None,
                "service_court": serve.court if serve is not None else None,
                "winner_side": outcome.winner_side if outcome is not None else None,
                "terminal_cause": (
                    outcome.terminal_cause
                    if outcome is not None and outcome.terminal_cause != "unknown"
                    else None
                ),
                "terminal_event_id": (
                    outcome.terminal_event_id if outcome is not None else None
                ),
                "deciding_contact_event_id": (
                    outcome.deciding_contact_event_id if outcome is not None else None
                ),
                "server_pair": (
                    pair_ids.get(serve.opening_pair_end)
                    if serve is not None and serve.opening_pair_end is not None
                    else None
                ),
                "winner_pair": (
                    pair_ids.get(point.winning_pair_end)
                    if point is not None and point.winning_pair_end is not None
                    else None
                ),
            }
            scored = [_score_facts(edge) for edge in step.transitions]
            facts = {}
            for field in FIELDS:
                alternatives = (
                    (local[field],)
                    if field in local
                    else tuple(row[field] for row in scored if field in row)
                )
                facts[field] = _fact(alternatives, same_point)
                if not alternatives and hold is not None:
                    facts[field]["hold_reason"] = hold
            if local["terminal_cause"] is None and outcome is not None:
                reason = outcome.cause_hold_reason or outcome.hold_reason
                if reason is not None:
                    facts["terminal_cause"]["hold_reason"] = reason

            attempts = {}
            members = (
                [
                    event.source_event_id
                    for event in window
                    if event.in_point
                    and frame <= event.frame
                    and (terminal is None or event.frame <= terminal)
                ]
                if same_point
                else []
            )
            for delivery in point.serves if point is not None else ():
                attempt = delivery.attempt
                values = {
                    "number": attempt.serve_number,
                    "replay_index": attempt.replay_index,
                    "result": attempt.result if attempt.result != "unknown" else None,
                    "fault_cause": attempt.fault_cause,
                    "server_side": delivery.end,
                }
                linked = attempt.source_event_id in members
                attempts[attempt.source_event_id] = {
                    "frame": delivery.frame,
                    "same_point": linked,
                    "facts": {
                        field: _fact((values[field],), linked)
                        for field in ATTEMPT_FIELDS
                    },
                    "hold_reasons": [attempt.hold_reason]
                    if attempt.hold_reason
                    else [],
                    "source_event_ids": sorted(
                        {
                            key
                            for key in (
                                attempt.source_event_id,
                                attempt.outcome_event_id,
                            )
                            if key is not None
                        }
                    ),
                }
            points.append(
                {
                    "clip_id": clip.clip_id,
                    "projection_key": f"event/{anchor}"
                    if anchor
                    else f"window/{start}",
                    "anchor_source_event_id": anchor,
                    "anchor_frame": frame,
                    "facts": facts,
                    "attempts": attempts,
                    "evidence": {
                        "same_point": same_point,
                        "option_indices": [layer],
                        "member_source_event_ids": members,
                        "hold_reason": None
                        if same_point
                        else "point_opening_unobserved",
                        "score_hold_reason": hold,
                    },
                }
            )
            options.append(
                {
                    "clip_id": clip.clip_id,
                    "option_index": layer,
                    "start_frame": start,
                    "stop_frame": stop,
                    "status": "supported"
                    if point is not None
                    else "no_legal_transition",
                    "evidence": {
                        "point": point is not None,
                        "source_event_ids": [event.source_event_id for event in window],
                        "local_outcome": asdict(outcome)
                        if outcome is not None
                        else None,
                        "serves": [asdict(item) for item in point.serves]
                        if point is not None
                        else [],
                        "score_hold_reason": hold,
                    },
                }
            )
            for edge, row in zip(step.transitions, scored, strict=True):
                before_state = state_ids.setdefault(edge.before, len(state_ids))
                after_state = state_ids.setdefault(edge.after, len(state_ids))
                transitions.append(
                    {
                        "clip_id": clip.clip_id,
                        "option_index": layer,
                        "start_layer": layer,
                        "stop_layer": layer + 1,
                        "before_state": before_state,
                        "after_state": after_state,
                        "before": asdict(edge.before),
                        "after": asdict(edge.after),
                        "facts": {
                            field: _record_value(value)
                            for field, value in {**local, **row}.items()
                        },
                        "evidence": {},
                    }
                )
    return SequenceProjection(
        0, len(options) + 1, tuple(points), tuple(options), tuple(transitions)
    )
