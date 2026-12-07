"""The C3 point rules and C4 score prefix, using the C12 match state."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import partial
from time import perf_counter
from typing import Literal

from src.tennis_scene.analytics.geometry import SERVE_SUBTYPES
from src.tennis_scene.analytics.point_outcome.auto_point import (
    PointSegment,
    segment_points,
)
from src.tennis_scene.analytics.point_outcome.auto_score import (
    UNRELIABLE_SERVICE_HOLDS,
    stops_on_point_hold,
)
from src.tennis_scene.analytics.point_outcome.contact_timing import (
    CONTACT_TIME_ORDER_UNRESOLVED,
)
from src.tennis_scene.analytics.point_outcome.rules import (
    DETAILED_ANNOTATIONS,
    PointOutcome,
    court_side,
    predict_point,
)
from src.tennis_scene.analytics.point_outcome.score_candidates import (
    MAX_SCORE_CANDIDATES,
    OBSERVATION_POLICIES,
    CandidateStep,
    ObservationPolicy,
    forward_score_prefix,
    retain_score_prefix,
)
from src.tennis_scene.analytics.point_outcome.scoring import team_for_side
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    ClipPrediction,
    LocalPoint,
    MatchInput,
    MatchPrediction,
    ObservedServe,
    SequenceEdge,
    SequenceState,
)
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    ClipObservation,
    CourtRoster,
    measured_service_court,
    opening_pair_end,
)
from src.utils.tennis_match import (
    MatchSetup,
    PointWon,
    initial_states,
    point_context,
    transition,
)
from src.utils.tennis_scoring import Side, match_over
from src.utils.tennis_service import ServiceState

BASELINE_VERSION = "annotation_point_rules_score_prefix.v2"


def infer_local_point(
    clip: ClipObservation,
    observed: MatchInput,
    segment: PointSegment,
    opening: CourtRoster | None,
    *,
    bounded_contacts: bool = False,
    serving_players: Mapping[str, str | int] | None = None,
) -> LocalPoint:
    events = clip.events_in_window(segment.start, segment.end)
    track = clip.track
    if segment.end < len(track.valid):
        coverage = (
            track.valid.copy()
            if track.event_coverage is None
            else track.event_coverage.copy()
        )
        coverage[segment.end :] = False
        track = replace(track, event_coverage=coverage)
    disordered = tuple(
        event.source_event_id
        for event in events
        if event.source_event_id in clip.ambiguous_order
    )
    if disordered:
        point = PointOutcome(
            evidence_event_ids=disordered, hold_reason=CONTACT_TIME_ORDER_UNRESOLVED
        )
    else:
        point = predict_point(
            track,
            events,
            mode=DETAILED_ANNOTATIONS,
            profile=observed.profile,
            match_format=observed.setup.discipline,
            bounded_contacts=bounded_contacts,
            excluded_contact_windows=clip.flight_contact_windows()
            if bounded_contacts
            else (),
            one_point_per_clip=(
                bounded_contacts and segment.start == 0 and segment.end == len(track.valid)
                and clip.added_point_boundary is None
            ),
            serving_players=serving_players,
            dead_ball_windows=clip.dead_ball_windows,
            restart_blockers=clip.restart_blockers,
            unadopted_shot_frames=clip.unadopted_shot_frames,
            ball_out_of_reach=clip.ball_out_of_reach,
        )
    by_id = {event.source_event_id: event for event in events}
    serves = []
    for attempt in point.serve_attempts:
        event = by_id[attempt.source_event_id]
        end = court_side(event.court_side)
        timing = clip.timing.get(event.source_event_id)
        serves.append(
            ObservedServe(
                event.frame,
                end,
                measured_service_court(track, event, observed.profile),
                attempt,
                opening_pair_end(opening, clip.contact_roster(event), end),
            ).with_timing(timing)
        )
    timing = clip.timing.get(point.terminal_event_id or "")
    terminal = by_id.get(point.terminal_event_id or "")
    if timing is not None and terminal is not None:
        terminal_roster = clip.contact_roster(terminal)
    elif (source := point.winner_attribution_event_id) is not None:
        anchor = by_id.get(source)
        terminal_roster = clip.contact_roster(anchor) if anchor is not None else None
    else:
        terminal_roster = (
            None if point.terminal_frame is None else clip.roster(point.terminal_frame)
        )
    if timing is not None and timing.measured_frame is None:
        point = replace(point, terminal_frame=None, terminal_time_s=None)
    winner = point.winner_side
    edit = clip.outcome_edit
    if edit is not None and point.terminal_event_id == edit.terminal_event_id:
        if edit.kind == "winner_missing":
            winner = None
        elif edit.kind == "winner_flipped" and winner is not None:
            winner = -1 if winner == 1 else 1
        elif edit.kind == "cause_missing":
            point = replace(
                point,
                terminal_cause="unknown",
                cause_detail=None,
                cause_hold_reason="terminal_cause_observation_missing",
            )
        elif edit.kind == "terminal_time_missing":
            point = replace(
                point, terminal_frame=None, terminal_time_s=None, terminal_event_id=None
            )
        point = replace(point, winner_side=winner)
    return LocalPoint(
        segment.start,
        segment.end,
        point,
        tuple(serves),
        opening_pair_end(opening, terminal_roster, winner),
        segment.merged_segments,
    )


def _local_points(
    clip: ClipObservation,
    observed: MatchInput,
    opening: CourtRoster | None,
) -> tuple[LocalPoint, ...]:
    frames = len(clip.track.valid)
    if observed.boundaries == "oracle_clip":
        return (
            infer_local_point(
                clip, observed, PointSegment(0, frames, "oracle_clip"), opening
            ),
        )
    shots = tuple(
        event for event in clip.events if event.in_point and event.kind == "shot"
    )
    serves = {event.frame: event for event in shots if event.subtype in SERVE_SUBTYPES}
    segments = segment_points(
        frames,
        [shot.frame for shot in shots],
        [(frame, serve.court_side) for frame, serve in serves.items()],
        clip.track.fps,
    )
    cut = clip.added_point_boundary
    if cut is not None:
        split: list[PointSegment] = []
        for segment in segments:
            if segment.start < cut < segment.end:
                split.extend(
                    (
                        replace(segment, end=cut),
                        PointSegment(cut, segment.end, segment.opening),
                    )
                )
            else:
                split.append(segment)
        segments = tuple(split)

    def continues(point: LocalPoint, following: PointSegment) -> bool:
        if following.start == cut or point.outcome.winner_side is not None:
            return False
        if not point.serves:
            return True
        previous = point.serves[-1]
        assert following.opening_frame is not None
        next_serve = serves[following.opening_frame]
        return (
            previous.end is not None
            and next_serve.court_side == previous.end
            and previous.court is not None
            and measured_service_court(clip.track, next_serve, observed.profile)
            == previous.court
        )

    points = []
    index = 0
    while index < len(segments):
        segment = segments[index]
        point = infer_local_point(clip, observed, segment, opening)
        while index + 1 < len(segments) and continues(point, segments[index + 1]):
            index += 1
            segment = replace(
                segment,
                end=segments[index].end,
                merged_segments=segment.merged_segments + 1,
            )
            point = infer_local_point(clip, observed, segment, opening)
        points.append(point)
        index += 1
    return tuple(points)


@dataclass(frozen=True, slots=True)
class _ScoreObservation:
    point: LocalPoint | None
    missing_reason: Literal["point_missing", "overlapping_clip_timeline"] | None = None


def _advance(
    states: tuple[SequenceState, ...],
    item: _ScoreObservation,
    *,
    setup: MatchSetup,
    policy: ObservationPolicy,
    oracle: bool,
    limit: int,
) -> tuple[CandidateStep[SequenceEdge], tuple[SequenceState, ...]]:
    if len(states) > limit:
        return CandidateStep(
            hold_reason="score_candidate_limit_exceeded", incoming=len(states)
        ), ()
    point = item.point
    if item.missing_reason or point is None:
        return CandidateStep(
            hold_reason=item.missing_reason or "point_missing", incoming=len(states)
        ), ()
    hold = point.outcome.hold_reason
    if stops_on_point_hold(hold) and not oracle:
        return CandidateStep(hold_reason=hold, incoming=len(states)), ()
    playable = [
        (state, point_context(setup, state.match))
        for state in states
        if not match_over(setup.rules, state.match.count)
    ]
    if not playable:
        return CandidateStep(
            hold_reason="point_after_match_end", incoming=len(states)
        ), ()

    serve = (
        point.serves[0]
        if point.serves and hold not in UNRELIABLE_SERVICE_HOLDS
        else None
    )
    if serve is not None and serve.opening_pair_end is not None:
        matching = [
            (state, context)
            for state, context in playable
            if team_for_side(serve.opening_pair_end, state.opening_a_end)
            == context.server.team
        ]
        if not matching:
            return CandidateStep(
                hold_reason="score_server_conflict", incoming=len(states)
            ), ()
    else:
        matching = playable
    if policy == "service_and_end" and serve is not None and serve.end is not None:
        matching = [
            (state, context)
            for state, context in matching
            if context.court_end == serve.end
        ]
        if not matching:
            return CandidateStep(
                hold_reason="score_court_end_conflict", incoming=len(states)
            ), ()

    edges: list[SequenceEdge] = []
    for state, context in matching:
        winners: tuple[Side, ...] = (
            ("A", "B")
            if point.winning_pair_end is None
            else (team_for_side(point.winning_pair_end, state.opening_a_end),)
        )
        for winner in winners:
            result = transition(setup, state.match, PointWon(winner))
            edges.extend(
                SequenceEdge(
                    state,
                    SequenceState(after, state.opening_a_end),
                    context.server.team,
                    winner,
                    result.game_ended,
                )
                for after in result.states
            )
    following = tuple(dict.fromkeys(edge.after for edge in edges))
    if len(following) > limit:
        return CandidateStep(
            hold_reason="score_candidate_limit_exceeded",
            incoming=len(states),
            matching=len(matching),
            following=len(following),
        ), ()
    return CandidateStep(
        tuple(edges),
        incoming=len(states),
        matching=len(matching),
        following=len(following),
    ), following


def infer_baseline(
    observed: MatchInput,
    *,
    observation_policy: ObservationPolicy = "service",
    limit: int = MAX_SCORE_CANDIDATES,
) -> MatchPrediction:
    """Run the local rules on each clip and propagate the uninterrupted C4 prefix."""
    if (
        observation_policy not in OBSERVATION_POLICIES
        or type(limit) is not int
        or limit < 1
    ):
        raise ValueError("Invalid score prefix policy or state limit")
    setup = observed.setup
    if any(item.service != ServiceState() for item in setup.initial):
        raise ValueError("The annotated baseline starts at a point opening")

    start = perf_counter()
    opening = opening_roster(observed)
    local = []
    local_times = []
    for clip in observed.clips:
        clip_start = perf_counter()
        local.append(_local_points(clip, observed, opening))
        local_times.append(perf_counter() - clip_start)
    local_seconds = perf_counter() - start

    start = perf_counter()
    timeline = []
    previous_end = 0.0
    for clip, points in zip(observed.clips, local, strict=True):
        overlapping = clip.source_start_s < previous_end
        if not points:
            timeline.append(_ScoreObservation(None, "point_missing"))
        else:
            reason: Literal["overlapping_clip_timeline"] | None = (
                "overlapping_clip_timeline" if overlapping else None
            )
            timeline.extend(_ScoreObservation(point, reason) for point in points)
        previous_end = max(previous_end, clip.source_end_s)
    states = tuple(
        SequenceState(state, state.team_a_end) for state in initial_states(setup)
    )
    advance = partial(
        _advance,
        setup=setup,
        policy=observation_policy,
        oracle=observed.boundaries == "oracle_clip",
        limit=limit,
    )
    forward = forward_score_prefix(timeline, states, advance)
    scores = retain_score_prefix(
        forward, lambda edge: edge.before, lambda edge: edge.after
    )

    clips = []
    index = 0
    for clip, points, local_time in zip(
        observed.clips, local, local_times, strict=True
    ):
        next_index = index + max(1, len(points))
        clips.append(
            ClipPrediction(
                clip.clip_id,
                points,
                scores[index:next_index],
                tuple(len(step.transitions) for step in forward[index:next_index]),
                local_time,
            )
        )
        index = next_index
    return MatchPrediction(tuple(clips), local_seconds, perf_counter() - start)


def opening_roster(observed: MatchInput) -> CourtRoster | None:
    first = observed.clips[0]
    earliest = next(
        (event for event in first.events if event.in_point and event.kind == "shot"),
        None,
    )
    return (
        first.contact_roster(earliest)
        if earliest is not None and earliest.subtype in SERVE_SUBTYPES
        else None
    )
