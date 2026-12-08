"""Build audit-only references from confirmed scores and independent visual labels."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from src.tennis_scene.analytics.identity.serves import ServeEvent, observe_serve
from src.tennis_scene.analytics.ingest.score_adapter import ScoredVideo
from src.tennis_scene.analytics.ingest.v4_reader import V4Clip, V4Release
from src.tennis_scene.analytics.point_outcome.ground_truth import GroundTruth
from src.tennis_scene.evaluation.match import VisualHitterReference
from src.utils.tennis_match import (
    MatchSetup,
    MatchState,
    Player,
    PointContext,
    PointWon,
    initial_states,
    point_context,
    transition,
)
from src.utils.tennis_scoring import CourtEnd, ScoreCount, Side

# Fixed by the independent visual identity and team-end audit.
ROSTER: dict[Side, tuple[str, str]] = {
    "A": ("player_02", "player_04"),
    "B": ("player_01", "player_03"),
}
SLOTS = {
    gid: Player(team, i) for team, pair in ROSTER.items() for i, gid in enumerate(pair)
}
Values = dict[str, str | int | None]


@dataclass(frozen=True, slots=True)
class ScoreReference:
    clip_id: str
    before: ScoreCount
    after: ScoreCount
    server: Side
    winner: Side


@dataclass(frozen=True, slots=True)
class LegalService:
    state: MatchState
    context: PointContext

    def values(self) -> Values:
        context = self.context
        return {
            "server_player": ROSTER[context.server.team][context.server.slot],
            "server_team": context.server.team,
            "serve_end": context.court_end,
            "service_court": context.service_court,
            "team_a_end": self.state.end_for("A"),
            "team_b_end": self.state.end_for("B"),
        }


def replay_scores(
    setup: MatchSetup, ledger: Iterable[ScoreReference]
) -> dict[str, tuple[LegalService, ...]]:
    """Replay adjudicated winners and preserve each legal doubles service order."""
    states = initial_states(setup)
    observed = {}
    for row in ledger:
        legal = tuple(
            LegalService(state, point_context(setup, state))
            for state in states
            if state.count == row.before
        )
        if not legal or any(entry.context.server.team != row.server for entry in legal):
            raise ValueError(
                f"{row.clip_id}: confirmed service or score conflicts with C12"
            )
        following = {
            state
            for entry in legal
            for state in transition(setup, entry.state, PointWon(row.winner)).states
        }
        if not following or any(state.count != row.after for state in following):
            raise ValueError(
                f"{row.clip_id}: confirmed point result conflicts with C12"
            )
        observed[row.clip_id] = legal
        states = tuple(sorted(following, key=lambda state: state.first_players))
    return observed


def ledger_from_scores(video: ScoredVideo) -> list[ScoreReference]:
    if not video.match_complete:
        raise ValueError("The audit requires the complete confirmed Meiji score chain")
    ledger = []
    keys: set[str] = set()
    for clip in video.clips:
        score, after, key = clip.confirmed, clip.score_after, clip.match_point_key
        if (
            score is None
            or score.before is None
            or after is None
            or score.server is None
            or score.winner is None
            or key is None
            or key in keys
        ):
            raise ValueError(
                f"{clip.v4.clip_id}: expected one confirmed point per V6 clip"
            )
        keys.add(key)
        ledger.append(
            ScoreReference(
                clip.v4.clip_id, score.before, after, score.server, score.winner
            )
        )
    return ledger


def match_visual_players(
    release: V4Release, reference: VisualHitterReference
) -> dict[tuple[str, str], str]:
    """Attach the match-local visual references to the published shot timeline."""
    clips = {clip.clip.clip_name: clip for clip in release.clips}
    shots = {
        (clip.clip.clip_name, event.source_event_id): event
        for clip in release.clips
        for event in clip.events
        if event.adopted_in_v4 and event.kind == "shot"
    }
    result = {}
    for label in reference.labels:
        key = (label.clip_name, label.source_event_id)
        event = shots.get(key)
        if event is None or (event.frame, event.subtype) != (label.frame, label.subtype):
            raise ValueError(f"{key}: visual hitter reference differs from the published shot")
        if label.player_id is not None:
            result[clips[label.clip_name].clip_id, label.source_event_id] = label.player_id
    return result


@dataclass(frozen=True, slots=True)
class PointReference:
    values: Values
    attempts: dict[str, Values]
    legal: tuple[LegalService, ...]
    split: str


def _signed_end(end: int) -> CourtEnd:
    return 1 if end == 1 else -1


def _one(values: Iterable[str | int | None]) -> str | int | None:
    present = {value for value in values if value is not None}
    return present.pop() if len(present) == 1 else None


def _visual_receivers(clip: V4Clip, serve_ids: set[str]) -> dict[str, str]:
    events = [
        ServeEvent(
            i,
            e.source_event_id,
            e.frame,
            e.kind,
            e.subtype,
            e.status,
            e.court_side,
            not e.in_point,
        )
        for i, e in enumerate(clip.events)
        if e.adopted_in_v4
    ]
    result = {}
    indexes = [
        i for i, event in enumerate(events) if event.source_event_id in serve_ids
    ]
    for start, stop in zip(indexes, [*indexes[1:], len(events)], strict=False):
        observed = observe_serve(events[start], events[start + 1 : stop], clip.coverage)
        if observed.result == "in" and observed.outcome is not None:
            result[observed.serve.source_event_id] = observed.outcome.source_event_id
    return result


def build_references(
    scores: ScoredVideo,
    terminal: GroundTruth,
    setup: MatchSetup,
    players: dict[tuple[str, str], str],
) -> dict[str, PointReference]:
    ledger = ledger_from_scores(scores)
    legal = replay_scores(setup, ledger)
    result = {}
    for score, clip in zip(ledger, scores.clips, strict=True):
        cid = score.clip_id
        contexts = legal[cid]
        terminal_point = terminal.points[cid]
        a_end: CourtEnd | None = None
        if terminal_point.winner_consistency == "consistent":
            sign = (
                terminal_point.winner_side
                if score.winner == "A"
                else -terminal_point.winner_side
            )
            a_end = _signed_end(sign)
        score_values: Values = {
            "server_team": score.server,
            "service_court": _one(entry.context.service_court for entry in contexts),
            "team_a_end": a_end,
            "team_b_end": -a_end if a_end is not None else None,
        }
        linked = {
            attempt.source_event_id: attempt
            for attempt in terminal_point.serve_attempts
            if attempt.source_event_id is not None
        }
        returns = _visual_receivers(clip.v4, set(linked))
        events = {event.source_event_id: event for event in clip.v4.events}
        attempts: dict[str, Values] = {}
        for event_id, attempt in linked.items():
            event = events[event_id]
            returned = returns.get(event_id) if attempt.result == "in" else None
            attempts[event_id] = {
                **score_values,
                "serve_end": event.court_side
                if event.status == "certain" and event.court_side in (-1, 1)
                else None,
                "server_player": players.get((cid, event_id)),
                "receiver": players.get((cid, returned))
                if returned is not None
                else None,
            }
        point = {
            **score_values,
            **{
                field: _one(values[field] for values in attempts.values())
                for field in ("serve_end", "server_player", "receiver")
            },
        }
        result[cid] = PointReference(point, attempts, contexts, clip.v4.split)
    return result
