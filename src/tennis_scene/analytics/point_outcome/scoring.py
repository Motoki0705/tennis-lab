"""Advance a score ledger using independent anchors and predicted point winners."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from src.tennis_scene.analytics.point_outcome.rules import CourtSide
from src.tennis_scene.clip_studio.project import MatchSettings
from src.tennis_scene.clip_studio.score_chain import Position
from src.utils.tennis_scoring import ZERO, ScoreCount, Side, match_over, validate_before

AnchorPolicy = Literal["P0", "P1", "P2"]
POLICIES: tuple[AnchorPolicy, ...] = ("P0", "P1", "P2")
PointStatus = Literal[
    "point", "not_point", "point_missing", "multiple_points", "duplicate"
]


@dataclass(frozen=True, slots=True)
class ConfirmedAnchor:
    before: ScoreCount
    server: Side


@dataclass(frozen=True, slots=True)
class ScoreInput:
    clip_id: str
    status: PointStatus = "point"
    winner_team: Side | None = None
    winner_side: CourtSide | None = None
    serving_court_side: CourtSide | None = None
    team_a_court_side: CourtSide | None = None
    observed_server_team: Side | None = None
    anchor: ConfirmedAnchor | None = None
    initial: bool = False
    hold_reason: str | None = None


@dataclass(frozen=True, slots=True)
class ScoreState:
    clip_id: str
    before: ScoreCount | None = None
    after: ScoreCount | None = None
    server: Side | None = None
    winner_team: Side | None = None
    team_a_court_side: CourtSide | None = None
    game_ended: bool | None = None
    match_ended: bool | None = None
    hold_reason: str | None = None
    anchor_used: bool = False
    anchor_recovery_attempt: bool = False


@dataclass(frozen=True, slots=True)
class ScoreChain:
    states: tuple[ScoreState, ...]
    match_complete: bool


def team_for_side(side: CourtSide, a_side: CourtSide) -> Side:
    return "A" if side == a_side else "B"


def side_for_team(team: Side, a_side: CourtSide) -> CourtSide:
    return a_side if team == "A" else (1 if a_side == -1 else -1)


def game_ended(before: ScoreCount, after: ScoreCount) -> bool:
    return (before.games, before.sets) != (after.games, after.sets)


def initial_position(match: MatchSettings, count: ScoreCount) -> Position | None:
    validate_before(match.rules, count)
    # Later sets do not encode the number of games in the previous sets.
    return Position(count, match.first_server) if count.sets in (None, ZERO) else None


def _transition(
    match: MatchSettings,
    position: Position,
    point: ScoreInput,
    *,
    anchored: bool,
    restart: bool,
) -> tuple[ScoreState, Position | None]:
    before = position.count
    if match_over(match.rules, before):
        return ScoreState(point.clip_id, hold_reason="point_after_match_end"), None
    server = position.server(match)
    a_side = point.team_a_court_side
    serve_side = point.serving_court_side
    winner = point.winner_team
    conflict = point.observed_server_team not in (None, server)
    if serve_side is not None:
        if a_side is None:
            a_side = serve_side if server == "A" else (-1 if serve_side == 1 else 1)
        else:
            conflict |= team_for_side(serve_side, a_side) != server
    if point.winner_side is not None and a_side is not None:
        mapped = team_for_side(point.winner_side, a_side)
        conflict |= winner not in (None, mapped)
        winner = mapped
    reason = "server_or_winner_conflict" if conflict else point.hold_reason
    if winner is None and reason is None:
        reason = (
            "winner_side_mapping_unknown" if point.winner_side else "winner_unknown"
        )
    if reason is not None:
        return (
            ScoreState(
                point.clip_id,
                before=before,
                server=server,
                team_a_court_side=a_side,
                hold_reason=reason,
                anchor_used=anchored,
                anchor_recovery_attempt=restart,
            ),
            None,
        )
    assert winner is not None
    following = position.advance(match, winner)
    after = following.count
    return (
        ScoreState(
            point.clip_id,
            before,
            after,
            server,
            winner,
            a_side,
            game_ended(before, after),
            match_over(match.rules, after),
            anchor_used=anchored,
            anchor_recovery_attempt=restart,
        ),
        following,
    )


def reconstruct_scores(
    match: MatchSettings,
    timeline: Iterable[ScoreInput],
    policy: AnchorPolicy,
    *,
    initial_score: ScoreCount | None = None,
) -> ScoreChain:
    """Advance chronological rows from operator settings or confirmed anchors."""
    if policy not in POLICIES:
        raise ValueError("Unknown anchor policy")
    states = []
    position: Position | None = None
    seen: set[str] = set()
    started = interrupted = continuous = False
    if initial_score is not None:
        if policy != "P0":
            raise ValueError("An explicit initial score requires P0")
        position = initial_position(match, initial_score)
        if position is not None:
            continuous = initial_score == ScoreCount(sets=initial_score.sets)
    for point in timeline:
        if point.clip_id in seen:
            raise ValueError(f"Duplicate clip in score timeline: {point.clip_id}")
        seen.add(point.clip_id)
        if initial_score is not None:
            if point.initial or point.anchor is not None:
                raise ValueError("An explicit initial score rejects confirmed anchors")
            if interrupted:
                states.append(
                    ScoreState(point.clip_id, hold_reason="score_chain_interrupted")
                )
                continue
        if point.initial and (
            started or point.status != "point" or point.anchor is None
        ):
            raise ValueError(
                f"{point.clip_id}: initial anchor must start the score chain"
            )
        if point.status in ("not_point", "duplicate"):
            states.append(ScoreState(point.clip_id, hold_reason=point.status))
            continue
        if point.status != "point":
            states.append(
                ScoreState(point.clip_id, hold_reason=point.hold_reason or point.status)
            )
            position, interrupted, continuous = None, True, False
            continue

        anchor = point.anchor
        use_anchor = anchor is not None and (
            point.initial
            or (policy == "P1" and anchor.before.points == ZERO)
            or (policy == "P2" and interrupted)
        )
        recovering = use_anchor and interrupted
        if use_anchor:
            assert anchor is not None
            anchored_position = Position.anchored(match, anchor.before, anchor.server)
            if anchored_position.server(match) != anchor.server:
                raise ValueError(
                    f"{point.clip_id}: anchor server disagrees with match rules"
                )
            if point.initial:
                complete_opening = ScoreCount(
                    sets=ZERO if anchor.before.sets is not None else None
                )
                continuous = not interrupted and anchor.before == complete_opening
            elif position != anchored_position:
                recovering = True
                continuous = False
            position = anchored_position

        if position is None:
            if initial_score is not None:
                reason = "initial_service_order_unknown"
            else:
                reason = "awaiting_anchor" if interrupted else "initial_anchor_missing"
            states.append(
                ScoreState(point.clip_id, hold_reason=reason)
            )
            interrupted, continuous = True, False
            continue

        started = True
        state, position = _transition(
            match, position, point, anchored=use_anchor, restart=recovering
        )
        states.append(state)
        interrupted = position is None
        continuous &= not interrupted

    complete = (
        continuous and position is not None and match_over(match.rules, position.count)
    )
    return ScoreChain(tuple(states), complete)
