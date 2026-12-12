"""Game and opportunity populations from supported score ledgers."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from src.tennis_scene.analytics.input_policy import match_scoring_rules
from src.tennis_scene.analytics.statistics_attribution import Row, only_known
from src.tennis_scene.analytics.statistics_estimates import EstimatedInput
from src.tennis_scene.analytics.statistics_inputs import CanonicalPoint
from src.tennis_scene.human_annotation.project import count_from_dict
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import (
    ZERO,
    ScoreCount,
    Side,
    advance_point,
    game_ended,
    game_rule,
    match_over,
    other_side,
)

GameKey = tuple[tuple[int, int] | None, tuple[int, int]]
GAME_SERVER_PLAYER_UNRESOLVED = "game_server_player_unresolved"
SERVER_PLAYER_UNKNOWN = "server_player_unknown"


def single_server_player(players: Iterable[str | None]) -> str | None:
    """Every applicable point or transition must identify the same server."""
    candidates = set(players)
    return next(iter(candidates)) if len(candidates) == 1 else None


def opening_server(point: CanonicalPoint) -> tuple[str | None, tuple[EstimatedInput, ...]]:
    player, _ = point.server_identity
    if player is None or point.id is None:
        return None, ()
    return player, (
        *point.identity_inputs("server_estimates"),
        EstimatedInput("points", point.id, "game_server_player", GAME_SERVER_PLAYER_UNRESOLVED,
                       "first_point_server", player),
    )


@dataclass(frozen=True)
class ScoreOpportunity:
    game_point: tuple[Side, ...]
    match_point: tuple[Side, ...]
    break_point: Side | None
    regular_game: bool
    point_ids: tuple[int, ...]


@dataclass(frozen=True)
class Game:
    point_ids: tuple[int, ...]
    server: Side | None
    winner: Side | None
    regular: bool
    reason: str | None

    @property
    def id(self) -> int | None:
        return self.point_ids[-1] if self.point_ids else None


def _counts(
    point: CanonicalPoint, rules: ScoringRules
) -> tuple[ScoreCount, ScoreCount] | None:
    if point.reason or point.winner is None:
        return None
    transitions = []
    for view in point.local:
        if view.row["score_status"] != "confirmed" and not view.row.get("ledger_score_admitted"):
            continue
        raw_before, raw_after = (
            view.row["score_before_json"],
            view.row["score_after_json"],
        )
        if raw_before is None or raw_after is None:
            continue
        try:
            before, after = count_from_dict(raw_before), count_from_dict(raw_after)
            if advance_point(rules, before, point.winner) != after:
                return None
        except ValueError:
            return None
        transitions.append((before, after))
    agreed: tuple[ScoreCount, ScoreCount] | None = only_known(transitions)
    return agreed


def opportunities_at(
    rules: ScoringRules, before: ScoreCount, server: Side | None,
    point_ids: tuple[int, ...] = (),
) -> ScoreOpportunity:
    game_points: list[Side] = []
    match_points: list[Side] = []
    for side in ("A", "B"):
        after = advance_point(rules, before, side)
        if game_ended(before, after):
            game_points.append(side)
        if match_over(rules, after):
            match_points.append(side)
    regular = game_rule(rules, before).kind == "regular"
    receiver = other_side(server) if server is not None else None
    return ScoreOpportunity(
        tuple(game_points), tuple(match_points),
        receiver if regular and receiver in game_points else None,
        regular, point_ids,
    )


def score_populations(
    points: tuple[CanonicalPoint, ...], match: Row
) -> tuple[list[Game], dict[int, ScoreOpportunity]]:
    """Group confirmed score transitions into games and played opportunities."""
    rules = match_scoring_rules(match)
    if rules is None:
        return [Game((), None, None, True, "scoring_rules_unavailable")], {}
    groups: dict[GameKey, list[tuple[int, CanonicalPoint, ScoreCount, ScoreCount]]] = (
        defaultdict(list)
    )
    missing_score = False
    for index, point in enumerate(points):
        if point.reason == "score_not_point":
            continue
        transition = _counts(point, rules)
        if transition is None:
            missing_score = True
            continue
        before, after = transition
        groups[before.sets, before.games].append((index, point, before, after))

    games = []
    opportunities = {}
    for group in groups.values():
        point_ids = tuple(point.id for _, point, _, _ in group if point.id is not None)
        regular = game_rule(rules, group[0][2]).kind == "regular"
        opening, closing = group[0][2], group[-1]
        closed = game_ended(closing[2], closing[3])
        complete = (
            opening.points == ZERO
            and closed
            and all(
                left[3] == right[2]
                and all(
                    point.reason == "score_not_point"
                    for point in points[left[0] + 1 : right[0]]
                )
                for left, right in zip(group, group[1:], strict=False)
            )
        )
        server = only_known(point.server for _, point, _, _ in group)
        if regular and (
            server is None or any(point.server != server for _, point, _, _ in group)
        ):
            server = None
        games.append(
            Game(
                point_ids,
                server,
                closing[1].winner if complete else None,
                regular,
                None if complete else "game_boundaries_unresolved",
            )
        )
        if not complete:
            continue
        for _, point, before, _ in group:
            assert point.id is not None
            opportunities[point.id] = opportunities_at(
                rules, before, point.server if server is not None else None,
                point_ids,
            )
    if missing_score:
        games.append(Game((), None, None, True, "score_ledger_gap"))
    return games, opportunities
