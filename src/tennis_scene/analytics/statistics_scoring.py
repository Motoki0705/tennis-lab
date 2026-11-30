"""Game and opportunity populations from supported score ledgers."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace

from src.tennis_scene.analytics.point_outcome.auto_score import available_score
from src.tennis_scene.analytics.point_outcome.scoring import game_ended
from src.tennis_scene.analytics.statistics_attribution import Row, only_known
from src.tennis_scene.analytics.statistics_inputs import CanonicalPoint
from src.tennis_scene.clip_studio.project import count_from_dict
from src.utils.tennis_scoring import (
    ZERO,
    ScoreCount,
    ScoringRules,
    Side,
    SoftTennisRules,
    TennisRules,
    _point_target,
    advance_point,
    match_over,
    other_side,
)

GameKey = tuple[tuple[int, int] | None, tuple[int, int]]
SCORE_RECONSTRUCTION_UNAVAILABLE = "score_reconstruction_unavailable"


@dataclass(frozen=True)
class ScoreOpportunity:
    game_point: tuple[Side, ...]
    match_point: tuple[Side, ...]
    break_point: Side | None
    regular_game: bool
    point_ids: tuple[int, ...]
    reconstructed: bool


@dataclass(frozen=True)
class Game:
    point_ids: tuple[int, ...]
    server: Side | None
    winner: Side | None
    regular: bool
    reason: str | None
    reconstructed: bool = False

    @property
    def id(self) -> int | None:
        return self.point_ids[-1] if self.point_ids else None


def score_rules(match: Row) -> ScoringRules | None:
    raw = match["rules_json"]
    try:
        if raw.get("type") == "soft_tennis" == match["sport_type"]:
            return SoftTennisRules(raw["match_games"])
        if raw.get("type") == "tennis" == match["sport_type"]:
            return TennisRules(raw["best_of"], raw["no_ad"], raw["final_set"])
    except (KeyError, TypeError, ValueError):
        return None
    return None


def _counts(
    point: CanonicalPoint, rules: ScoringRules
) -> tuple[ScoreCount, ScoreCount] | None:
    if point.reason or point.winner is None:
        return None
    transitions = []
    for view in point.local:
        if not available_score(view.row):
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
    point_ids: tuple[int, ...] = (), *, reconstructed: bool = True,
) -> ScoreOpportunity:
    game_points: list[Side] = []
    match_points: list[Side] = []
    for side in ("A", "B"):
        after = advance_point(rules, before, side)
        if game_ended(before, after):
            game_points.append(side)
        if match_over(rules, after):
            match_points.append(side)
    regular = _point_target(rules, before) == 4
    receiver = other_side(server) if server is not None else None
    return ScoreOpportunity(
        tuple(game_points), tuple(match_points),
        receiver if regular and receiver in game_points else None,
        regular, point_ids, reconstructed,
    )


def score_populations(
    points: tuple[CanonicalPoint, ...], match: Row
) -> tuple[list[Game], dict[int, ScoreOpportunity]]:
    rules = score_rules(match)
    if rules is None:
        return [Game((), None, None, True, "scoring_rules_unavailable")], {}
    groups: dict[GameKey, list[tuple[int, CanonicalPoint, ScoreCount, ScoreCount]]] = (
        defaultdict(list)
    )
    missing_score = legacy_inferred = False
    stop_reason: str | None = None
    for index, point in enumerate(points):
        if point.reason == "score_not_point":
            continue
        transition = _counts(point, rules)
        if transition is None:
            if point.score_hold_reason is not None:
                stop_reason = stop_reason or point.score_hold_reason
            elif point.inferred:
                legacy_inferred = True
            else:
                missing_score = True
            continue
        before, after = transition
        groups[before.sets, before.games].append((index, point, before, after))

    games = []
    opportunities = {}
    open_auto_game = False
    for group in groups.values():
        point_ids = tuple(point.id for _, point, _, _ in group if point.id is not None)
        regular = _point_target(rules, group[0][2]) == 4
        opening, closing = group[0][2], group[-1]
        reconstructed = all(point.inferred for _, point, _, _ in group)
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
        open_auto_game = reconstructed and regular and not closed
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
                reconstructed,
            )
        )
        # A restored before/after pair defines a played opportunity even if
        # the movie ends or reconstruction stops before the game closes.
        if not (complete or reconstructed):
            continue
        for _, point, before, _ in group:
            assert point.id is not None
            opportunities[point.id] = opportunities_at(
                rules, before, point.server if server is not None else None,
                (point.id,) if reconstructed else point_ids,
                reconstructed=reconstructed,
            )
    if stop_reason is not None:
        if open_auto_game:
            games[-1] = replace(games[-1], reason=stop_reason)
        else:
            games.append(Game((), None, None, True, stop_reason))
    if legacy_inferred:
        games.append(Game((), None, None, True, SCORE_RECONSTRUCTION_UNAVAILABLE))
    if missing_score:
        games.append(Game((), None, None, True, "score_ledger_gap"))
    return games, opportunities
