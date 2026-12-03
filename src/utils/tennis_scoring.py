"""Point, game, set and team service order for two fixed sides."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import gcd
from typing import Literal

from src.utils.tennis_rules import ScoringRules

Side = Literal["A", "B"]
CourtEnd = Literal[-1, 1]
CountPair = tuple[int, int]
GameKind = Literal["regular", "final_game", "set_tie_break", "match_tie_break"]
ZERO = (0, 0)


def require_side(value: object, name: str) -> Side:
    if value == "A":
        return "A"
    if value == "B":
        return "B"
    raise ValueError(f"{name} は A または B を指定してください。")


def other_side(side: Side) -> Side:
    return "B" if side == "A" else "A"


@dataclass(frozen=True, slots=True)
class ScoreCount:
    games: CountPair = ZERO
    points: CountPair = ZERO
    sets: CountPair | None = None

    def __post_init__(self) -> None:
        for name, pair in (
            ("games", self.games),
            ("points", self.points),
            ("sets", self.sets),
        ):
            if name == "sets" and pair is None:
                continue
            if (
                not isinstance(pair, tuple)
                or len(pair) != 2
                or any(type(value) is not int or value < 0 for value in pair)
            ):
                raise ValueError(f"{name} は A / B の非負整数を指定してください。")


@dataclass(frozen=True, slots=True)
class GameRule:
    kind: GameKind
    points_to_win: int
    margin: int

    @property
    def deuce_step(self) -> int:
        # Count pairs preserve the team serving turn across deuce. Individual
        # turns and changes of ends can require a separate point phase.
        return 1 if self.kind == "regular" else 2

    def canonical_points(self, points: CountPair) -> CountPair:
        excess = max(0, min(points) - (self.points_to_win - 1))
        removed = excess - excess % self.deuce_step
        return points[0] - removed, points[1] - removed

    def possible_phases(self, points: CountPair, period: int) -> tuple[int, ...]:
        base = sum(points)
        if self.margin == 1 or min(points) < self.points_to_win - 1:
            return (base % period,)
        step = 2 * self.deuce_step
        return tuple(
            (base + offset * step) % period
            for offset in range(period // gcd(step, period))
        )


def match_over(rules: ScoringRules, count: ScoreCount) -> bool:
    if rules.match_format == "game_match":
        return max(count.games) >= rules.games_to_win
    return (
        count.sets is not None
        and rules.sets_to_win is not None
        and max(count.sets) >= rules.sets_to_win
    )


def _set_format(rules: ScoringRules, count: ScoreCount) -> str | None:
    if rules.sets_to_win is not None and count.sets == (rules.sets_to_win - 1,) * 2:
        return rules.final_set
    return rules.standard_set


def game_rule(rules: ScoringRules, count: ScoreCount) -> GameRule:
    """Describe the current game of a playable score."""
    if rules.sport == "soft_tennis":
        if count.games == (rules.games_to_win - 1,) * 2:
            return GameRule("final_game", 7, 2)
    elif rules.match_tie_break_points is not None:
        return GameRule("match_tie_break", rules.match_tie_break_points, 2)
    else:
        set_format = _set_format(rules, count)
        if set_format in ("match_tie_break", "match_tie_break_7"):
            return GameRule(
                "match_tie_break", 10 if set_format == "match_tie_break" else 7, 2
            )
        if count.games == (rules.games_to_win,) * 2 and set_format != "advantage":
            return GameRule(
                "set_tie_break", 10 if set_format == "final_set_tie_break_10" else 7, 2
            )
    return GameRule("regular", 4, 1 if rules.point_scoring == "no_ad" else 2)


def _won(pair: CountPair, target: int, margin: int = 2) -> bool:
    return max(pair) >= target and abs(pair[0] - pair[1]) >= margin


def validate_before(rules: ScoringRules, count: ScoreCount) -> None:
    """Reject scores after a game or match has closed, and noncanonical point counts."""
    if (rules.match_format == "game_match") != (count.sets is None):
        raise ValueError("セット数はセットマッチでのみ A / B ともに指定してください。")
    if match_over(rules, count):
        raise ValueError("試合終了後のカウントです。")
    game = game_rule(rules, count)
    if game.kind == "match_tie_break" and count.games != ZERO:
        raise ValueError("マッチタイブレークのゲーム数は 0–0 を指定してください。")
    if count.sets is not None:
        if rules.sport == "soft_tennis":
            closed_set = max(count.games) >= rules.games_to_win
        else:
            closed_set = _won(count.games, rules.games_to_win) or (
                max(count.games) > rules.games_to_win
                and _set_format(rules, count) != "advantage"
            )
        if closed_set:
            raise ValueError("セット終了後のゲームカウントです。")
    if _won(count.points, game.points_to_win, game.margin):
        raise ValueError("ゲーム終了後のポイントカウントです。")
    if count.points != game.canonical_points(count.points):
        raise ValueError("デュース以降は正規化したポイントカウントを指定してください。")


def _increment(pair: CountPair, side: Side) -> CountPair:
    return (pair[0] + 1, pair[1]) if side == "A" else (pair[0], pair[1] + 1)


def advance_point(rules: ScoringRules, before: ScoreCount, winner: Side) -> ScoreCount:
    """Advance the score projection, including the terminal score."""
    validate_before(rules, before)
    winner = require_side(winner, "得点側")
    game = game_rule(rules, before)
    points = _increment(before.points, winner)
    if not _won(points, game.points_to_win, game.margin):
        return replace(before, points=game.canonical_points(points))
    games = _increment(before.games, winner)
    if before.sets is not None:
        closes_set = (
            max(games) >= rules.games_to_win
            if rules.sport == "soft_tennis"
            else game.kind != "regular" or _won(games, rules.games_to_win)
        )
        if closes_set:
            return ScoreCount(sets=_increment(before.sets, winner))
    return replace(before, games=games, points=ZERO)


def game_ended(before: ScoreCount, after: ScoreCount) -> bool:
    return (before.games, before.sets) != (after.games, after.sets)


def service_turn(rules: ScoringRules, count: ScoreCount, point_phase: int) -> int:
    """Zero-based service turn from the first game of the set or game match."""
    games = sum(count.games)
    if game_rule(rules, count).kind == "regular":
        return games
    first_block = rules.profile.opening_break_service_points
    return games + (point_phase + 2 - first_block) // 2


def server_at(rules: ScoringRules, before: ScoreCount, first_server: Side) -> Side:
    """Team serving this point from the opening service of its set or game match.

    The inverse uses the same expression with the observed team as input.
    """
    validate_before(rules, before)
    require_side(first_server, "最初のサーブ側")
    return (
        other_side(first_server)
        if service_turn(rules, before, sum(before.points)) % 2
        else first_server
    )


def end_changes_after_point(
    rules: ScoringRules, before: ScoreCount, after: ScoreCount, point_phase: int
) -> bool:
    """Report a change at a game boundary or inside a continuing break."""
    if game_ended(before, after):
        return (sum(before.games) + 1) % 2 == 1
    return game_rule(rules, before).kind != "regular" and rules.ends.after_break_point(
        point_phase + 1
    )


class UnverifiedRule(ValueError):
    """Scoring is known but the next competitive state needs a verified rule."""


@dataclass(frozen=True, slots=True)
class ScorePosition:
    count: ScoreCount
    first_server: Side  # opening team of the set or game match

    def server(self, rules: ScoringRules) -> Side:
        return server_at(rules, self.count, self.first_server)

    @classmethod
    def anchored(
        cls, rules: ScoringRules, count: ScoreCount, opening_team: Side, server: Side
    ) -> ScorePosition:
        first = (
            opening_team
            if count.sets in (None, ZERO)
            else server_at(rules, count, server)
        )
        return cls(count, first)

    def advance(self, rules: ScoringRules, winner: Side) -> ScorePosition:
        after = advance_point(rules, self.count, winner)
        if after.sets == self.count.sets:
            return ScorePosition(after, self.first_server)
        if rules.sport == "soft_tennis" and not match_over(rules, after):
            raise UnverifiedRule(
                "JSTA long match: service and ends between sets are unverified"
            )
        next_team = (
            other_side(self.first_server)
            if sum(self.count.games) % 2 == 0
            else self.first_server
        )
        return ScorePosition(after, next_team)


def format_points(rules: ScoringRules, count: ScoreCount) -> str:
    if match_over(rules, count):
        return "試合終了"
    validate_before(rules, count)
    a, b = count.points
    game = game_rule(rules, count)
    hard_game = rules.sport == "tennis" and game.kind == "regular"
    if rules.sport == "tennis" and not hard_game:
        return f"{a}–{b}"
    if min(a, b) >= game.points_to_win - 1 and game.margin == 2:
        if a == b:
            return "デュース"
        side = "A" if a > b else "B"
        return f"AD {side}" if hard_game else f"アドバンテージ {side}"
    if hard_game:
        labels = ("0", "15", "30", "40")
        return f"{labels[a]}–{labels[b]}"
    return f"{a}–{b}"
