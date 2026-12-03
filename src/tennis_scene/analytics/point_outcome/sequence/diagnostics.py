"""Measure where a later constraint could resolve an earlier point."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from itertools import pairwise
from typing import TYPE_CHECKING, Any, TypedDict

from src.tennis_scene.analytics.point_outcome.scoring import (
    side_for_team,
    team_for_side,
)
from src.utils.tennis_match import MatchSetup, PointWon, point_context, transition
from src.utils.tennis_scoring import Side, match_over

if TYPE_CHECKING:
    from src.tennis_scene.analytics.point_outcome.sequence.evaluation import (
        EvaluatedPoint,
    )

_WINNERS: tuple[Side, ...] = ("A", "B")


class DiagnosticRow(TypedDict):
    clip_id: str
    split: str
    next_clip_id: str
    local_affected: bool
    score_affected: bool
    local_wrong: bool
    score_wrong: bool
    score_holds: list[str]
    signals: dict[str, str]


def _classify(candidates: set[Side] | None, truth: Side) -> str:
    if candidates is None:
        return "observation_missing"
    if truth not in candidates:
        return "excludes_truth"
    if candidates == {truth}:
        return "resolves_truth"
    return "unchanged"


def _next_constraints(
    setup: MatchSetup, row: EvaluatedPoint, following: EvaluatedPoint
) -> dict[str, set[Side] | None]:
    ref = row.reference
    point = following.point
    serve = point.serves[0] if point is not None and point.serves else None
    team, a_end = None, None
    if (
        serve is not None
        and ref.reference_opening_a_end is not None
        and serve.opening_pair_end is not None
    ):
        team = team_for_side(serve.opening_pair_end, ref.reference_opening_a_end)
        if serve.end is not None:
            a_end = side_for_team(team, serve.end)
    candidates: dict[str, set[Side] | None] = {
        "next_serving_team": None if team is None else set(),
        "next_court_end": None if a_end is None else set(),
        "next_game_boundary_reference": None if ref.game_ended is None else set(),
    }
    for winner in _WINNERS:
        for state in ref.diagnostic_states:
            result = transition(setup, state, PointWon(winner))
            game = candidates["next_game_boundary_reference"]
            if game is not None and result.game_ended == ref.game_ended:
                game.add(winner)
            for after in result.states:
                if match_over(setup.rules, after.count):
                    continue
                context = point_context(setup, after)
                service = candidates["next_serving_team"]
                if service is not None and context.server.team == team:
                    service.add(winner)
                end = candidates["next_court_end"]
                if end is not None and after.team_a_end == a_end:
                    end.add(winner)
    return candidates


def later_observation_diagnostics(
    setup: MatchSetup, rows: Sequence[EvaluatedPoint]
) -> dict[str, Any]:
    """Probe both winner hypotheses from the reference state at an affected point.

    This is a one-step diagnostic on completed inference. The next serving team
    and end come from the observation stream; game completion comes from the
    held-out ledger. The probe does not change any baseline prediction.
    """
    records: list[DiagnosticRow] = []
    for row, following in pairwise(rows):
        ref = row.reference
        if ref.winner is None or not ref.diagnostic_states:
            continue
        local = row.facts["winner_side"]
        score = row.facts["scored_transition"]
        # Include unanswered local outcomes, false decisions, and absent,
        # ambiguous or incorrect scored transitions after the score stop.
        local_affected = len(local.candidates) != 1 or local.incorrect
        score_affected = len(score.candidates) != 1 or score.incorrect
        if not (local_affected or score_affected):
            continue
        signals = _next_constraints(setup, row, following)
        records.append(
            {
                "clip_id": ref.clip_id,
                "split": ref.split,
                "next_clip_id": following.reference.clip_id,
                "local_affected": local_affected,
                "score_affected": score_affected,
                "local_wrong": local.incorrect,
                "score_wrong": score.incorrect,
                "score_holds": [
                    step.hold_reason
                    for step in row.prediction.steps
                    if step.hold_reason
                ],
                "signals": {
                    key: _classify(alternatives, ref.winner)
                    for key, alternatives in signals.items()
                },
            }
        )

    groups = {}
    for split in ("overall", "train", "val", "test"):
        subset = [
            record
            for record in records
            if split == "overall" or record["split"] == split
        ]
        counts = Counter(
            (signal, effect)
            for record in subset
            for signal, effect in record["signals"].items()
        )
        groups[split] = {
            "affected_with_next_clip": len(subset),
            "local_affected": sum(record["local_affected"] for record in subset),
            "score_affected": sum(record["score_affected"] for record in subset),
            "resolves_by_any_signal": sum(
                "resolves_truth" in record["signals"].values() for record in subset
            ),
            "by_signal": {
                signal: {
                    effect: count
                    for (name, effect), count in counts.items()
                    if name == signal
                }
                for signal in sorted({signal for signal, _ in counts})
            },
        }
    return {"groups": groups, "rows": records}
