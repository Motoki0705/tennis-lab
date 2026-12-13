"""Resolve missing causes without changing the winner on the selected sequence path."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import replace
from typing import cast

from src.tennis_scene.analytics.facts.sequence_path import SelectedPoint
from src.tennis_scene.analytics.metrics import (
    MATCH_SEQUENCE_SOURCE,
    TERMINAL_CAUSES_BY_SOURCE,
    TerminalCause,
)
from src.tennis_scene.analytics.statistics_confirmation import ConfirmationRoute
from src.tennis_scene.analytics.statistics_estimates import (
    EstimatedInput,
    contact_estimates,
)
from src.tennis_scene.analytics.statistics_outcomes import (
    OUT_CAUSES,
    PointFacts,
    ShotFacts,
)
from src.tennis_scene.analytics.statistics_play import PlayGeometry

_REASON = "point_or_value_unobserved"


def _bind_cause(
    point: PointFacts, item: EstimatedInput, *, support: tuple[EstimatedInput, ...] = (),
    last: ShotFacts | None = None,
) -> PointFacts:
    return replace(
        point, cause=item.value, cause_source=MATCH_SEQUENCE_SOURCE,
        cause_route=ConfirmationRoute.RULE_TERMINAL, cause_unknown_reason=None,
        row={**point.row, "terminal_cause": item.value, "terminal_cause_source": MATCH_SEQUENCE_SOURCE},
        terminal_event_ids=(last.id,) if last is not None else point.terminal_event_ids,
        terminal_shot_id=last.id if last is not None else point.terminal_shot_id,
        terminal_reason=None if last is not None else point.terminal_reason,
        play_inputs={**point.play_inputs, "terminal_cause": (*support, item)},
    )


def _hypothesis(
    point: PointFacts, pick: SelectedPoint, winner_side: int | None,
) -> tuple[EstimatedInput | None, tuple[EstimatedInput, ...]]:
    if winner_side not in (-1, 1):
        return None, ()
    outcome = pick.option["evidence"].get("local_outcome") or {}
    hypotheses = (outcome.get("decision") or {}).get("hypotheses", ())
    inactive = point.clip.get("omitted_events", {})
    skipped: list[EstimatedInput] = []
    for index, row in sorted(enumerate(hypotheses), key=lambda pair: -pair[1]["weight"]):
        if (row["winner_side"] != winner_side
                or row["terminal_cause"] not in TERMINAL_CAUSES_BY_SOURCE[MATCH_SEQUENCE_SOURCE]):
            continue
        excluded = [
            inactive[source] for observation in row.get("observations", ())
            if (source := observation.partition(":")[2]) in inactive
        ]
        if excluded:
            skipped.extend(excluded)
            continue
        return EstimatedInput(
            "match_sequence_options", pick.option["id"],
            f"evidence/local_outcome/decision/hypotheses/{index}/terminal_cause",
            _REASON, "winner_consistent_local_hypothesis", row["terminal_cause"],
        ), tuple(skipped)
    return None, tuple(skipped)


def _from_contact(
    point: PointFacts, last: ShotFacts, winner_side: int | None, geometry: PlayGeometry,
    skipped: tuple[EstimatedInput, ...],
) -> PointFacts:
    side = last.event["court_side"]
    support = (*skipped, *contact_estimates(last.event))
    if side in (-1, 1) and winner_side in (-1, 1):
        winning_shot = side == winner_side
    elif last.attribution.team is not None and point.winner is not None:
        winning_shot = last.attribution.team == point.winner
        support = (*support, *last.attribution.team_estimates)
    else:
        return point
    cause: TerminalCause = "unreturned"
    if not winning_shot:
        call = geometry.line(last)
        support = (*support, *geometry.support(last, "landing"), *geometry.support(last, "line"))
        if call is not None and call.result in OUT_CAUSES:
            cause = cast(TerminalCause, call.result)
        elif geometry.rows.get(last.id, {}).get("landing_missing_reason") == "net_stopped":
            cause = "net_error"
        else:
            cause = "other"
    estimate = EstimatedInput(
        "ball_events", last.id, "terminal_cause", _REASON, "winner_and_last_contact", cause,
    )
    return _bind_cause(point, estimate, support=support, last=last)


def estimate_endings(
    points: Iterable[PointFacts], selected: dict[int, SelectedPoint], geometry: PlayGeometry,
) -> dict[int, PointFacts]:
    """Use match frequencies only after resolving all points with local evidence."""
    result: dict[int, PointFacts] = {}
    counts: dict[bool, Counter[TerminalCause]] = defaultdict(Counter)
    pending = []
    for point in points:
        result[point.id] = point
        pick = selected.get(point.id)
        if pick is None:
            continue
        if point.cause is None and point.double_fault is True:
            point = _bind_cause(point, EstimatedInput(
                "points", point.id, "terminal_cause", _REASON, "second_serve_fault", "double_fault",
            ), support=point.play_inputs.get("double_fault", ()))
            result[point.id] = point
        if point.winner is None:
            continue
        if point.cause is None:
            winner_side = pick.transition["facts"].get("winner_side")
            hypothesis, skipped = _hypothesis(point, pick, winner_side)
            last = next((
                shot for shot in reversed(point.shots) if shot.excluded is None and shot.context_hold is None
            ), None)
            if hypothesis is not None:
                point = _bind_cause(point, hypothesis, support=skipped)
            elif last is not None:
                point = _from_contact(point, last, winner_side, geometry, skipped)
            elif point.server is not None:
                pending.append((point, skipped))
            result[point.id] = point
        if point.cause is not None and point.server is not None:
            counts[point.server == point.winner][point.cause] += 1
    for point, skipped in pending:
        group = counts[point.server == point.winner]
        if group:
            # Counter preserves match order on ties. Never count an imputation
            # as a new vote for subsequent empty points.
            cause = group.most_common(1)[0][0]
            result[point.id] = _bind_cause(point, EstimatedInput(
                "points", point.id, "terminal_cause", _REASON, "match_mode_by_server_win", cause,
            ), support=skipped)
    return result
