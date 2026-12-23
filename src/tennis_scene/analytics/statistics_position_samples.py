"""Populations and cells of player positions before a point ends."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import get_args

from src.tennis_scene.analytics.metrics import METRIC_DEFINITIONS
from src.tennis_scene.analytics.positioning_contract import (
    POSITION_METRIC,
    PositionOutcome,
    PositionPhase,
    PositionZone,
)
from src.tennis_scene.analytics.statistics_attribution import Row, group_rows
from src.tennis_scene.analytics.statistics_cells import Cell, evaluate_cell
from src.tennis_scene.analytics.statistics_estimates import EstimatedInput
from src.tennis_scene.analytics.statistics_inputs import estimated_position
from src.tennis_scene.analytics.statistics_samples import (
    Sample,
    Subject,
    resolved_unit,
    unknown_unit,
)
from src.utils.tennis_scoring import Side, other_side


def _position_sample(row: Row, zone: PositionZone) -> Sample:
    sample = (
        unknown_unit(row["id"], row["zone_missing_reason"])
        if row["zone"] is None else resolved_unit(row["id"], row["zone"] == zone)
    )
    return sample.with_estimates(*row.get("position_estimates", ()))


def _position_samples(
    moments: Iterable[list[Row]], side: Side, winner: Side, zone: PositionZone,
) -> Iterable[Sample]:
    for moment in moments:
        if moment[0]["winner_side"] != winner:
            continue
        players = [row for row in moment if row["side"] == side]
        if len(players) > 2:
            raise ValueError("Positioning moment has more than two players on one side")
        for row in players:
            yield _position_sample(row, zone)
        for _ in range(2 - len(players)):
            yield unknown_unit(None, "player_side_unresolved")


def _player_position_samples(
    moments: Iterable[list[Row]], player: str, outcome: PositionOutcome, zone: PositionZone,
) -> Iterable[Sample]:
    for moment in moments:
        winner = moment[0]["winner_side"]
        if winner is None:
            continue
        side = winner if outcome == "won" else other_side(winner)
        side_has_room = sum(row["side"] == side for row in moment) < 2
        possible_slots = [row for row in moment if row["side"] == side or (row["side"] is None and side_has_room)]
        selected = next((row for row in moment if row["player_id"] == player), None)
        if selected is None:
            if any(row["player_id"] is None for row in possible_slots):
                yield unknown_unit(None, "position_player_unresolved")
        elif selected["outcome"] is None and selected in possible_slots:
            yield unknown_unit(selected["id"], selected["outcome_missing_reason"])
        elif selected["outcome"] == outcome:
            yield _position_sample(selected, zone)


def _inactive_position_inputs(
    row: Row, inactive_contacts: Mapping[tuple[int, str], EstimatedInput],
) -> list[EstimatedInput]:
    """A reviewed end depends on both its annotation and the deciding shot."""
    end = (row.get("estimation_support") or {}).get("point_end")
    source = end if end is not None else row["evidence_json"]
    return [
        inactive_contacts[row["clip_id"], event_id]
        for event_id in (source["source_event_id"], source.get("deciding_source_event_id"))
        if event_id is not None and (row["clip_id"], event_id) in inactive_contacts
    ]


def position_population(
    rows: list[Row], players: tuple[str, ...], *, best: bool,
    inactive_contacts: Mapping[tuple[int, str], EstimatedInput] | None,
) -> tuple[list[list[Row]], dict[Side, list[EstimatedInput]], dict[str, list[EstimatedInput]]]:
    """Decide which moments contribute before projecting outcomes and zones."""
    grouped: dict[tuple[int, int | None, int | None], list[Row]] = defaultdict(list)
    for row in rows:
        grouped[row["clip_id"], row["point_id"], row["event_id"]].append(row)

    moments: list[list[Row]] = []
    by_winner: dict[Side, list[EstimatedInput]] = defaultdict(list)
    memberships: dict[str, list[EstimatedInput]] = defaultdict(list)
    for moment in grouped.values():
        if len(moment) != 4 or len({row["winner_side"] for row in moment}) != 1:
            raise ValueError("Positioning requires four rows with the same winner per moment")
        first = moment[0]
        winner = first["winner_side"]
        if best and winner is not None and inactive_contacts:
            outside = _inactive_position_inputs(first, inactive_contacts)
            if outside:
                by_winner[winner].extend(outside)
                roster = {row["player_id"] for row in moment}
                for player in players:
                    if first["phase"] == "point_end" or None in roster or player in roster:
                        memberships[player].extend(outside)
                if first["phase"] == "point_end":
                    # A confirmed point still has two candidate slots per side.
                    # No player can be identified from the inactive observation.
                    moments.append([{**row, "side": None, "player_id": None, "outcome": None} for row in moment])
                continue

        if best and winner is not None:
            moment = [estimated_position(row) for row in moment]
            # An estimated end determines the entire roster, including players
            # absent from this point and both possible outcomes.
            if end := moment[0].get("end_estimate"):
                by_winner[winner].append(end)
                for player in players:
                    memberships[player].append(end)
            for row in moment:
                if row["player_id"] is not None:
                    memberships[row["player_id"]].extend(row.get("membership_estimates", ()))
        known = [row["player_id"] for row in moment if row["player_id"] is not None]
        if len(known) != len(set(known)):
            raise ValueError("A player has multiple positions in one moment")
        moments.append(moment)
    return moments, by_winner, memberships


def position_cells(
    rows: list[Row], scope: Row, players: tuple[str, ...],
    *, inactive_contacts: Mapping[tuple[int, str], EstimatedInput] | None = None,
) -> Iterable[Cell]:
    definition = METRIC_DEFINITIONS[POSITION_METRIC]
    best = scope.get("input_policy", {}).get("best_estimate", False)
    by_phase = group_rows(rows, "phase")
    for phase in get_args(PositionPhase):
        moments, by_winner, memberships = position_population(
            by_phase.get(phase, []), players, best=best, inactive_contacts=inactive_contacts,
        )
        for side in get_args(Side):
            for outcome in get_args(PositionOutcome):
                winner = side if outcome == "won" else other_side(side)
                for zone in get_args(PositionZone):
                    yield evaluate_cell(
                        definition,
                        Subject("team", side),
                        _position_samples(moments, side, winner, zone),
                        {**scope, "phase": phase, "outcome": outcome, "zone": zone},
                        reference=True,
                        population_estimates=by_winner[winner],
                    )
        for player in players:
            for outcome in get_args(PositionOutcome):
                for zone in get_args(PositionZone):
                    yield evaluate_cell(
                        definition,
                        Subject("player", player),
                        _player_position_samples(moments, player, outcome, zone),
                        {**scope, "phase": phase, "outcome": outcome, "zone": zone},
                        reference=True,
                        population_estimates=memberships[player],
                    )
