"""Present the saved analytics player-position rows under the match API."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from src.tennis_scene.analytics.metrics import REVIEWED_SEQUENCE
from src.tennis_scene.analytics.positioning import position_coverage
from src.tennis_scene.analytics.positioning_contract import POSITION_TABLE
from src.tennis_scene.analytics.statistics_attribution import Row, Tables, group_rows
from src.tennis_scene.analytics.statistics_inputs import StatisticsInput
from src.tennis_scene.analytics.statistics_position_samples import position_population
from src.tennis_web.backend.player_names import display_name
from src.tennis_web.backend.schemas import (
    EstimationSource,
    PlayerPosition,
    PositionCoverage,
    PositionPage,
    PositionQuery,
    PositionZonePopulation,
    ZonePopulation,
)


def _point_id(row: Row) -> str:
    return (
        f"p-{row['point_id']}"
        if row["point_id"] is not None
        else f"held-clip-{row['clip_id']}"
    )


def _selected(rows: Iterable[Row], query: PositionQuery) -> list[Row]:
    filters = query.model_dump(
        include={"phase", "outcome", "side", "player_id"}, exclude_none=True
    )
    return [
        row
        for row in rows
        if all(row[key] == value for key, value in filters.items())
        and (query.point_id is None or _point_id(row) == query.point_id)
    ]


def zone_populations(
    rows: list[Row], data: StatisticsInput,
) -> dict[int, ZonePopulation]:
    """Use analytics' whole moments before filtering or paging the observed positions."""
    changes: dict[int, ZonePopulation] = {}
    for phase in group_rows(rows, "phase").values():
        moments, _, _ = position_population(
            phase, data.players, best=data.best_estimate, inactive_contacts=data.inactive_contacts,
        )
        selected = {slot["id"]: slot for moment in moments for slot in moment}
        for row in phase:
            slot = selected.get(row["id"])
            if slot is None:
                changes[row["id"]] = "outside_play"
            elif any(slot[key] != row[key] for key in PositionZonePopulation.model_fields):
                changes[row["id"]] = PositionZonePopulation.model_validate(
                    {key: slot[key] for key in PositionZonePopulation.model_fields}
                )
    return changes


def _project(
    row: Row, clip: Row, names: Mapping[str, str], population: ZonePopulation | None,
) -> PlayerPosition:
    evidence = row["evidence_json"]
    projected: PlayerPosition = PlayerPosition.model_validate(
        {
            **{
                key: row[key]
                for key in (
                    "phase",
                    "frame",
                    "slot",
                    "local_track_id",
                    "player_id",
                    "side",
                    "winner_side",
                    "outcome",
                    "outcome_missing_reason",
                    "missing_reason",
                    "zone",
                    "zone_missing_reason",
                    "input_sha256",
                )
            },
            "id": str(row["id"]),
            "zone_population": population,
            "display_name": display_name(names, row["player_id"]),
            "point_id": _point_id(row),
            "shot_id": f"s-{row['event_id']}"
            if row["phase"] != "point_end" and row["event_id"] is not None
            else None,
            "clip_id": clip["clip_id"],
            "time_sec": row["frame"] / clip["fps"]
            if row["frame"] is not None
            else None,
            "position": {"x": row["x"], "y": row["y"]}
            if row["x"] is not None
            else None,
            "quality": row["quality_json"],
            "input": evidence["input"],
            "evidence": {
                key: value for key, value in evidence.items() if key != "input"
            },
        }
    )
    return projected


def position_page(
    tables: Tables, mode: str, query: PositionQuery, *, generation: str,
    source: EstimationSource, names: Mapping[str, str],
    populations: Mapping[int, ZonePopulation],
) -> PositionPage:
    rows = tables.get(POSITION_TABLE, [])
    selected = _selected(rows, query)
    clips = {row["id"]: row for row in tables["clips"]}
    return PositionPage(
        source=source,
        generation=generation,
        unavailable_reason=(
            "reviewed_sequence_required"
            if mode != REVIEWED_SEQUENCE
            else "positioning_requires_extraction"
            if not rows
            else None
        ),
        positions=[
            _project(row, clips[row["clip_id"]], names, populations.get(row["id"]))
            for row in selected[query.offset : query.offset + query.limit]
        ],
        coverage=PositionCoverage.model_validate(position_coverage(rows)),
        total=len(selected),
        offset=query.offset,
        limit=query.limit,
    )
