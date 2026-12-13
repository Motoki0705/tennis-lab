"""Present the saved analytics player-position rows under the match API."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from src.tennis_scene.analytics.metrics import REVIEWED_SEQUENCE
from src.tennis_scene.analytics.positioning import position_coverage
from src.tennis_scene.analytics.positioning_contract import POSITION_TABLE
from src.tennis_scene.analytics.statistics_attribution import Row, Tables
from src.tennis_web.backend.player_names import display_name
from src.tennis_web.backend.schemas import (
    EstimationSource,
    PlayerPosition,
    PositionCoverage,
    PositionPage,
    PositionQuery,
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


def _project(row: Row, clip: Row, names: Mapping[str, str]) -> PlayerPosition:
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
            _project(row, clips[row["clip_id"]], names)
            for row in selected[query.offset : query.offset + query.limit]
        ],
        coverage=PositionCoverage.model_validate(position_coverage(rows)),
        total=len(selected),
        offset=query.offset,
        limit=query.limit,
    )
