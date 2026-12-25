"""Check the saved positions and the API pages of a reconstructed match."""

from collections import Counter
from collections.abc import Mapping

from fastapi.testclient import TestClient
from pydantic.alias_generators import to_camel
from sqlalchemy import Connection, select

from src.tennis_scene.analytics.db.models import Clip, PlayerPositionSample
from src.tennis_scene.analytics.positioning import position_coverage
from src.tennis_scene.analytics.positioning_contract import COORDINATE_SYSTEM
from src.tennis_scene.analytics.statistics_attribution import Row, group_rows
from src.tennis_scene.analytics.statistics_inputs import StatisticsInput
from src.tennis_scene.analytics.statistics_position_samples import position_population
from src.tennis_web.backend.schemas import EstimationMode

_POSITION_FIELDS = (
    "phase", "frame", "slot", "local_track_id", "player_id", "side", "winner_side",
    "outcome", "outcome_missing_reason", "missing_reason", "zone", "zone_missing_reason",
    "input_sha256",
)


def stored_positions(
    connection: Connection, *, owner_team_id: int, match_id: int, input_sha256: str,
    data: StatisticsInput,
) -> list[Row]:
    table = PlayerPositionSample.__table__
    rows = [
        dict(row) for row in connection.execute(
            select(table, Clip.clip_id.label("clip_key"), Clip.fps)
            .join(Clip, Clip.id == table.c.clip_id)
            .where(
                table.c.owner_team_id == owner_team_id,
                table.c.match_context_id == match_id,
                table.c.input_sha256 == input_sha256,
            )
            .order_by(table.c.id)
        ).mappings()
    ]
    if data.best_estimate:
        fields = ("player_id", "side", "outcome", "outcome_missing_reason", "zone", "zone_missing_reason")
        for phase in group_rows(rows, "phase").values():
            moments, _, _ = position_population(
                phase, data.players, best=True, inactive_contacts=data.inactive_contacts,
            )
            slots = {slot["id"]: slot for moment in moments for slot in moment}
            for row in phase:
                if row["id"] not in slots:
                    row["zonePopulation"] = "outside_play"
                elif any(slots[row["id"]][key] != row[key] for key in fields):
                    row["zonePopulation"] = {to_camel(key): slots[row["id"]][key] for key in fields}
    return rows


def _expected_position(row: Row, names: Mapping[str, str]) -> Row:
    evidence = row["evidence_json"]
    return {
        **{to_camel(key): row[key] for key in _POSITION_FIELDS},
        **({"zonePopulation": row["zonePopulation"]} if "zonePopulation" in row else {}),
        "displayName": names.get(row["player_id"], row["player_id"]),
        "id": str(row["id"]),
        "pointId": f"p-{row['point_id']}" if row["point_id"] is not None else f"held-clip-{row['clip_id']}",
        "shotId": f"s-{row['event_id']}" if row["event_id"] is not None and row["phase"] != "point_end" else None,
        "clipId": row["clip_key"],
        "timeSec": row["frame"] / row["fps"] if row["frame"] is not None else None,
        "position": {"x": row["x"], "y": row["y"]} if row["x"] is not None else None,
        "quality": {to_camel(key): value for key, value in row["quality_json"].items()},
        "input": {to_camel(key): value for key, value in evidence["input"].items()},
        "evidence": {
            to_camel(key): {to_camel(field): entry for field, entry in value.items()}
            if isinstance(value, dict) else value
            for key, value in evidence.items() if key != "input"
        },
    }


def _require_position_page(page: Row, expected: Row, rows: list[Row], names: Mapping[str, str]) -> None:
    for key, value in expected.items():
        if page[key] != value:
            raise ValueError(f"Position API page disagrees on {key} at offset {expected['offset']}")
    if len(page["positions"]) != len(rows):
        raise ValueError(f"Position API page has missing or extra rows at offset {expected['offset']}")
    for position, row in zip(page["positions"], rows, strict=True):
        if position != _expected_position(row, names):
            raise ValueError(f"Position API row differs from saved position {row['id']}")


def compare_position_pages(
    client: TestClient, route: str, *, generation: str, saved: list[Row], receipt: Row,
    names: Mapping[str, str], estimation_mode: EstimationMode,
) -> Row:
    by_phase = Counter(row["phase"] for row in saved)
    coverage = position_coverage(saved)
    if receipt["coverage"] != coverage or {
        phase: counts["rows"] for phase, counts in receipt["by_phase"].items()
    } != by_phase:
        raise ValueError("Saved positions differ from the positioning receipt")

    limit = 500
    expected = {
        "generation": generation,
        "source": {"estimationMode": estimation_mode, "fallbackReason": None},
        "coordinateSystem": COORDINATE_SYSTEM,
        "unavailableReason": None,
        "total": len(saved),
        "limit": limit,
        "coverage": {to_camel(key): value for key, value in coverage.items()},
    }
    for offset in (*range(0, len(saved), limit), len(saved)):
        params = {"offset": offset, "limit": limit, "estimationMode": estimation_mode}
        page = client.get(route, params=params).raise_for_status().json()
        _require_position_page(page, {**expected, "offset": offset}, saved[offset : offset + limit], names)
    return {**coverage, "by_phase": dict(by_phase), "input_sha256": receipt["input_sha256"]}
