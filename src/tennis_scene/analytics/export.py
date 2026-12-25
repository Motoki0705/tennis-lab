"""Read and serialize normalized analytics records."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TextIO

from sqlalchemy import ColumnElement, Connection, Select, Table, or_, select, union_all

from src.tennis_scene.analytics.body_motion import BODY_MOTION_TABLE
from src.tennis_scene.analytics.db.models import Base
from src.tennis_scene.analytics.identity.attribution import (
    SHOT_ATTRIBUTION_FIELDS,
    derive_shot_attributions,
)
from src.tennis_scene.analytics.identity.pairs import (
    ASSIGNMENT_VERSIONS,
    active_pair_assignments,
)
from src.tennis_scene.analytics.input_policy import (
    snapshot_policy,
    validate_input_scope,
)
from src.tennis_scene.analytics.metrics import ANNOTATED_SEQUENCE, MetricRecord
from src.tennis_scene.analytics.positioning_contract import POSITION_TABLE
from src.tennis_scene.analytics.shot_pose_contract import SHOT_POSE_TABLE

Record = dict[str, Any]
DOMAIN_TABLES = {
    table.name: table
    for table in Base.metadata.tables.values()
    # Body motion is a binary replay asset, not a table of readable records.
    if "owner_team_id" in table.c and table.name not in ("published_match_summaries", BODY_MOTION_TABLE)
}
OUTCOME_GT_TABLES = (
    "point_outcome_gt_releases",
    "point_outcome_gt_labels",
    "point_outcome_gt_serve_attempts",
)
MATCH_SEQUENCE_TABLES = (
    "match_sequence_runs",
    "match_sequence_points",
    "match_sequence_options",
    "match_sequence_transitions",
)


def _json_default(value: Any) -> str:
    if isinstance(value, datetime) and value.utcoffset() is not None:
        return value.astimezone(UTC).isoformat().replace("+00:00", "Z")
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _json_encoder(*, indent: int | None = None) -> json.JSONEncoder:
    return json.JSONEncoder(
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        default=_json_default,
        indent=indent,
    )


def _json_export_chunks(value: Any) -> Iterator[str]:
    yield from _json_encoder(indent=2).iterencode(value)
    yield "\n"


def write_json(stream: TextIO, value: Any) -> None:
    stream.writelines(_json_export_chunks(value))


def json_export_bytes(value: Any) -> bytes:
    return "".join(_json_export_chunks(value)).encode("utf-8")


def json_export_sha256(value: Any) -> str:
    """Hash the UTF-8 export bytes as the encoder produces them."""
    digest = sha256()
    for chunk in _json_export_chunks(value):
        digest.update(chunk.encode("utf-8"))
    return digest.hexdigest()


def _csv_cell(value: Any) -> str:
    if value is None:
        return r"\N"
    if isinstance(value, str):
        return "\\" + value if value.startswith("\\") else value
    if isinstance(value, datetime):
        return _json_default(value)
    return _json_encoder().encode(value)


def write_csv(
    stream: TextIO, fields: Sequence[str], rows: Iterable[Mapping[str, Any]]
) -> None:
    writer = csv.writer(stream, lineterminator="\r\n")
    writer.writerow(fields)
    writer.writerows([_csv_cell(row[field]) for field in fields] for row in rows)


def write_records(
    stream: TextIO, fields: Sequence[str], rows: Sequence[Record], format: str
) -> None:
    if format == "json":
        write_json(stream, rows)
    elif format == "csv":
        write_csv(stream, fields, rows)
    else:
        raise ValueError(f"Unsupported export format: {format}")


def _rows(connection: Connection, table: Table, statement: Select[Any]) -> list[Record]:
    rows = [dict(row) for row in connection.execute(statement).mappings()]
    if table.name == "metric_snapshots":
        for row in rows:
            if row["archived"]:
                continue
            try:
                MetricRecord.from_record(row)
                snapshot_policy(row["filters"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid metric_snapshots row {row['id']}: {error}"
                ) from error
    return rows


def query_records(
    connection: Connection,
    table: Table,
    *,
    owner_team_id: int | None = None,
    row_id: int | None = None,
    limit: int | None = None,
) -> list[Record]:
    statement = select(table).order_by(table.c.id)
    if owner_team_id is not None:
        statement = statement.where(table.c.owner_team_id == owner_team_id)
    if row_id is not None:
        statement = statement.where(table.c.id == row_id)
    return _rows(connection, table, statement.limit(limit))


def outcome_gt_records(
    connection: Connection,
    *,
    owner_team_id: int,
    ingest_run_id: int,
    point_ids: Sequence[int] | Select[tuple[int]],
    gt_sha256: str | None = None,
    clip_ids: Sequence[int] | None = None,
) -> dict[str, list[Record]]:
    scopes = outcome_gt_scopes(
        owner_team_id=owner_team_id, ingest_run_id=ingest_run_id, point_ids=point_ids,
        gt_sha256=gt_sha256, clip_ids=clip_ids,
    )
    return {
        table.name: _rows(
            connection, table,
            select(table).where(table.c.owner_team_id == owner_team_id, scope).order_by(table.c.id),
        )
        for table, scope in scopes
    }


def outcome_gt_scopes(
    *,
    owner_team_id: int | ColumnElement[int],
    ingest_run_id: int | ColumnElement[int],
    point_ids: Sequence[int] | Select[tuple[int]],
    gt_sha256: str | ColumnElement[str] | None = None,
    clip_ids: Sequence[int] | Select[tuple[int]] | None = None,
) -> tuple[tuple[Table, ColumnElement[bool]], ...]:
    releases, labels, attempts = (DOMAIN_TABLES[name] for name in OUTCOME_GT_TABLES)
    release_scope = releases.c.ingest_run_id == ingest_run_id
    if gt_sha256 is not None:
        release_scope &= releases.c.gt_sha256 == gt_sha256
    release_ids = select(releases.c.id).where(
        releases.c.owner_team_id == owner_team_id, release_scope
    )
    point_scope = labels.c.point_id.in_(point_ids)
    if clip_ids is not None:
        point_scope = or_(point_scope, labels.c.point_id.is_(None) & labels.c.clip_id.in_(clip_ids))
    label_scope = point_scope & labels.c.release_id.in_(release_ids)
    label_ids = select(labels.c.id).where(
        labels.c.owner_team_id == owner_team_id, label_scope
    )
    return (
        (releases, release_scope),
        (labels, label_scope),
        (attempts, attempts.c.label_id.in_(label_ids)),
    )


def export_scopes(
    *,
    owner_team_id: int | ColumnElement[int],
    ingest_run_id: int | ColumnElement[int] | None,
    match_context_id: int | ColumnElement[int] | None,
    cited_only: bool,
) -> dict[str, ColumnElement[bool]]:
    """Conditions for normalized input rows, before the owner and mode filters."""
    tables = DOMAIN_TABLES
    runs, matches, clips, points, events, arcs, geometry = (
        tables[name]
        for name in (
            "ingest_runs",
            "match_contexts",
            "clips",
            "points",
            "ball_events",
            "flight_arcs",
            "shot_geometry_features",
        )
    )
    match_scope = (
        matches.c.ingest_run_id == ingest_run_id
        if match_context_id is None
        else matches.c.id == match_context_id
    )
    match_cte = select(matches.c.id).where(
        matches.c.owner_team_id == owner_team_id, match_scope
    ).cte("input_matches")
    match_ids = select(match_cte.c.id)
    clip_cte = select(clips.c.id).where(clips.c.match_context_id.in_(match_ids)).cte("input_clips")
    clip_ids = select(clip_cte.c.id)
    point_cte = select(points.c.id).where(points.c.clip_id.in_(clip_ids)).cte("input_points")
    point_ids = select(point_cte.c.id)
    predictions = tables["point_outcome_predictions"]
    # A generation reads only the predictions that its point rows cite.
    cited_predictions = select(points.c.outcome_prediction_id).where(
        points.c.clip_id.in_(clip_ids), points.c.outcome_prediction_id.is_not(None)
    )
    event_cte = select(events.c.id).where(events.c.clip_id.in_(clip_ids)).cte("input_events")
    event_ids = select(event_cte.c.id)
    arc_cte = select(arcs.c.id).where(arcs.c.clip_id.in_(clip_ids)).cte("input_arcs")
    arc_ids = select(arc_cte.c.id)
    crossings = tables["net_plane_crossings"]
    crossing_scope = crossings.c.flight_arc_id.in_(arc_ids)
    profile_ids = union_all(
        select(matches.c.court_net_profile_id).where(matches.c.id.in_(match_ids)),
        select(geometry.c.profile_id).where(geometry.c.ball_event_id.in_(event_ids)),
        select(crossings.c.court_net_profile_id).where(crossing_scope),
    )

    return {
        "court_net_profiles": tables["court_net_profiles"].c.id.in_(profile_ids),
        "ingest_runs": runs.c.id == ingest_run_id,
        "match_contexts": match_scope,
        "clips": clips.c.match_context_id.in_(match_ids),
        "points": points.c.clip_id.in_(clip_ids),
        "point_outcome_predictions": predictions.c.clip_id.in_(clip_ids)
        if not cited_only
        else predictions.c.id.in_(cited_predictions),
        "point_score_predictions": tables["point_score_predictions"].c.clip_id.in_(
            clip_ids
        ),
        "ball_events": events.c.clip_id.in_(clip_ids),
        "event_streams": tables["event_streams"].c.clip_id.in_(clip_ids),
        "shot_hitter_estimates": tables["shot_hitter_estimates"].c.ball_event_id.in_(
            event_ids
        ),
        "flight_arcs": arcs.c.clip_id.in_(clip_ids),
        "shot_geometry_features": geometry.c.ball_event_id.in_(event_ids),
        "net_plane_crossings": crossing_scope,
        "player_identity_maps": tables["player_identity_maps"].c.clip_id.in_(clip_ids),
        POSITION_TABLE: tables[POSITION_TABLE].c.clip_id.in_(clip_ids),
        SHOT_POSE_TABLE: tables[SHOT_POSE_TABLE].c.clip_id.in_(clip_ids),
        "team_pair_assignments": tables["team_pair_assignments"].c.clip_id.in_(
            clip_ids
        ),
        "serve_attempts": tables["serve_attempts"].c.point_id.in_(point_ids),
        "metric_snapshots": tables["metric_snapshots"].c.match_context_id.in_(
            match_ids
        ),
        **{
            name: tables[name].c.match_context_id.in_(match_ids)
            for name in MATCH_SEQUENCE_TABLES
        },
    }


def export_records(
    connection: Connection,
    *,
    ingest_run_id: int | None = None,
    match_context_id: int | None = None,
    owner_team_id: int | None = None,
    include_metric_snapshots: bool = True,
    mode: str | None = None,
    include_outcome_gt: bool = True,
) -> dict[str, list[Record]]:
    """Fetch a scope and its evidence using the caller's database snapshot."""
    if (ingest_run_id is None) == (match_context_id is None):
        raise ValueError("Select exactly one ingest run or match context")

    tables = DOMAIN_TABLES
    runs, matches = tables["ingest_runs"], tables["match_contexts"]

    root = matches if match_context_id is not None else runs
    root_id = match_context_id if match_context_id is not None else ingest_run_id
    root_rows = query_records(
        connection, root, owner_team_id=owner_team_id, row_id=root_id
    )
    if not root_rows:
        raise ValueError(
            f"No {root.name} record with ID {root_id} in the requested scope"
        )

    owner_team_id = root_rows[0]["owner_team_id"]
    run_id = (
        root_rows[0]["ingest_run_id"] if match_context_id is not None else ingest_run_id
    )
    ingest_rows = (
        query_records(connection, runs, owner_team_id=owner_team_id, row_id=run_id)
        if root is matches else root_rows
    )
    ingest = ingest_rows[0]
    if mode is not None:
        validate_input_scope(ingest, mode)
    auto_scope = ingest["summary_json"].get("input_mode") == "auto"
    sequence_scope = ingest["summary_json"].get("input_mode") == ANNOTATED_SEQUENCE
    conditions = export_scopes(
        owner_team_id=owner_team_id, ingest_run_id=run_id, match_context_id=match_context_id,
        cited_only=mode is not None,
    )
    records = {
        name: root_rows
        if name == root.name
        else ingest_rows if name == "ingest_runs"
        else _rows(
            connection,
            table,
            select(table)
            .where(table.c.owner_team_id == owner_team_id, conditions[name])
            .order_by(table.c.id),
        )
        for name, table in tables.items()
        if (include_metric_snapshots or name != "metric_snapshots")
        and (mode is None or name != "point_score_predictions")
        and name not in (POSITION_TABLE, SHOT_POSE_TABLE)
        and name not in OUTCOME_GT_TABLES
        and (sequence_scope or name not in MATCH_SEQUENCE_TABLES)
    }
    if include_outcome_gt and not (auto_scope or sequence_scope):
        points = tables["points"]
        records.update(outcome_gt_records(
            connection, owner_team_id=owner_team_id, ingest_run_id=ingest["id"],
            point_ids=select(points.c.id).where(conditions["points"]),
        ))
    records["team_pair_assignments"] = active_pair_assignments(records["team_pair_assignments"])
    if mode is None and any(
        row["assignment_version"] in ASSIGNMENT_VERSIONS
        for row in records["team_pair_assignments"]
    ):
        records["shot_attributions"] = derive_shot_attributions(records)
    return records


def write_csv_export(destination: Path, records: Mapping[str, list[Record]]) -> None:
    """Publish the set of normalized CSV tables together."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Export destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".analytics-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "export"
        staging.mkdir()
        for name, rows in records.items():
            fields = (
                SHOT_ATTRIBUTION_FIELDS
                if name == "shot_attributions"
                else tuple(DOMAIN_TABLES[name].c.keys())
            )
            with (staging / f"{name}.csv").open(
                "w", encoding="utf-8", newline=""
            ) as stream:
                write_csv(stream, fields, rows)
        staging.rename(destination)
