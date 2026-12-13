"""Read and version the stored projections used by the match list."""

from __future__ import annotations

import os
from collections.abc import Collection
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any, TypedDict

from sqlalchemy import (
    BigInteger,
    ColumnElement,
    Connection,
    Select,
    Table,
    Text,
    bindparam,
    cast,
    distinct,
    func,
    literal,
    literal_column,
    select,
    union_all,
)
from sqlalchemy.dialects.postgresql import aggregate_order_by
from sqlalchemy.dialects.postgresql.psycopg import dialect
from sqlalchemy.sql.compiler import Compiled

from src.tennis_scene.analytics.db.statistics import (
    INPUT_TABLES,
    PRACTICAL_STATISTICS_VERSION,
)
from src.tennis_scene.analytics.export import (
    DOMAIN_TABLES,
    MATCH_SEQUENCE_TABLES,
    export_scopes,
    outcome_gt_scopes,
)
from src.tennis_scene.analytics.metrics import (
    ANNOTATED_SEQUENCE,
    METRIC_DEFINITIONS,
    REVIEWED_SEQUENCE,
)
from src.tennis_scene.analytics.player_observations.court_ends import load_c16_documents
from src.tennis_scene.analytics.positioning_contract import POSITION_TABLE
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_web.backend.snapshots import strict_snapshot

_FORMAT_VERSION = "tennis-web.match-list.v1"
_C16_ENV = "TENNIS_WEB_C16_DIR"


class InputRevision(TypedDict):
    projection: str
    epoch: int
    scene_versions: list[str]
    tables: dict[str, list[str]]


def registered_c16() -> dict[str, Row]:
    path = os.environ.get(_C16_ENV)
    if path is None:
        return {}
    directory = Path(path)
    if not directory.is_dir():
        raise ValueError(f"Set {_C16_ENV} to a directory of registered C16 files")
    documents: dict[str, Row] = load_c16_documents(directory)
    return documents


def projection_version(c16_digests: Collection[str]) -> str:
    definitions = sorted(
        f"{key}:{definition.definition_version}"
        for key, definition in METRIC_DEFINITIONS.items()
    )
    return sha256("\n".join((
        _FORMAT_VERSION, PRACTICAL_STATISTICS_VERSION, *definitions, *sorted(c16_digests),
    )).encode()).hexdigest()


def _input_scopes(
    mode: str, with_outcome_gt: bool,
) -> tuple[list[tuple[Table, ColumnElement[bool]]], ColumnElement[int], ColumnElement[int]]:
    match_id = bindparam("match_id", type_=BigInteger())
    ingest_id = bindparam("ingest_id", type_=BigInteger())
    owner = bindparam("owner", type_=BigInteger())
    scopes = export_scopes(
        owner_team_id=owner, ingest_run_id=ingest_id,
        match_context_id=match_id, cited_only=True,
    )
    tables = DOMAIN_TABLES
    snapshots = tables["metric_snapshots"]
    selected = [(tables[name], scopes[name]) for name in INPUT_TABLES]
    selected.append((snapshots, scopes[snapshots.name] & strict_snapshot()))
    if mode in (ANNOTATED_SEQUENCE, REVIEWED_SEQUENCE):
        selected.extend((tables[name], scopes[name]) for name in MATCH_SEQUENCE_TABLES)
    if mode == REVIEWED_SEQUENCE:
        table = tables[POSITION_TABLE]
        selected.append((table, table.c.match_context_id == match_id))
    clips, points = tables["clips"], tables["points"]
    if with_outcome_gt:
        selected.extend(outcome_gt_scopes(
            owner_team_id=owner, ingest_run_id=ingest_id,
            gt_sha256=bindparam("outcome_gt_sha256", type_=Text()),
            point_ids=select(points.c.id).where(scopes["points"]),
            clip_ids=select(clips.c.id).where(scopes["clips"]) if mode == REVIEWED_SEQUENCE else None,
        ))

    return selected, owner, ingest_id


def _digest(value: ColumnElement[Any]) -> ColumnElement[str]:
    return func.encode(func.sha256(func.convert_to(value, "UTF8")), "hex")


def _revision_query(mode: str, with_outcome_gt: bool) -> Select[Any]:
    selected, owner, ingest_id = _input_scopes(mode, with_outcome_gt)
    # PostgreSQL exposes the transaction that created each visible row version
    # through xmin. Hash the identities in the database without fetching evidence.
    rows = union_all(*(
        select(
            literal(table.name).label("kind"),
            table.c.id.label("id"),
            cast(literal_column(f"{table.name}.tableoid"), Text).label("relation"),
            cast(literal_column(f"{table.name}.xmin"), Text).label("version"),
        ).where(table.c.owner_team_id == owner, condition)
        for table, condition in selected
    )).subquery()
    order = aggregate_order_by(literal(","), rows.c.id, rows.c.relation)
    identity = func.concat_ws(":", rows.c.id, rows.c.relation)
    by_table = (
        select(
            rows.c.kind,
            _digest(func.string_agg(identity, order)).label("inventory"),
            _digest(func.string_agg(func.concat_ws(":", identity, rows.c.version), order)).label("versions"),
        )
        .group_by(rows.c.kind)
        .subquery()
    )
    revisions = select(func.jsonb_object_agg(
        by_table.c.kind, func.jsonb_build_array(by_table.c.inventory, by_table.c.versions),
    )).scalar_subquery()
    clips, matches = (DOMAIN_TABLES[name] for name in ("clips", "match_contexts"))
    # Geometry lineage also checks for mixed SceneResult versions in the ingest.
    scene_versions = (
        select(func.array_agg(distinct(clips.c.scene_schema_version)))
        .select_from(clips.join(matches, matches.c.id == clips.c.match_context_id))
        .where(matches.c.owner_team_id == owner, matches.c.ingest_run_id == ingest_id)
        .scalar_subquery()
    )
    return select(cast(func.pg_snapshot_xmax(func.pg_current_snapshot()), Text), revisions, scene_versions)


@lru_cache(maxsize=128)
def _compiled_fingerprints(
    mode: str, with_outcome_gt: bool, names: tuple[str, ...],
) -> Compiled:
    selected, owner, _ = _input_scopes(mode, with_outcome_gt)
    queries = []
    for table, condition in selected:
        if table.name not in names:
            continue
        ignored = {"updated_at"}
        if table.name not in ("match_contexts", "metric_snapshots"):
            ignored.add("created_at")
        # Preserve the strict row shape and column order when estimate-only
        # bounce positions are backfilled on a published match.
        columns = [
            column.op("-")(literal_column("'adopted_bounce_positions'::text")).label(column.name)
            if table.name == "clips" and column.name == "metadata_json" else column
            for column in table.c if column.name not in ignored
        ]
        rows = (
            select(*columns)
            .where(table.c.owner_team_id == owner, condition)
            .subquery()
        )
        value = func.string_agg(
            cast(func.row_to_json(rows.table_valued()), Text),
            aggregate_order_by(literal("\n"), rows.c.id),
        )
        queries.append(select(literal(table.name), _digest(value)).select_from(rows))
    return union_all(*queries).compile(dialect=dialect())


@lru_cache(maxsize=10)
def _compiled_revision(mode: str, with_outcome_gt: bool) -> Compiled:
    return _revision_query(mode, with_outcome_gt).compile(dialect=dialect())


def prepare_revision_queries() -> None:
    # Prepare the statement shapes before handling the first request.
    for mode in ("gt", ANNOTATED_SEQUENCE, REVIEWED_SEQUENCE):
        for with_outcome_gt in (False, True):
            _compiled_revision(mode, with_outcome_gt)


def _revision_params(match: Row, outcome_gt_sha256: str | None) -> dict[str, Any]:
    return {
        "match_id": match["id"], "ingest_id": match["ingest_run_id"], "owner": match["owner_team_id"],
        "outcome_gt_sha256": outcome_gt_sha256,
    }


def _mode_shape(mode: str) -> str:
    return mode if mode in (ANNOTATED_SEQUENCE, REVIEWED_SEQUENCE) else "gt"


def input_revision(
    connection: Connection, match: Row, mode: str, outcome_gt_sha256: str | None,
    version: str,
) -> InputRevision:
    query = _compiled_revision(_mode_shape(mode), outcome_gt_sha256 is not None)
    xmax, tables, scene_versions = connection.exec_driver_sql(
        query.string, query.construct_params(_revision_params(match, outcome_gt_sha256)),
    ).one()
    # Reject reuse across a 32-bit xmin wrap. The snapshot's xmax is a 64-bit xid8.
    return {
        "projection": version,
        "epoch": int(xmax) >> 32,
        "scene_versions": sorted(str(item) for item in (scene_versions or [])),
        "tables": tables,
    }


def input_fingerprints(
    connection: Connection, match: Row, mode: str, outcome_gt_sha256: str | None,
    names: Collection[str],
) -> dict[str, str]:
    if not names:
        return {}
    query = _compiled_fingerprints(_mode_shape(mode), outcome_gt_sha256 is not None, tuple(sorted(names)))
    return dict(connection.exec_driver_sql(
        query.string, query.construct_params(_revision_params(match, outcome_gt_sha256)),
    ).tuples().all())


def projection_is_current(
    connection: Connection, match: Row, mode: str, version: str,
) -> bool:
    gt_sha256 = match["outcome_gt_sha256"]
    current = input_revision(connection, match, mode, gt_sha256, version)
    published: InputRevision = match["input_revision"]
    if current == published:
        return True
    if (
        current["projection"] != published["projection"]
        or current["epoch"] != published["epoch"]
        or current["scene_versions"] != published["scene_versions"]
        or current["tables"].keys() != published["tables"].keys()
    ):
        return False
    revised = []
    for name, (inventory, versions) in current["tables"].items():
        old_inventory, old_versions = published["tables"][name]
        if inventory != old_inventory:
            return False
        if versions != old_versions:
            revised.append(name)
    # A transaction can rewrite a row and restore the same values. Compare
    # content only in tables whose visible row versions actually changed.
    fingerprints = input_fingerprints(connection, match, mode, gt_sha256, revised)
    return fingerprints == {name: match["input_fingerprints"][name] for name in revised}
