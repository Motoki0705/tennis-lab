"""Expose only the C14 development ledger to an authenticated PostgreSQL reader."""

from __future__ import annotations

import os
from contextlib import ExitStack
from secrets import token_hex

from assessment_archive import read_only
from sqlalchemy import URL, Connection, Engine
from sqlalchemy.exc import SQLAlchemyError

from src.tennis_scene.analytics.db.connection import analytics_engine

SCHEMA = "c23_development_reference"
URL_ENV = "C23_DEVELOPMENT_REFERENCE_DATABASE_URL"
CLIP_TABLES = (
    "points",
    "point_outcome_gt_labels",
    "point_outcome_gt_serve_attempts",
    "ball_events",
)
TABLES = (
    "match_contexts", "ingest_runs", "point_outcome_gt_releases",
    "clips", *CLIP_TABLES, "alembic_version",
)


def provision_development_reference(
    engine: Engine, match_id: int, ingest_id: int, *, schema: str = SCHEMA
) -> URL:
    """Install the filtered views and grant a fresh role access to those views."""
    match_id, ingest_id = int(match_id), int(ingest_id)
    username = f"c23_reader_{token_hex(12)}"
    password = token_hex(24)
    quote = engine.dialect.identifier_preparer.quote_identifier
    target, reader = quote(schema), quote(username)
    with engine.begin() as db:
        source = quote(db.exec_driver_sql("SELECT current_schema()").scalar_one())
        database = quote(db.exec_driver_sql("SELECT current_database()").scalar_one())
        db.exec_driver_sql(f"CREATE SCHEMA {target}")
        try:
            db.exec_driver_sql(f"CREATE ROLE {reader} LOGIN PASSWORD '{password}'")
        except SQLAlchemyError:
            raise RuntimeError("Could not create the development reference reader") from None
        db.exec_driver_sql(f"GRANT CONNECT ON DATABASE {database} TO {reader}")
        db.exec_driver_sql(f"GRANT USAGE ON SCHEMA {target} TO {reader}")
        conditions = {
            "match_contexts": f"WHERE id = {match_id} AND ingest_run_id = {ingest_id}",
            "ingest_runs": f"WHERE id = {ingest_id}",
            "point_outcome_gt_releases": f"WHERE ingest_run_id = {ingest_id}",
            "clips": f"WHERE match_context_id = {match_id} AND split IN ('train', 'val')",
            "alembic_version": "",
        }
        for table, condition in conditions.items():
            db.exec_driver_sql(
                f"CREATE VIEW {target}.{table} WITH (security_barrier = true) "
                f"AS SELECT * FROM {source}.{table} {condition}"
            )
        for table in CLIP_TABLES:
            db.exec_driver_sql(
                f"CREATE VIEW {target}.{table} WITH (security_barrier = true) "
                f"AS SELECT t.* FROM {source}.{table} t "
                f"JOIN {target}.clips c ON c.id = t.clip_id"
            )
        db.exec_driver_sql(f"GRANT SELECT ON ALL TABLES IN SCHEMA {target} TO {reader}")
    return engine.url.difference_update_query(["options"]).set(
        username=username, password=password
    )


def connect_development_reference(
    stack: ExitStack, url: str | URL | None = None, *, schema: str = SCHEMA
) -> Connection:
    target = url if url is not None else os.environ.get(URL_ENV)
    if not target:
        raise ValueError(f"Set {URL_ENV} to the restricted development reader")
    engine = analytics_engine(target)
    stack.callback(engine.dispose)
    db = stack.enter_context(engine.connect())
    read_only(db)
    quoted = engine.dialect.identifier_preparer.quote_identifier(schema)
    db.exec_driver_sql(f"SET LOCAL search_path TO pg_catalog, {quoted}")
    restricted = db.exec_driver_sql(
        """
        SELECT rolname = current_user
               AND NOT (rolsuper OR rolcreaterole OR rolcreatedb OR rolreplication
                        OR rolbypassrls OR has_schema_privilege(oid, %s, 'CREATE'))
               AND NOT EXISTS (SELECT 1 FROM pg_auth_members WHERE member = r.oid)
        FROM pg_roles r WHERE rolname = session_user
        """,
        (schema,),
    ).scalar_one()
    readable = db.exec_driver_sql(
        """
        SELECT n.nspname, c.relname, c.relkind
        FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE c.relname = ANY(%s) AND c.relkind IN ('r', 'p', 'v', 'm', 'f')
          AND has_any_column_privilege(c.oid, 'SELECT')
        """,
        (list(TABLES),),
    )
    expected = {(schema, name, "v") for name in TABLES}
    if not restricted or set(map(tuple, readable)) != expected:
        raise ValueError("The development reference connection must only read filtered views")
    return db
