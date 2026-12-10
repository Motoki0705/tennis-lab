"""Connection settings shared by the CLI, migrations and downstream writers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from alembic.config import Config
from sqlalchemy import URL, Engine, create_engine, event, make_url
from sqlalchemy.exc import ArgumentError


def database_url(url: str | URL | None = None) -> URL:
    raw = os.environ.get("DATABASE_URL") if url is None else url
    if not raw:
        raise ValueError("Set DATABASE_URL to a PostgreSQL connection URL")
    try:
        target = make_url(raw)
    except ArgumentError:
        raise ValueError(
            "DATABASE_URL is not a valid PostgreSQL connection URL"
        ) from None
    if target.drivername in {"postgresql", "postgres"}:
        target = target.set(drivername="postgresql+psycopg")
    if target.drivername != "postgresql+psycopg":
        raise ValueError("DATABASE_URL must use PostgreSQL with psycopg v3")
    return target


def analytics_engine(url: str | URL | None = None) -> Engine:
    engine = create_engine(database_url(url), hide_parameters=True)
    expected = os.environ.get("TENNIS_ANALYTICS_EXPECTED_CLUSTER")
    expected_system = os.environ.get("TENNIS_ANALYTICS_EXPECTED_SYSTEM_IDENTIFIER")
    if expected is not None or expected_system is not None:
        # Check each physical connection, including Alembic's, before any writer
        # can use it. A separate preflight cannot pin a reused loopback port.
        def verify_cluster(connection: Any, _: Any) -> None:
            try:
                with connection.cursor() as cursor:
                    if expected is not None:
                        cursor.execute("SHOW cluster_name")
                        (actual,) = cursor.fetchone()
                        if actual != expected:
                            raise ValueError("The PostgreSQL connection differs from the prepared PostgreSQL cluster")
                    if expected_system is not None:
                        cursor.execute("SELECT system_identifier::text FROM pg_control_system()")
                        (actual_system,) = cursor.fetchone()
                        if actual_system != expected_system:
                            raise ValueError("The PostgreSQL connection differs from the dedicated container")
            finally:
                connection.rollback()

        event.listen(engine, "connect", verify_cluster)

    return engine


def migration_config() -> Config:
    config = Config()
    location = Path(__file__).with_name("migrations")
    config.set_main_option("script_location", str(location).replace("%", "%%"))
    return config
