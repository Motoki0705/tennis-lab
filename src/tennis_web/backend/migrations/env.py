"""Run Web migrations and their version table in a single transaction."""

from alembic import context
from sqlalchemy import Column, MetaData, String, Table
from sqlalchemy.schema import CreateSchema, DropSchema, DropTable

from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_web.backend.access_store import WebBase


def run_migrations() -> None:
    if context.is_offline_mode():
        raise ValueError("Tennis Web migrations require a PostgreSQL connection")
    schema = context.config.attributes["schema"]
    engine = analytics_engine(context.config.attributes["url"])
    try:
        with engine.begin() as connection:
            connection.execute(CreateSchema(schema, if_not_exists=True))
            context.configure(
                connection=connection,
                target_metadata=WebBase.metadata,
                version_table_schema=schema,
            )
            context.run_migrations()
            if not context.get_context().get_current_heads():
                version = Table(
                    "alembic_version",
                    MetaData(),
                    Column("version_num", String),
                    schema=schema,
                )
                connection.execute(DropTable(version, if_exists=True))
                connection.execute(DropSchema(schema))
    finally:
        engine.dispose()


run_migrations()
