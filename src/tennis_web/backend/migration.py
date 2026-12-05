"""Configure the Alembic history owned by Tennis Web."""

from pathlib import Path

from alembic.config import Config
from sqlalchemy import URL

from src.tennis_web.backend.access_store import WEB_SCHEMA

MIGRATION_DIRECTORY = Path(__file__).with_name("migrations")


def migration_config(
    url: str | URL, *, schema: str = WEB_SCHEMA, directory: Path = MIGRATION_DIRECTORY
) -> Config:
    config = Config()
    config.set_main_option("script_location", str(directory).replace("%", "%%"))
    config.attributes.update(url=url, schema=schema)
    return config
