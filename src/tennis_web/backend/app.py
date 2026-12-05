"""FastAPI entry point for the Tennis Web read API."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import DirectoryPath, TypeAdapter
from sqlalchemy import URL, Connection, Engine, create_engine, select
from sqlalchemy.exc import SQLAlchemyError

from src.tennis_scene.analytics.db.connection import database_url
from src.tennis_scene.analytics.db.models import MatchContext
from src.tennis_scene.analytics.player_observations.court_ends import load_c16_documents
from src.tennis_web.backend import matches
from src.tennis_web.backend.schemas import (
    CONTRACT_VERSION,
    ApiError,
    Health,
    MatchDetail,
    MatchSummary,
)

_DSN_ENV = "TENNIS_WEB_DATABASE_URL"
_C16_ENV = "TENNIS_WEB_C16_DIR"
_C16_DIRECTORY = TypeAdapter(DirectoryPath)
_LOGGER = logging.getLogger(__name__)
_MATCH_ID = re.compile(r"m-([1-9][0-9]{0,18})")
_NOT_FOUND = "Match not found"
_DB_UNAVAILABLE = "Analytics database unavailable"


def read_engine(url: str | URL) -> Engine:
    dsn = database_url(url)
    options = " ".join(
        (*dsn.normalized_query.get("options", ()), "-cdefault_transaction_read_only=on")
    )
    return create_engine(
        dsn.update_query_dict({"options": options}),
        isolation_level="REPEATABLE READ",
        hide_parameters=True,
        pool_pre_ping=True,
    )


def _connection(request: Request) -> Iterator[Connection]:
    with request.app.state.engine.connect() as connection:
        yield connection


Database = Annotated[Connection, Depends(_connection)]


def create_app(url: str | URL | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(api: FastAPI) -> AsyncIterator[None]:
        configured = url if url is not None else os.environ.get(_DSN_ENV)
        if not configured:
            raise ValueError(f"Set {_DSN_ENV} to the Web PostgreSQL reader URL")
        c16 = os.environ.get(_C16_ENV)
        api.state.c16_documents = (
            load_c16_documents(_C16_DIRECTORY.validate_python(c16))
            if c16 is not None
            else {}
        )
        api.state.engine = engine = read_engine(configured)
        try:
            yield
        finally:
            engine.dispose()

    api = FastAPI(title="Tennis Web", version=CONTRACT_VERSION, lifespan=lifespan)

    async def database_error(_request: Request, error: Exception) -> JSONResponse:
        _LOGGER.error("Tennis Web database query failed", exc_info=error)
        return JSONResponse(status_code=503, content={"detail": _DB_UNAVAILABLE})

    async def invalid_analytics(_request: Request, error: Exception) -> JSONResponse:
        _LOGGER.error("Tennis Web could not map persisted analytics", exc_info=error)
        return JSONResponse(
            status_code=500, content={"detail": "Invalid persisted analytics"}
        )

    def healthz(connection: Database) -> Health:
        """Check that the analytics schema can be reached by the reader."""
        connection.execute(select(MatchContext.id).limit(1))
        return Health(status="ok")

    def list_matches(connection: Database) -> list[MatchSummary]:
        """List matches with saved analytics statistics."""
        summaries: list[MatchSummary] = matches.list_matches(
            connection, api.state.c16_documents
        )
        return summaries

    def get_match(id: str, connection: Database) -> MatchDetail:
        """Read a match, its on-court observations and its saved metric cells."""
        key = _MATCH_ID.fullmatch(id)
        if key is None or (match_id := int(key[1])) >= 2**63:
            raise HTTPException(status_code=404, detail=_NOT_FOUND)
        try:
            detail: MatchDetail | None = matches.get_match(
                connection, match_id, api.state.c16_documents
            )
        except matches.MetricsStaleError as error:
            raise HTTPException(status_code=409, detail="metrics_stale") from error
        if detail is None:
            raise HTTPException(status_code=404, detail=_NOT_FOUND)
        return detail

    api.add_exception_handler(SQLAlchemyError, database_error)
    api.add_exception_handler(ValueError, invalid_analytics)
    api.add_exception_handler(KeyError, invalid_analytics)
    errors: dict[int | str, dict[str, Any]] = {
        500: {"model": ApiError},
        503: {"model": ApiError},
    }
    api.add_api_route(
        "/healthz", healthz, methods=["GET"], responses={503: {"model": ApiError}}
    )
    api.add_api_route("/v0/matches", list_matches, methods=["GET"], responses=errors)
    api.add_api_route(
        "/v0/matches/{id}",
        get_match,
        methods=["GET"],
        responses={
            404: {"model": ApiError},
            409: {
                "model": ApiError,
                "description": "Saved metrics do not match current inputs",
            },
            **errors,
        },
    )
    return api


app = create_app()
