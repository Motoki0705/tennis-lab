"""FastAPI entry point for the Tennis Web API."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Annotated, Any
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import DirectoryPath, TypeAdapter
from sqlalchemy import URL, Connection, Engine, create_engine, select
from sqlalchemy.exc import SQLAlchemyError
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from src.tennis_scene.analytics.db.connection import database_url
from src.tennis_scene.analytics.db.models import MatchContext
from src.tennis_scene.analytics.player_observations.court_ends import load_c16_documents
from src.tennis_web.backend import access, matches, sessions
from src.tennis_web.backend.access import AccountInfo, GoogleIdentity
from src.tennis_web.backend.access_store import WEB_SCHEMA, Account, WebSession
from src.tennis_web.backend.schemas import (
    CONTRACT_VERSION,
    ApiError,
    Health,
    MatchDetail,
    MatchSummary,
    Point,
    PointMedia,
    PositionPage,
    PositionQuery,
    ResponseModel,
    ServeAnalysis,
    ShotPage,
    ShotQuery,
)
from src.tennis_web.backend.tokens import (
    API_AUDIENCE,
    GOOGLE_AUDIENCE,
    GOOGLE_LOGIN_AUDIENCE,
    TOKEN_SECRET_ENV,
    api_secret,
    verify_token,
)

_DSN_ENV = "TENNIS_WEB_DATABASE_URL"
_REQUEST_DSN_ENV = "TENNIS_WEB_REQUEST_DATABASE_URL"
_C16_ENV = "TENNIS_WEB_C16_DIR"
_C16_DIRECTORY = TypeAdapter(DirectoryPath)
_LOGGER = logging.getLogger(__name__)
_MATCH_ID = re.compile(r"m-([1-9][0-9]{0,18})")
_NOT_FOUND = "Resource not found"
_DB_UNAVAILABLE = "Tennis Web database unavailable"


class GoogleSession(GoogleIdentity):
    sid: UUID


class SessionReceipt(ResponseModel):
    id: UUID


def _match_id(public_id: str) -> int:
    key = _MATCH_ID.fullmatch(public_id)
    if key is None or (match_id := int(key[1])) >= 2**63:
        raise HTTPException(404, _NOT_FOUND)
    return match_id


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
Bearer = Annotated[
    HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))
]


def _claims(request: Request, bearer: Bearer, audience: str) -> dict[str, Any]:
    if bearer is None:
        raise _unauthorized()
    try:
        claims: dict[str, Any] = verify_token(
            bearer.credentials, request.app.state.secret, audience
        )
    except ValueError:
        raise _unauthorized() from None
    return claims


def _unauthorized() -> HTTPException:
    return HTTPException(
        401, "Valid server token required", headers={"WWW-Authenticate": "Bearer"}
    )


def _google_subject(request: Request, bearer: Bearer) -> str:
    subject: str = _claims(request, bearer, GOOGLE_LOGIN_AUDIENCE)["sub"]
    return subject


def _google_session(request: Request, bearer: Bearer) -> GoogleSession:
    claims = _claims(request, bearer, GOOGLE_AUDIENCE)
    try:
        identity: GoogleSession = GoogleSession.model_validate(claims)
    except ValueError:
        raise _unauthorized() from None
    return identity


def _signed_account(request: Request, bearer: Bearer) -> tuple[UUID, UUID]:
    claims = _claims(request, bearer, API_AUDIENCE)
    try:
        return UUID(claims["sub"]), UUID(claims["sid"])
    except (AttributeError, KeyError, TypeError, ValueError):
        raise _unauthorized() from None


def _approved_account(
    signed: Annotated[tuple[UUID, UUID], Depends(_signed_account)], connection: Database
) -> UUID:
    account_id, session_id = signed
    status = sessions.account_status(connection, session_id, account_id)
    if status is None:
        raise _unauthorized()
    if status != "approved":
        raise HTTPException(403, "Account approval required")
    return account_id


ApprovedAccount = Annotated[UUID, Depends(_approved_account)]
VerifiedGoogle = Annotated[str, Depends(_google_subject)]
SignedGoogleSession = Annotated[GoogleSession, Depends(_google_session)]


def _require_google_session(connection: Connection, identity: GoogleSession) -> None:
    if not sessions.active_google_session(connection, identity.sid, identity.sub):
        raise _unauthorized()


def create_app(
    url: str | URL | None = None,
    *,
    request_url: str | URL | None = None,
    token_secret: str | None = None,
    web_schema: str = WEB_SCHEMA,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(api: FastAPI) -> AsyncIterator[None]:
        configured = url if url is not None else os.environ.get(_DSN_ENV)
        if not configured:
            raise ValueError(f"Set {_DSN_ENV} to the Web PostgreSQL reader URL")
        requester = (
            request_url if request_url is not None else os.environ.get(_REQUEST_DSN_ENV)
        )
        if not requester:
            raise ValueError(f"Set {_REQUEST_DSN_ENV} to the Web request writer URL")
        api.state.secret = api_secret(
            token_secret
            if token_secret is not None
            else os.environ.get(TOKEN_SECRET_ENV)
        )
        c16 = os.environ.get(_C16_ENV)
        api.state.c16_documents = (
            load_c16_documents(_C16_DIRECTORY.validate_python(c16))
            if c16 is not None
            else {}
        )
        mapping = {WEB_SCHEMA: web_schema}
        api.state.engine = engine = read_engine(configured)
        try:
            engine.update_execution_options(schema_translate_map=mapping)
            api.state.request_engine = writer = create_engine(
                database_url(requester),
                isolation_level="READ COMMITTED",
                hide_parameters=True,
                pool_pre_ping=True,
                execution_options={"schema_translate_map": mapping},
            )
            try:
                yield
            finally:
                writer.dispose()
        finally:
            engine.dispose()

    api = FastAPI(
        title="Tennis Web",
        version=CONTRACT_VERSION,
        lifespan=lifespan,
        openapi_url=None,
    )

    async def private_responses(
        request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        response: Response = await call_next(request)
        if request.url.path.startswith("/v0/"):
            response.headers["Cache-Control"] = "private, no-store"
        return response

    async def database_error(_request: Request, error: Exception) -> JSONResponse:
        _LOGGER.error("Tennis Web database query failed", exc_info=error)
        return JSONResponse(status_code=503, content={"detail": _DB_UNAVAILABLE})

    async def invalid_analytics(_request: Request, error: Exception) -> JSONResponse:
        _LOGGER.error("Tennis Web could not map persisted analytics", exc_info=error)
        return JSONResponse(
            status_code=500, content={"detail": "Invalid persisted analytics"}
        )

    async def metrics_stale(_request: Request, _error: Exception) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": "metrics_stale"})

    def healthz(connection: Database) -> Health:
        """Check that both schemas can be reached by the reader."""
        connection.execute(select(MatchContext.id).limit(1))
        connection.execute(select(Account.id).limit(1))
        connection.execute(select(WebSession.id).limit(1))
        return Health(status="ok")

    def start_session(subject: VerifiedGoogle) -> SessionReceipt:
        """Issue a session following verified Google authentication."""
        with api.state.request_engine.begin() as connection:
            session_id = sessions.issue_session(connection, subject)
        if session_id is None:
            raise HTTPException(403, "Account access stopped")
        return SessionReceipt(id=session_id)

    def end_session(identity: SignedGoogleSession) -> Response:
        """Revoke the signed session before the frontend clears its cookie."""
        with api.state.request_engine.begin() as connection:
            sessions.revoke_session(connection, identity.sid, identity.sub)
        return Response(status_code=204)

    def get_account(identity: SignedGoogleSession, connection: Database) -> AccountInfo:
        """Look up the account attached to a verified Google subject."""
        _require_google_session(connection, identity)
        account = access.account_for_google(connection, identity.sub)
        if account is None:
            raise HTTPException(404, "Access not requested")
        return account

    def submit_request(identity: SignedGoogleSession) -> AccountInfo:
        """Record one access request per Google subject."""
        with api.state.request_engine.begin() as connection:
            _require_google_session(connection, identity)
            return access.request_access(connection, identity)

    def list_matches(
        account_id: ApprovedAccount, connection: Database
    ) -> list[MatchSummary]:
        """List the approved account's matches with saved analytics statistics."""
        summaries: list[MatchSummary] = matches.list_matches(
            connection, account_id, api.state.c16_documents
        )
        return summaries

    def get_match(
        id: str, account_id: ApprovedAccount, connection: Database
    ) -> MatchDetail:
        """Read a match, its on-court observations and its saved metric cells."""
        detail = matches.get_match(
            connection, account_id, _match_id(id), api.state.c16_documents
        )
        if detail is None:
            raise HTTPException(status_code=404, detail=_NOT_FOUND)
        return detail

    def get_point(
        id: str, point_id: str, account_id: ApprovedAccount, connection: Database
    ) -> Point:
        """Read one point within an authorized match."""
        point = matches.get_point(
            connection, account_id, _match_id(id), point_id, api.state.c16_documents
        )
        if point is None:
            raise HTTPException(404, _NOT_FOUND)
        return point

    def get_serves(
        id: str, account_id: ApprovedAccount, connection: Database,
    ) -> ServeAnalysis:
        """Read serves and saved side-by-winner metrics in an authorized match."""
        analysis = matches.get_serves(
            connection, account_id, _match_id(id), api.state.c16_documents,
        )
        if analysis is None:
            raise HTTPException(404, _NOT_FOUND)
        return analysis

    def get_shots(
        id: str,
        account_id: ApprovedAccount,
        connection: Database,
        query: Annotated[ShotQuery, Query()],
    ) -> ShotPage:
        """Page through stroke and contact-zone observations for an authorized match."""
        page = matches.get_shots(
            connection, account_id, _match_id(id), query, api.state.c16_documents
        )
        if page is None:
            raise HTTPException(404, _NOT_FOUND)
        return page

    def get_positions(
        id: str, query: Annotated[PositionQuery, Query()], account_id: ApprovedAccount,
        connection: Database,
    ) -> PositionPage:
        """Read the phase and outcome-conditioned player positions of an authorized match."""
        page = matches.get_positions(connection, account_id, _match_id(id), query)
        if page is None:
            raise HTTPException(404, _NOT_FOUND)
        return page

    def get_media(
        id: str, point_id: str, account_id: ApprovedAccount, connection: Database
    ) -> PointMedia:
        """Read media metadata with recorded publication consent."""
        point = matches.get_point(
            connection,
            account_id,
            _match_id(id),
            point_id,
            api.state.c16_documents,
            require_media=True,
        )
        if point is None:
            raise HTTPException(404, _NOT_FOUND)
        return point.media

    api.add_exception_handler(SQLAlchemyError, database_error)
    api.add_exception_handler(ValueError, invalid_analytics)
    api.add_exception_handler(KeyError, invalid_analytics)
    api.add_exception_handler(matches.MetricsStaleError, metrics_stale)
    api.add_middleware(BaseHTTPMiddleware, dispatch=private_responses)
    errors: dict[int | str, dict[str, Any]] = {
        500: {"model": ApiError},
        503: {"model": ApiError},
    }
    auth_errors: dict[int | str, dict[str, Any]] = {401: {"model": ApiError}, **errors}
    match_errors: dict[int | str, dict[str, Any]] = {
        403: {"model": ApiError},
        **auth_errors,
    }
    not_found: dict[int | str, dict[str, Any]] = {404: {"model": ApiError}}
    detail_errors: dict[int | str, dict[str, Any]] = {
        **not_found,
        409: {
            "model": ApiError,
            "description": "Saved metrics do not match current inputs",
        },
        **match_errors,
    }
    api.add_api_route(
        "/healthz", healthz, methods=["GET"], responses={503: {"model": ApiError}}
    )
    api.add_api_route(
        "/v0/sessions",
        start_session,
        methods=["POST"],
        status_code=201,
        responses=match_errors,
    )
    api.add_api_route(
        "/v0/session",
        end_session,
        methods=["DELETE"],
        status_code=204,
        responses=auth_errors,
    )
    api.add_api_route(
        "/v0/account",
        get_account,
        methods=["GET"],
        responses={**not_found, **auth_errors},
    )
    api.add_api_route(
        "/v0/account/requests", submit_request, methods=["POST"], responses=auth_errors
    )
    api.add_api_route(
        "/v0/matches", list_matches, methods=["GET"], responses=match_errors
    )
    api.add_api_route(
        "/v0/matches/{id}",
        get_match,
        methods=["GET"],
        responses=detail_errors,
    )
    api.add_api_route(
        "/v0/matches/{id}/points/{point_id}",
        get_point,
        methods=["GET"],
        responses=detail_errors,
    )
    api.add_api_route(
        "/v0/matches/{id}/shots", get_shots, methods=["GET"], responses=detail_errors
    )
    api.add_api_route(
        "/v0/matches/{id}/serves", get_serves, methods=["GET"], responses=detail_errors
    )
    api.add_api_route(
        "/v0/matches/{id}/points/{point_id}/media",
        get_media,
        methods=["GET"],
        responses=detail_errors,
    )
    api.add_api_route(
        "/v0/matches/{id}/positions",
        get_positions,
        methods=["GET"],
        responses=detail_errors,
    )
    return api


app = create_app()
