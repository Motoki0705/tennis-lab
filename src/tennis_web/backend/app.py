"""FastAPI entry point for the Tennis Web API."""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import URL, Connection, Engine, create_engine, select
from sqlalchemy.exc import SQLAlchemyError
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.middleware.gzip import GZipMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

from src.tennis_scene.analytics.db.connection import database_url
from src.tennis_scene.analytics.db.models import MatchContext, PublishedMatchSummary
from src.tennis_web.backend import access, matches, sessions
from src.tennis_web.backend.access import AccountInfo, GoogleIdentity
from src.tennis_web.backend.access_store import WEB_SCHEMA, Account, WebSession
from src.tennis_web.backend.match_list import (
    prepare_revision_queries,
    registered_c16,
)
from src.tennis_web.backend.media import MEDIA_PATH, MediaFiles
from src.tennis_web.backend.public_ids import stored_id
from src.tennis_web.backend.schemas import (
    CONTRACT_VERSION,
    ApiError,
    EstimationMode,
    Health,
    MatchDetail,
    MatchDetailView,
    MatchSummary,
    PointDetail,
    PointMotion,
    PointPlayback,
    PositionPage,
    PositionQuery,
    ResponseModel,
    ServeAnalysis,
    ShotMotionQuery,
    ShotMotionSet,
    ShotPage,
    ShotPoseDetail,
    ShotPosePage,
    ShotPoseQuery,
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
_LOGGER = logging.getLogger(__name__)
_NOT_FOUND = "Resource not found"
_DB_UNAVAILABLE = "Tennis Web database unavailable"
EstimationQuery = Annotated[EstimationMode, Query(alias="estimationMode")]


class GoogleSession(GoogleIdentity):
    sid: UUID


class SessionReceipt(ResponseModel):
    id: UUID


class _MatchCompression:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.compressed = GZipMiddleware(app, minimum_size=1024, compresslevel=1)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Video byte ranges refer to the original MP4 bytes.
        handler = self.app
        if scope["type"] == "http":
            path = scope["path"]
            if path == "/v0/matches" or path.startswith("/v0/matches/"):
                handler = self.compressed
        await handler(scope, receive, send)


@dataclass(frozen=True)
class _PlaybackGrant:
    match_id: int
    point_id: int
    account_id: UUID
    session_id: UUID


def _match_id(public_id: str) -> int:
    match_id: int | None = stored_id("m", public_id)
    if match_id is None:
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
MediaDatabase = Annotated[Connection, Depends(_connection, scope="function")]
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


SignedAccount = Annotated[tuple[UUID, UUID], Depends(_signed_account)]


def _approved_account(signed: SignedAccount, connection: Database) -> UUID:
    account_id, session_id = signed
    _require_approved_session(connection, account_id, session_id)
    return account_id


def _require_approved_session(
    connection: Connection, account_id: UUID, session_id: UUID
) -> None:
    status = sessions.account_status(connection, session_id, account_id)
    if status is None:
        raise _unauthorized()
    if status != "approved":
        raise HTTPException(403, "Account approval required")


ApprovedAccount = Annotated[UUID, Depends(_approved_account)]
VerifiedGoogle = Annotated[str, Depends(_google_subject)]
SignedGoogleSession = Annotated[GoogleSession, Depends(_google_session)]


def _require_google_session(connection: Connection, identity: GoogleSession) -> None:
    if not sessions.active_google_session(connection, identity.sid, identity.sub):
        raise _unauthorized()


def _signed_playback(
    id: str,
    point_id: str,
    request: Request,
    token: Annotated[str | None, Query(max_length=4096)] = None,
) -> _PlaybackGrant:
    match_id = _match_id(id)
    media_point_id = stored_id("p", point_id)
    media_files: MediaFiles | None = request.app.state.media_files
    if media_point_id is None or media_files is None:
        raise HTTPException(404, _NOT_FOUND)
    unauthorized = HTTPException(401, "Valid playback token required")
    if token is None:
        raise unauthorized
    try:
        account_id, session_id = media_files.verify(token, match_id, point_id)
    except (KeyError, TypeError, ValueError, AttributeError):
        raise unauthorized from None
    return _PlaybackGrant(match_id, media_point_id, account_id, session_id)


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
        api.state.media_files = MediaFiles.from_environment()
        c16_documents = registered_c16()
        prepare_revision_queries()
        api.state.match_reads = matches.MatchReads(c16_documents)
        api.state.match_list_reads = matches.MatchListReads(c16_documents)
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
        path = request.url.path
        if path == "/healthz" or path.startswith(("/v0/", "/media/v0/")):
            response.headers["Cache-Control"] = "private, no-store"
        if path.startswith("/media/v0/"):
            response.headers["Referrer-Policy"] = "no-referrer"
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

    async def match_list_unavailable(_request: Request, error: Exception) -> JSONResponse:
        _LOGGER.warning("%s", error)
        return JSONResponse(status_code=503, content={"detail": "Match list requires publication"})

    def healthz(connection: Database) -> Health:
        """Check that both schemas can be reached by the reader."""
        connection.execute(select(MatchContext.id).limit(1))
        connection.execute(select(PublishedMatchSummary.match_context_id).limit(1))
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
            connection, account_id, api.state.match_list_reads
        )
        return summaries

    def get_match(
        id: str, account_id: ApprovedAccount, connection: Database,
        estimation_mode: EstimationQuery = EstimationMode.BEST_ESTIMATE,
        view: Annotated[MatchDetailView, Query(description="Select the data needed by one screen. The default returns the complete match.")] = MatchDetailView.FULL,
    ) -> MatchDetail:
        """Read a match, its on-court observations and its saved metric cells."""
        detail = matches.get_match(
            connection, account_id, _match_id(id), api.state.match_reads,
            media_files=api.state.media_files,
            estimation_mode=estimation_mode,
            view=view,
        )
        if detail is None:
            raise HTTPException(status_code=404, detail=_NOT_FOUND)
        return detail

    def get_match_summary(
        id: str, account_id: ApprovedAccount, connection: Database,
        estimation_mode: EstimationQuery = EstimationMode.BEST_ESTIMATE,
    ) -> MatchSummary:
        """Read the current summary of one authorized match."""
        summary = matches.get_match_summary(
            connection, account_id, _match_id(id), api.state.match_reads, estimation_mode,
        )
        if summary is None:
            raise HTTPException(404, _NOT_FOUND)
        return summary

    def get_point(
        id: str, point_id: str, account_id: ApprovedAccount, connection: Database,
        estimation_mode: EstimationQuery = EstimationMode.BEST_ESTIMATE,
    ) -> PointDetail:
        """Read one point within an authorized match."""
        point = matches.get_point(
            connection, account_id, _match_id(id), point_id, api.state.match_reads,
            estimation_mode=estimation_mode, media_files=api.state.media_files,
        )
        if point is None:
            raise HTTPException(404, _NOT_FOUND)
        return point

    def get_serves(
        id: str, account_id: ApprovedAccount, connection: Database,
        estimation_mode: EstimationQuery = EstimationMode.BEST_ESTIMATE,
    ) -> ServeAnalysis:
        """Read serves and saved side-by-winner metrics in an authorized match."""
        analysis = matches.get_serves(
            connection, account_id, _match_id(id), api.state.match_reads, estimation_mode,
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
            connection, account_id, _match_id(id), query, api.state.match_reads
        )
        if page is None:
            raise HTTPException(404, _NOT_FOUND)
        return page

    def get_positions(
        id: str, query: Annotated[PositionQuery, Query()], account_id: ApprovedAccount,
        connection: Database,
    ) -> PositionPage:
        """Read the phase and outcome-conditioned player positions of an authorized match."""
        page = matches.get_positions(connection, account_id, _match_id(id), query, api.state.match_reads)
        if page is None:
            raise HTTPException(404, _NOT_FOUND)
        return page

    def get_shot_poses(
        id: str, query: Annotated[ShotPoseQuery, Query()], account_id: ApprovedAccount,
        connection: Database,
    ) -> ShotPosePage:
        """Page through hitter posture at shot contacts with whole-match group summaries."""
        page = matches.get_shot_poses(connection, account_id, _match_id(id), query, api.state.match_reads)
        if page is None:
            raise HTTPException(404, _NOT_FOUND)
        return page

    def get_shot_pose(
        id: str, shot_id: str, account_id: ApprovedAccount, connection: Database,
        estimation_mode: EstimationQuery = EstimationMode.BEST_ESTIMATE,
    ) -> ShotPoseDetail:
        """Read one shot's posture and its skeleton window in the court frame."""
        detail = matches.get_shot_pose(
            connection, account_id, _match_id(id), shot_id, api.state.match_reads, estimation_mode,
        )
        if detail is None:
            raise HTTPException(404, _NOT_FOUND)
        return detail

    def get_point_motion(
        id: str, point_id: str, account_id: ApprovedAccount, connection: Database,
        estimation_mode: EstimationQuery = EstimationMode.BEST_ESTIMATE,
    ) -> PointMotion:
        """Read every player's body motion and the ball of one point for 3D replay."""
        motion = matches.get_point_motion(
            connection, account_id, _match_id(id), point_id, api.state.match_reads, estimation_mode,
        )
        if motion is None:
            raise HTTPException(404, _NOT_FOUND)
        return motion

    def get_shot_motions(
        id: str, query: Annotated[ShotMotionQuery, Query()], account_id: ApprovedAccount,
        connection: Database,
    ) -> ShotMotionSet:
        """Read one player's body motion around each contact of a stroke."""
        motions = matches.get_shot_motions(
            connection, account_id, _match_id(id), query, api.state.match_reads,
        )
        if motions is None:
            raise HTTPException(404, _NOT_FOUND)
        return motions

    def get_media(
        id: str,
        point_id: str,
        account_id: ApprovedAccount,
        signed: SignedAccount,
        connection: Database,
        estimation_mode: EstimationQuery = EstimationMode.BEST_ESTIMATE,
    ) -> PointPlayback:
        """Issue a playback URL for an authorized point with recorded media consent."""
        match_id = _match_id(id)
        media_files: MediaFiles | None = api.state.media_files
        point = matches.get_point(
            connection, account_id, match_id, point_id, api.state.match_reads,
            estimation_mode=estimation_mode, require_media=True, media_files=media_files,
        )
        if point is None:
            raise HTTPException(404, _NOT_FOUND)
        if media_files is not None and point.media.video_available:
            playback: PointPlayback = media_files.playback(
                match_id, point_id, account_id, signed[1], point.media, point.source,
            )
            return playback
        return PointPlayback(
            source=point.source,
            video_available=False, clip_id=point.media.clip_id, url=None, expires_at=None
        )

    def stream_point_video(
        grant: Annotated[_PlaybackGrant, Depends(_signed_playback)],
        connection: MediaDatabase,
    ) -> FileResponse:
        """Serve an authorized video directly, including byte ranges for browser playback."""
        _require_approved_session(connection, grant.account_id, grant.session_id)
        if not matches.can_stream_point(
            connection, grant.account_id, grant.match_id, grant.point_id
        ):
            raise HTTPException(404, _NOT_FOUND)
        media_files: MediaFiles = api.state.media_files
        path = media_files.file(grant.match_id, f"p-{grant.point_id}")
        if path is None:
            raise HTTPException(404, _NOT_FOUND)
        return FileResponse(path, media_type="video/mp4")

    api.add_exception_handler(SQLAlchemyError, database_error)
    api.add_exception_handler(ValueError, invalid_analytics)
    api.add_exception_handler(KeyError, invalid_analytics)
    api.add_exception_handler(matches.MetricsStaleError, metrics_stale)
    api.add_exception_handler(matches.MatchListUnavailableError, match_list_unavailable)
    api.add_middleware(BaseHTTPMiddleware, dispatch=private_responses)
    api.add_middleware(_MatchCompression)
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
        "/v0/matches/{id}/summary", get_match_summary, methods=["GET"], responses=detail_errors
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
    video_responses: dict[int | str, dict[str, Any]] = {
        200: {
            "content": {"video/mp4": {"schema": {"type": "string", "format": "binary"}}}
        },
        206: {"description": "Requested video byte range"},
        416: {"description": "Byte range outside the video"},
        **not_found,
        **match_errors,
    }
    for method in ("GET", "HEAD"):
        api.add_api_route(
            MEDIA_PATH,
            stream_point_video,
            methods=[method],
            response_class=FileResponse,
            responses=video_responses,
        )
    api.add_api_route(
        "/v0/matches/{id}/positions",
        get_positions,
        methods=["GET"],
        responses=detail_errors,
    )
    api.add_api_route(
        "/v0/matches/{id}/shot-poses", get_shot_poses, methods=["GET"], responses=detail_errors,
    )
    api.add_api_route(
        "/v0/matches/{id}/shot-poses/{shot_id}", get_shot_pose, methods=["GET"], responses=detail_errors,
    )
    api.add_api_route(
        "/v0/matches/{id}/shot-motions", get_shot_motions, methods=["GET"], responses=detail_errors,
    )
    api.add_api_route(
        "/v0/matches/{id}/points/{point_id}/motion", get_point_motion, methods=["GET"], responses=detail_errors,
    )
    return api


app = create_app()
