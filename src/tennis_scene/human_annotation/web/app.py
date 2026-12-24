"""Loopback-only HTTP API, ranged video delivery, exact frames and sound."""

from __future__ import annotations

import secrets
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from anyio import create_task_group
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.middleware.base import RequestResponseEndpoint
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import ClientDisconnect
from starlette.types import Message, Receive, Scope, Send

from src.tennis_scene.configuration.human_annotation import HumanAnnotationRuntimeConfig
from src.tennis_scene.human_annotation.export import ExportSettings
from src.tennis_scene.human_annotation.initialization import StartupNotice
from src.tennis_scene.human_annotation.project import HumanAnnotationProject
from src.tennis_scene.human_annotation.score_csv import export_scores
from src.tennis_scene.human_annotation.sources import PreviewSource
from src.tennis_scene.human_annotation.web.audio import AudioLibrary, AudioSource
from src.tennis_scene.human_annotation.web.jobs import JobRequest, Jobs
from src.tennis_scene.human_annotation.web.review import review_catalog
from src.tennis_scene.human_annotation.web.service import (
    Edit,
    Editor,
    EditPreview,
    RevisionConflict,
)
from src.utils.video import VideoReadError

STATIC = Path(__file__).parent / "static"
STATIC_TYPES = {
    ".css": "text/css",
    ".html": "text/html",
    ".js": "text/javascript",
}
SESSION_HEADER = "X-Annotation-Session"
REQUEST_HEADER = "X-Annotation-Request"


def _load_page() -> dict[str, tuple[bytes, str]]:
    """Read every page file once.

    A checkout can be updated while a server runs. Serving the files from memory
    keeps the page and this API at one version until the server is restarted.
    """
    return {
        path.name: (path.read_bytes(), STATIC_TYPES[path.suffix])
        for path in STATIC.iterdir()
        if path.suffix in STATIC_TYPES
    }


class _RepeatedRequests:
    """Carry out a request once and give the same answer when it is sent again.

    A page sends a request again when no answer arrives, without knowing
    whether the first one was lost or is still being worked on.
    """

    KEPT = 20

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._answers: dict[str, dict[str, Any]] = {}

    def once(
        self, request: Request, act: Callable[[], dict[str, Any]]
    ) -> dict[str, Any]:
        name = request.headers.get(REQUEST_HEADER)
        if name is None:
            return act()
        with self._lock:
            if name not in self._answers:
                self._answers[name] = act()
                while len(self._answers) > self.KEPT:
                    del self._answers[next(iter(self._answers))]
            return self._answers[name]


class _VideoFileResponse(FileResponse):
    """Stop reading a video range once the browser closes the connection."""

    # Every chunk is one more turn of the event loop that also delivers the
    # pictures. Large ones take a quarter of its time for the same video.
    chunk_size = 1024 * 1024

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        disconnected = False

        async def watch_disconnect() -> None:
            nonlocal disconnected
            while (await receive())["type"] != "http.disconnect":
                pass
            disconnected = True

        async def send_until_disconnected(message: Message) -> None:
            # Forward the headers through the middleware, then let FileResponse
            # unwind its file context on disconnect, including the async close.
            if disconnected and message["type"] == "http.response.body":
                raise ClientDisconnect
            await send(message)

        async with create_task_group() as group:
            group.start_soon(watch_disconnect)
            try:
                await super().__call__(scope, receive, send_until_disconnected)
            except ClientDisconnect:
                pass
            finally:
                group.cancel_scope.cancel()


def create_app(
    runtime: HumanAnnotationRuntimeConfig,
    project: HumanAnnotationProject,
    *,
    startup_notice: StartupNotice | None = None,
    read_only: bool = False,
) -> FastAPI:
    sources: list[PreviewSource] = []
    try:
        for source in project.sources:
            sources.append(
                PreviewSource(
                    source.path,
                    tile_width=runtime.gui.tile_width,
                    cache_frames=runtime.gui.cache_frames,
                    seek_grab_threshold=runtime.gui.seek_grab_threshold,
                )
            )
        editor = Editor(
            project,
            [source.info for source in sources],
            runtime.export.layout,
            read_only=read_only,
        )
    except Exception:
        for preview in sources:
            preview.close()
        raise
    settings = runtime.export
    page = _load_page()
    # Revisions restart at zero with the server, so a page also has to know
    # which server it was loaded from before it may write.
    session = secrets.token_hex(8)
    repeated = _RepeatedRequests()
    # A read-only review leaves the disk alone, including the sound cache.
    audio = (
        None
        if read_only
        else AudioLibrary(
            [
                AudioSource(
                    source.camera_id,
                    source.path,
                    preview.info.frame_count / preview.info.fps,
                )
                for source, preview in zip(project.sources, sources, strict=True)
            ],
            runtime.audio_sync,
            runtime.audio_cache_dir,
        )
    )
    jobs = Jobs(
        editor,
        ExportSettings(
            output_dir=settings.layout.root,
            fps=settings.fps,
            width=settings.width,
            height=settings.height,
            crf=settings.crf,
            overwrite=settings.overwrite,
        ),
        audio,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if audio is not None:
            audio.start()
        try:
            yield
        finally:
            if audio is not None:
                audio.close()
            jobs.close()
            for source in sources:
                source.close()

    app = FastAPI(title="Tennis Human Annotation", lifespan=lifespan)
    app.state.editor = editor
    app.state.jobs = jobs
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"],
    )

    async def same_origin(
        request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        if read_only and request.method not in {"GET", "HEAD"}:
            return JSONResponse(
                {
                    "detail": "読取専用レビューでは変更・同期計算・書き出しを実行できません。"
                },
                status_code=403,
            )
        origin = request.headers.get("origin")
        if request.method != "GET" and origin:
            parsed = urlsplit(origin)
            if (
                parsed.netloc != request.headers.get("host")
                or parsed.scheme != request.url.scheme
            ):
                return JSONResponse(
                    {"detail": "Cross-origin writes are forbidden"}, status_code=403
                )
        if request.headers.get(SESSION_HEADER, session) != session:
            return JSONResponse(
                {
                    "detail": "サーバーが起動し直されています。最新の内容を読み直してから、もう一度操作してください。"
                },
                status_code=409,
            )
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        return response

    async def value_error(request: Request, error: Exception) -> JSONResponse:
        return JSONResponse(
            {"detail": str(error)},
            status_code=409 if isinstance(error, RevisionConflict) else 400,
        )

    async def key_error(request: Request, error: Exception) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=404)

    async def io_error(request: Request, error: Exception) -> JSONResponse:
        return JSONResponse(
            {"detail": f"ファイル操作に失敗しました: {error}"}, status_code=500
        )

    def static(name: str) -> Response:
        if name not in page:
            raise HTTPException(404)
        content, media_type = page[name]
        return Response(content, media_type=media_type)

    def index() -> Response:
        return static("index.html")

    def get_startup_notice() -> dict[str, Any] | None:
        return asdict(startup_notice) if startup_notice is not None else None

    def snapshot() -> dict[str, Any]:
        return {**editor.snapshot(), "session": session}

    def get_review(revision: int) -> dict[str, Any]:
        with editor.lock:
            editor.check_revision(revision)
            saved, digest = editor.project, editor.digest
        # An edit replaces the project, so this one stays as it is meanwhile.
        result: dict[str, Any] = review_catalog(
            saved, editor.infos, editor.layout, digest
        )
        return result

    def edit(operation: Edit, request: Request) -> dict[str, Any]:
        return repeated.once(
            request, lambda: {**editor.edit(operation), "session": session}
        )

    def preview_edit(request: Edit) -> EditPreview:
        return editor.preview(request)

    def score_csv(revision: int) -> Response:
        with editor.lock:
            editor.check_revision(revision)
            return Response(
                export_scores(editor.project),
                media_type="text/csv",
                headers={
                    "Content-Disposition": f'attachment; filename="{editor.project.match_id}-scores.csv"'
                },
            )

    def media(camera: int) -> FileResponse:
        if not 0 <= camera < len(sources):
            raise HTTPException(404, "Camera not found")
        return _VideoFileResponse(sources[camera].video_path)

    def frame(camera: int, index: int) -> Response:
        """One exact source frame, for browsers that cannot show it themselves."""
        if not 0 <= camera < len(sources):
            raise HTTPException(404, "Camera not found")
        if not 0 <= index < sources[camera].info.frame_count:
            raise HTTPException(404, "Frame not found")
        try:
            picture = sources[camera].get_jpeg(index)
        except VideoReadError as error:
            raise HTTPException(500, f"コマ {index} を取り出せませんでした") from error
        return Response(picture, media_type="image/jpeg")

    def get_audio() -> dict[str, Any] | None:
        return None if audio is None else audio.snapshot()

    def get_sound(camera: int) -> Response:
        if audio is None or not 0 <= camera < len(sources):
            raise HTTPException(404, "Camera not found")
        drawing = audio.drawing(camera)
        if drawing is None:
            raise HTTPException(404, "The sound has not been read")
        return Response(drawing, media_type="application/octet-stream")

    def start_job(job: JobRequest, request: Request) -> dict[str, Any]:
        return repeated.once(request, lambda: jobs.start(job))

    def get_job() -> dict[str, Any]:
        result: dict[str, Any] = jobs.snapshot()
        return result

    def cancel_job() -> dict[str, Any]:
        result: dict[str, Any] = jobs.cancel()
        return result

    app.middleware("http")(same_origin)
    app.add_exception_handler(ValueError, value_error)
    app.add_exception_handler(KeyError, key_error)
    app.add_exception_handler(OSError, io_error)
    app.add_api_route("/", index, methods=["GET"])
    app.add_api_route("/static/{name}", static, methods=["GET"])
    app.add_api_route("/api/startup-notice", get_startup_notice, methods=["GET"])
    app.add_api_route("/api/project", snapshot, methods=["GET"])
    app.add_api_route("/api/review", get_review, methods=["GET"])
    app.add_api_route("/api/edit", edit, methods=["POST"])
    app.add_api_route("/api/edit/preview", preview_edit, methods=["POST"])
    app.add_api_route("/api/score-csv", score_csv, methods=["GET"])
    app.add_api_route("/api/media/{camera}", media, methods=["GET"])
    app.add_api_route("/api/frame/{camera}/{index}", frame, methods=["GET"])
    app.add_api_route("/api/audio", get_audio, methods=["GET"])
    app.add_api_route("/api/audio/{camera}", get_sound, methods=["GET"])
    app.add_api_route("/api/jobs", start_job, methods=["POST"])
    app.add_api_route("/api/jobs", get_job, methods=["GET"])
    app.add_api_route("/api/jobs/cancel", cancel_job, methods=["POST"])
    return app
