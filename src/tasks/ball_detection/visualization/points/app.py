"""Local-only HTTP interface for point editing. No writes to the source store."""

from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from fractions import Fraction
from pathlib import Path
from threading import Event, Lock
from typing import Any, BinaryIO

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src.tasks.base.visualization.detection.web import STATIC as PLAYER

from .catalog import Catalog, Entry, Recording
from .export import archive
from .media import Movie, download, fingerprint
from .review import Conflict, Edit, Journal
from .seek import SeekWorker

LOG = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"


class Editor:
    def __init__(self, catalog: Catalog, root: Path, fetch: bool) -> None:
        self.catalog = catalog
        self.journal = Journal(catalog, root)
        self.fetch = fetch
        self.locks = {k: Lock() for k in catalog.groups}
        self.lock = Lock()
        self.cache: OrderedDict[str, Recording] = OrderedDict()
        self.errors: dict[str, str] = {}
        self.downloading = Lock()

    def entry(self, key: str) -> Entry:
        if key not in self.catalog.entries:
            raise HTTPException(404, "クリップが見つかりません")
        return self.catalog.entries[key]

    def load(self, e: Entry, *, retry: bool = False) -> Recording:
        with self.locks[e.recording]:
            path = self.catalog.sources / f"{e.recording}.mp4"
            with self.lock:
                old = self.cache.get(e.recording)
                if old and not retry:
                    if old.movie:
                        if path.exists() and old.movie.signature == fingerprint(path):
                            self.cache.move_to_end(e.recording)
                            return old
                    elif not path.exists() or e.recording in self.errors:
                        self.cache.move_to_end(e.recording)
                        return old
            self.errors.pop(e.recording, None)
            rec = None
            if path.is_file() and e.digest:
                try:
                    rec = Recording(self.catalog, e.recording, Movie(path, e.digest))
                except (OSError, ValueError, IndexError) as error:
                    LOG.warning(
                        "Source verification failed for %s: %s", e.recording, error
                    )
                    self.errors[e.recording] = f"元動画を使用できません。{error}"
            elif not e.digest:
                self.errors[e.recording] = (
                    "元動画の照合用ハッシュがありません。source-index.json を確認してください。"
                )
            if rec is None:
                rec = Recording(self.catalog, e.recording, None)
            with self.lock:
                self.cache[e.recording] = rec
                self.cache.move_to_end(e.recording)
                if len(self.cache) > 4:
                    self.cache.popitem(last=False)
            return rec

    def acquire(self, e: Entry) -> None:
        if not self.fetch or not e.digest or e.new:
            raise ValueError("この候補の取得は有効に設定されていません")
        if not self.downloading.acquire(blocking=False):
            raise Conflict("他の取得が進行中です")
        try:
            c = self.catalog.store.metadata(e.key)
            download(
                e.recording,
                self.catalog.sources,
                e.digest,
                c.native_size,
                float(Fraction(c.fps)),
            )
            self.load(e, retry=True)
            if e.recording in self.errors:
                raise ValueError(self.errors[e.recording])
        finally:
            self.downloading.release()


def chunks(stream: BinaryIO) -> Iterator[bytes]:
    with stream:
        while data := stream.read(256 * 1024):
            yield data


def create_app(data: Path, root: Path, *, fetch: bool = False) -> FastAPI:
    editor = Editor(Catalog(data, root), root, fetch)
    worker = SeekWorker()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            worker.close()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
    )

    @app.middleware("http")
    async def local_only(request: Request, call_next: Any) -> Response:
        if request.method != "GET":
            origin = request.headers.get("origin")
            if request.headers.get("X-Point-Editor") != "1" or (
                origin and origin != str(request.base_url).rstrip("/")
            ):
                return JSONResponse(
                    {"detail": "この画面からのみ保存できます"}, status_code=403
                )
        response: Response = await call_next(request)
        response.headers["X-Frame-Options"] = "DENY"
        if request.url.path != "/api/image":
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(ValueError)
    def invalid(request: Request, error: ValueError) -> Response:
        return JSONResponse(
            {"detail": str(error)},
            status_code=409 if isinstance(error, Conflict) else 422,
        )

    @app.get("/")
    def page() -> Response:
        return FileResponse(STATIC / "index.html")

    @app.get("/shared/{name}")
    def shared(name: str) -> Response:
        if name not in {"playback.mjs", "icons.mjs"}:
            raise HTTPException(404)
        return FileResponse(PLAYER / name, media_type="text/javascript")

    @app.get("/api/list")
    def listing() -> dict[str, Any]:
        return dict(
            items=editor.journal.overview(editor.catalog),
            digest=editor.catalog.store.digest,
        )

    @app.get("/api/open")
    def open_scene(scene: str, retry: bool = False) -> dict[str, Any]:
        e = editor.entry(scene)
        rec = editor.load(e, retry=retry)
        worker.focus(rec.seek, rec.windows[e.key].first)
        return dict(
            **rec.payload(e.key),
            doc=editor.journal.read(e),
            issue=editor.errors.get(e.recording),
            canFetch=bool(editor.fetch and not e.new and e.digest),
        )

    @app.get("/api/seek-status")
    def seek_status(scene: str) -> dict[str, int | str]:
        rec = editor.load(editor.entry(scene))
        return rec.seek.status() if rec.seek else {}

    @app.get("/api/image")
    async def image(scene: str, frame: int, request: Request) -> Response:
        cancelled = Event()

        def read() -> bytes:
            rec = editor.load(editor.entry(scene))
            return rec.image(frame, rec.windows[scene], cancelled)

        task = asyncio.create_task(asyncio.to_thread(read))
        try:
            while not task.done():
                done, _ = await asyncio.wait({task}, timeout=0.04)
                if not done and await request.is_disconnected():
                    cancelled.set()
            payload = task.result()
        except InterruptedError:
            if not cancelled.is_set():
                raise
            return Response(status_code=204)
        finally:
            cancelled.set()
            if not task.done():
                task.cancel()
        return Response(
            payload,
            media_type="image/jpeg",
            headers={"Cache-Control": "private, max-age=600"},
        )

    @app.post("/api/acquire")
    def acquire(scene: str) -> dict[str, bool]:
        editor.acquire(editor.entry(scene))
        return {"ready": True}

    @app.put("/api/edit")
    def change(scene: str, edit: Edit) -> dict[str, Any]:
        e = editor.entry(scene)
        doc = editor.journal.save(e, edit, editor.load(e))
        result: dict[str, Any] = doc.model_dump()
        return result

    @app.get("/api/export")
    def export(scene: str, pid: str, revision: int, pending: bool = False) -> Response:
        e = editor.entry(scene)
        doc = editor.journal.read(e)
        if doc.revision != revision:
            raise Conflict("保存内容が変わっています。再読み込みしてください")
        point = next((p for p in doc.points if p.id == pid), None)
        if point is None:
            raise HTTPException(404, "ポイントがありません")
        stream = archive(editor.load(e), doc, point, pending_only=pending)
        tag = "pending" if pending else "point"
        return StreamingResponse(
            chunks(stream),
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{tag}-{e.recording}-{pid}.zip"'
            },
        )

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
