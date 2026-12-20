"""Serve one point review session on the local loopback interface."""

from __future__ import annotations

import argparse
import socket
import sys
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, Response
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match
from src.tennis_scene.analytics.point_outcome.ground_truth import (
    ClipTimeline,
    annotated_clip_timeline,
    compose_match_ground_truth,
)
from src.tennis_scene.match_layout import MatchLayout, match_lock
from src.tennis_scene.point_outcomes import (
    MatchPointOutcomes,
    PointOutcomeReview,
    ReviewRound,
    read_match_point_outcomes,
)
from src.utils.checksum import FileIntegrityError
from src.utils.io import sync_directory, write_json_atomic

from . import PAGE_SCRIPT, page_script, prepare_review

DEFAULT_REVIEW_PORT = 8905
_HEADERS = {"Cache-Control": "no-store"}
_EDITABLE = frozenset(
    {
        "terminal_cause",
        "cause_detail",
        "undetermined_reason",
        "deciding_contact_event_id",
        "deciding_contact_side",
        "terminal_event_id",
        "terminal_frame",
        "terminal_time_s",
        "confidence",
        "rationale",
    }
)


def _port(value: str) -> int:
    port = int(value)
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError("Choose a review port between 0 and 65535")
    return port


def add_review_port_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--review-port",
        type=_port,
        help=f"Local point outcome review port (default {DEFAULT_REVIEW_PORT}, 0 lets the OS choose)",
    )


def _save_review(
    layout: MatchLayout,
    outcome: MatchPointOutcomes,
    timelines: tuple[ClipTimeline, ...],
    names: tuple[str, ...],
    body: bytes,
) -> None:
    new_round = ReviewRound.model_validate_json(body)
    points = new_round.points
    submitted = {entry.clip_name for entry in points}
    if missing := set(names) - submitted:
        raise ValueError(
            "Review all shown clips. Missing: " + ", ".join(sorted(missing))
        )
    if submitted - set(names):
        raise ValueError("The review contains clips outside this session")

    with match_lock(layout):
        current = read_match_point_outcomes(layout, allow_missing_review=True)
        if (
            current.review.canonical_bytes() != outcome.review.canonical_bytes()
            or current.annotation_digests() != outcome.annotation_digests()
        ):
            raise ValueError("The review inputs changed. Restart the review command")
        review = PointOutcomeReview(
            schema_version=current.review.schema_version,
            match_id=current.review.match_id,
            created_by=current.review.created_by,
            rounds=[*current.review.rounds, new_round],
        )
        composed = current.apply_review(review)
        for entry in points:
            clip_id = layout.clip_id(entry.clip_name)
            before, after = current.points[clip_id], composed.points[clip_id]
            if entry.reviewed is not None or entry.changes.keys() - _EDITABLE:
                raise ValueError(
                    f"{entry.clip_name}: the review changes fields outside this page"
                )
            if before.get("review_conflict"):
                raise ValueError(
                    f"{entry.clip_name}: reconcile the point outcome with the score"
                )
            if (before["terminal_cause"] == "double_fault") != (
                after["terminal_cause"] == "double_fault"
            ):
                raise ValueError(
                    f"{entry.clip_name}: changing a double fault requires reviewing the serve attempts"
                )
        compose_match_ground_truth(
            layout, composed, timelines, check_score_binding=False
        )
        path = layout.point_outcome_review_json
        write_json_atomic(path, review.model_dump(mode="json"), create_parents=False)
        sync_directory(path.parent)


def serve_review(
    layout: MatchLayout,
    outcome: MatchPointOutcomes,
    names: tuple[str, ...],
    *,
    port: int = DEFAULT_REVIEW_PORT,
    on_wait: Callable[[bool], None] | None = None,
) -> None:
    """Wait for one valid submission, then release the port and review media."""
    if (
        not names
        or len(set(names)) != len(names)
        or set(names) - set(layout.clip_names())
    ):
        raise ValueError("Review selection must contain distinct registered clips")
    if not 0 <= port <= 65535:
        raise ValueError("Choose a review port between 0 and 65535")

    with (
        socket.socket() as listener,
        TemporaryDirectory(prefix="point-outcome-review-") as temporary,
    ):
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind(("127.0.0.1", port))
        except OSError as error:
            raise OSError(
                f"Cannot bind point review to 127.0.0.1:{port}: {error.strerror}. Choose --review-port"
            ) from error
        url = f"http://localhost:{listener.getsockname()[1]}/"
        directory = Path(temporary)
        release = read_annotated_match(layout.root)
        timelines = tuple(annotated_clip_timeline(clip) for clip in release.clips)
        page = prepare_review(
            layout, outcome, directory, names,
            {timeline.clip_id: timeline for timeline in timelines},
        )
        script = page_script()
        videos = {f"{name}.mp4" for name in names}
        app = FastAPI(openapi_url=None)
        app.add_middleware(
            TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"]
        )
        server = uvicorn.Server(
            uvicorn.Config(
                app,
                access_log=False,
                log_config=None,
                proxy_headers=False,
                timeout_graceful_shutdown=5,
            )
        )
        saved = False

        def index() -> HTMLResponse:
            return HTMLResponse(page, headers=_HEADERS)

        def page_module() -> Response:
            return Response(script, media_type="text/javascript", headers=_HEADERS)

        def video(video_name: str) -> FileResponse:
            if video_name not in videos:
                raise HTTPException(404)
            return FileResponse(
                directory / video_name, media_type="video/mp4", headers=_HEADERS
            )

        async def save(request: Request) -> dict[str, str]:
            nonlocal saved
            origin = request.headers.get("origin")
            if origin is not None and origin != f"http://{request.headers.get('host')}":
                raise HTTPException(403, "Cross-origin review saves are forbidden")
            if (
                request.headers.get("content-type", "").partition(";")[0].strip()
                != "application/json"
            ):
                raise HTTPException(415, "Send the review as application/json")
            try:
                await run_in_threadpool(
                    _save_review,
                    layout,
                    outcome,
                    timelines,
                    names,
                    await request.body(),
                )
            except (ValueError, FileIntegrityError) as error:
                raise HTTPException(400, str(error)) from error
            except OSError as error:
                raise HTTPException(
                    500, f"Could not save the review: {error}"
                ) from error
            saved = True
            server.should_exit = True
            return {
                "message": "レビューを保存しました。端末に戻って進捗を確認してください。"
            }

        app.add_api_route("/", index, methods=["GET"])
        app.add_api_route(f"/{PAGE_SCRIPT}", page_module, methods=["GET"])
        app.add_api_route("/{video_name}", video, methods=["GET"])
        app.add_api_route("/review", save, methods=["POST"])
        listener.listen()
        if on_wait is not None:
            on_wait(True)
        try:
            print(
                f"ポイント終了原因のレビューを開いてください。 {url}",
                file=sys.stderr,
                flush=True,
            )
            print(
                "表示された全クリップで「合っている」か「違う」（訂正）を選び、"
                "「レビューを保存」を押してください。保存後にコマンドが続行します。",
                file=sys.stderr,
                flush=True,
            )
            server.run(sockets=[listener])
        finally:
            if on_wait is not None:
                on_wait(False)
        if not saved:
            raise OSError("The point review server stopped before saving")
