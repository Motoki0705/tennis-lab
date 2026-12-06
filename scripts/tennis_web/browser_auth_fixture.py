"""Run the browser tests' local API in a disposable Web schema."""

import os
import re
import signal
from collections import Counter
from types import FrameType

import uvicorn
from fastapi import Request, Response
from fastapi.responses import JSONResponse
from sqlalchemy.engine import make_url
from starlette.middleware.base import RequestResponseEndpoint

from src.tennis_web.backend.admin.__main__ import main as web_admin
from src.tennis_web.backend.app import create_app
from src.tennis_web.backend.schemas import MatchSummary


def _stop(signum: int, frame: FrameType | None) -> None:
    raise SystemExit(0)


def main() -> None:
    url = make_url(os.environ["TENNIS_WEB_BROWSER_DATABASE_URL"])
    if (
        url.host not in {"localhost", "127.0.0.1", "::1"}
        or url.database != "tennis_web_dev"
    ):
        raise ValueError("Browser tests require the local tennis_web_dev database")
    schema = os.environ["TENNIS_WEB_BROWSER_SCHEMA"]
    if not re.fullmatch(r"tennis_web_browser_[0-9a-f]{32}", schema):
        raise ValueError("Use a disposable browser test schema")
    if web_admin(["db", "upgrade"], url=url, schema=schema) != 0:
        raise RuntimeError("Could not create the browser test schema")
    try:
        api = create_app(url, request_url=url, web_schema=schema)
        match_requests: Counter[str] = Counter()
        stale_path: str | None = None
        summary_overrides: dict[str, MatchSummary] = {}

        @api.middleware("http")
        async def count_match_requests(
            request: Request, call_next: RequestResponseEndpoint
        ) -> Response:
            path = request.url.path
            if path.startswith("/v0/matches"):
                match_requests[path] += 1
            if path == stale_path:
                return JSONResponse(
                    status_code=409, content={"detail": "metrics_stale"},
                    headers={"Cache-Control": "private, no-store"},
                )
            response = await call_next(request)
            if response.status_code == 200 and path in summary_overrides:
                return JSONResponse(
                    summary_overrides[path].model_dump(mode="json", by_alias=True),
                    headers={"Cache-Control": "private, no-store"},
                )
            return response

        @api.get("/browser-fixture/match-requests")
        async def tally(path: str | None = None) -> int:
            return match_requests.total() if path is None else match_requests[path]

        @api.post("/browser-fixture/metrics-stale")
        async def simulate_stale(match_id: int, enabled: bool) -> None:
            nonlocal stale_path
            stale_path = f"/v0/matches/m-{match_id}" if enabled else None

        @api.post("/browser-fixture/match-summary")
        async def override_summary(match_id: int, summary: MatchSummary | None = None) -> None:
            path = f"/v0/matches/m-{match_id}/summary"
            if summary is None:
                summary_overrides.pop(path, None)
            else:
                summary_overrides[path] = summary

        # uvicorn shuts down on SIGTERM and then re-raises it to the previous handler;
        # exiting through SystemExit (not the default handler) lets the schema be removed.
        signal.signal(signal.SIGTERM, _stop)
        uvicorn.run(api, host="127.0.0.1", port=3541, access_log=False)
    finally:
        if web_admin(["db", "downgrade"], url=url, schema=schema) != 0:
            raise RuntimeError("Could not remove the browser test schema")


if __name__ == "__main__":
    main()
