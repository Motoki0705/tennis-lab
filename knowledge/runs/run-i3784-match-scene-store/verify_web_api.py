"""Run the match acceptance CLI with temporary access in an isolated test database."""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

from scripts.tennis_web import verify_match
from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_web.backend.access_store import WEB_SCHEMA
from src.tennis_web.backend.admin.__main__ import main as web_admin
from src.tennis_web.backend.tokens import TOKEN_SECRET_ENV
from src.tennis_web.tests.api_support import SECRET, approve_for_matches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("statistics", type=Path)
    parser.add_argument("match", type=Path)
    args = parser.parse_args()
    statistics = json.loads(args.statistics.read_bytes())
    match_id = statistics["match_context_id"]
    os.environ["TENNIS_WEB_DATABASE_URL"] = os.environ["DATABASE_URL"]
    os.environ["TENNIS_WEB_REQUEST_DATABASE_URL"] = os.environ["DATABASE_URL"]
    os.environ[TOKEN_SECRET_ENV] = SECRET
    engine = analytics_engine()
    try:
        with redirect_stdout(sys.stderr), TestClient(verify_match.app) as client:
            account_id = approve_for_matches(
                client, engine, WEB_SCHEMA, [match_id], subject=uuid4().hex,
            )
            assertion = client.headers["Authorization"].removeprefix("Bearer ")
            assert web_admin(
                ["media-consent", account_id, str(match_id), "grant", "--by", "local-verification"],
                url=engine.url,
            ) == 0
        os.environ["TENNIS_WEB_VERIFY_TOKEN"] = assertion
        sys.argv = ["verify_match", str(args.statistics), "--match-directory", str(args.match)]
        verify_match.main()
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
