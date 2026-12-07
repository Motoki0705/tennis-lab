"""Issue test assertions and run the HTTP app against isolated Web schemas."""

from __future__ import annotations

import json
import time
from base64 import urlsafe_b64encode
from collections.abc import Iterator
from contextlib import contextmanager
from hmac import digest
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import Engine

from src.tennis_web.backend.access_store import WEB_SCHEMA
from src.tennis_web.backend.admin.__main__ import main as web_admin
from src.tennis_web.backend.app import create_app
from src.tennis_web.backend.match_list import registered_c16
from src.tennis_web.backend.matches import publish_match_list

SECRET = "example integration-test signing key"
GOOGLE_AUDIENCE = "tennis-web-google"
LOGIN_AUDIENCE = "tennis-web-google-login"
EMAIL = "player@example.test"


def token(
    subject: str,
    audience: str = "tennis-web-api",
    *,
    sid: str | None = None,
    issued_delta: int = 0,
) -> str:
    now = int(time.time()) + issued_delta
    claims: dict[str, object] = {
        "aud": audience,
        "sub": subject,
        "iat": now,
        "exp": now + 60,
    }
    if audience == GOOGLE_AUDIENCE:
        claims.update(email=EMAIL, name="Fixture Player")
    if sid is not None:
        claims["sid"] = sid
    encoded = urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=")
    message = b"v1." + encoded
    signature = urlsafe_b64encode(digest(SECRET.encode(), message, "sha256")).rstrip(
        b"="
    )
    return (message + b"." + signature).decode()


def bearer(signed: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {signed}"}


def sign_in(client: TestClient, subject: str) -> str:
    response = client.post(
        "/v0/sessions", headers=bearer(token(subject, LOGIN_AUDIENCE))
    )
    assert response.status_code == 201, response.text
    session_id: str = response.json()["id"]
    return session_id


@contextmanager
def web_client(postgres_db: Engine) -> Iterator[tuple[TestClient, str]]:
    schema = f"tennis_web_test_{uuid4().hex}"
    assert web_admin(["db", "upgrade"], url=postgres_db.url, schema=schema) == 0
    try:
        with (
            postgres_db.connect().execution_options(
                isolation_level="REPEATABLE READ",
                schema_translate_map={WEB_SCHEMA: schema},
            ) as connection,
            connection.begin(),
        ):
            publish_match_list(connection, registered_c16(), None)
        with TestClient(
            create_app(
                postgres_db.url,
                request_url=postgres_db.url,
                token_secret=SECRET,
                web_schema=schema,
            )
        ) as client:
            yield client, schema
    finally:
        assert web_admin(["db", "downgrade"], url=postgres_db.url, schema=schema) == 0


def approve_for_matches(
    client: TestClient,
    db: Engine,
    schema: str,
    match_ids: list[int],
    *,
    subject: str = "reader",
) -> str:
    session_id = sign_in(client, subject)
    response = client.post(
        "/v0/account/requests",
        headers=bearer(token(subject, GOOGLE_AUDIENCE, sid=session_id)),
    )
    assert response.status_code == 200, response.text
    account_id: str = response.json()["id"]
    assert (
        web_admin(
            ["approve", account_id, "--by", "test-operator"], url=db.url, schema=schema
        )
        == 0
    )
    for match_id in match_ids:
        assert (
            web_admin(
                ["grant-match", account_id, str(match_id)], url=db.url, schema=schema
            )
            == 0
        )
    client.headers.update(bearer(token(account_id, sid=session_id)))
    return account_id
