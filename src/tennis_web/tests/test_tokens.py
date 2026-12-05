from pathlib import Path

import pytest

from src.tennis_web.backend.tokens import (
    API_AUDIENCE,
    GOOGLE_AUDIENCE,
    api_secret,
    verify_token,
)

pytestmark = pytest.mark.unit

SECRET, SUBJECT, SESSION_ID, TOKEN = (
    Path(__file__)
    .with_name("server-token.txt")
    .read_text(encoding="utf-8")
    .splitlines()
)


def test_token_from_next_server_has_fixed_audience_and_expiration() -> None:
    key = api_secret(SECRET)
    claims = verify_token(TOKEN, key, API_AUDIENCE, now=1059)
    assert (claims["sub"], claims["sid"]) == (SUBJECT, SESSION_ID)
    with pytest.raises(ValueError, match="Invalid server token"):
        verify_token(TOKEN, key, GOOGLE_AUDIENCE, now=1059)
    with pytest.raises(ValueError, match="Invalid server token"):
        verify_token(TOKEN, key, API_AUDIENCE, now=1060)
    with pytest.raises(ValueError, match="Invalid server token"):
        verify_token(TOKEN, key, API_AUDIENCE, now=999)
    with pytest.raises(ValueError, match="Invalid server token"):
        verify_token(TOKEN, bytes(32), API_AUDIENCE, now=1059)
    with pytest.raises(ValueError, match="TENNIS_WEB_API_SECRET"):
        api_secret("")
