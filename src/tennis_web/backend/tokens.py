"""Verify short-lived assertions from the Next.js server."""

from __future__ import annotations

import base64
import json
import re
import time
from collections.abc import Mapping
from hmac import compare_digest, digest
from typing import Any

TOKEN_SECRET_ENV = "TENNIS_WEB_API_SECRET"
API_AUDIENCE = "tennis-web-api"
GOOGLE_AUDIENCE = "tennis-web-google"
GOOGLE_LOGIN_AUDIENCE = "tennis-web-google-login"
_MAX_LIFETIME_SECONDS = 60
_TOKEN = re.compile(r"v1\.([A-Za-z0-9_-]+)\.([A-Za-z0-9_-]{43})")


def api_secret(value: str | None) -> bytes:
    secret = (value or "").encode()
    if len(secret) < 32:
        raise ValueError(f"Set {TOKEN_SECRET_ENV} to a secret of at least 32 bytes")
    return secret


def sign_token(claims: Mapping[str, object], secret: bytes) -> tuple[str, int]:
    issued = int(time.time())
    expires = issued + _MAX_LIFETIME_SECONDS
    payload = json.dumps({**claims, "iat": issued, "exp": expires}).encode()
    signed = b"v1." + base64.urlsafe_b64encode(payload).rstrip(b"=")
    signature = base64.urlsafe_b64encode(digest(secret, signed, "sha256")).rstrip(b"=")
    return (signed + b"." + signature).decode("ascii"), expires


def verify_token(
    token: str, secret: bytes, audience: str, *, now: int | None = None
) -> dict[str, Any]:
    invalid = ValueError("Invalid server token")
    encoded = _TOKEN.fullmatch(token) if len(token) <= 4096 else None
    if encoded is None:
        raise invalid
    signed = f"v1.{encoded[1]}".encode("ascii")
    signature = base64.urlsafe_b64encode(digest(secret, signed, "sha256")).rstrip(b"=")
    if not compare_digest(signature, encoded[2].encode("ascii")):
        raise invalid
    try:
        claims = json.loads(
            base64.urlsafe_b64decode(encoded[1] + "=" * (-len(encoded[1]) % 4))
        )
    except ValueError:
        raise invalid from None
    if not isinstance(claims, dict) or claims.get("aud") != audience:
        raise invalid
    issued, expires = claims.get("iat"), claims.get("exp")
    subject = claims.get("sub")
    current = int(time.time()) if now is None else now
    if (
        type(issued) is not int
        or type(expires) is not int
        or not issued <= current < expires <= issued + _MAX_LIFETIME_SECONDS
        or not isinstance(subject, str)
        or not subject.strip()
        or len(subject) > 255
    ):
        raise invalid
    return claims
