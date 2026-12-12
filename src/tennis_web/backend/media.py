"""Resolve locally published point videos and issue short-lived playback URLs."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from uuid import UUID

from src.tennis_web.backend.schemas import EstimationSource, PointMedia, PointPlayback
from src.tennis_web.backend.tokens import sign_token, verify_token

MEDIA_PATH = "/media/v0/matches/{id}/points/{point_id}/video"
_MEDIA_AUDIENCE = "tennis-web-media"
_POINT_ID = re.compile(r"p-([1-9][0-9]{0,18})")


def stored_point_id(point_id: str) -> int | None:
    match = _POINT_ID.fullmatch(point_id)
    if match is None or (value := int(match[1])) >= 2**63:
        return None
    return value


@dataclass(frozen=True)
class MediaFiles:
    root: Path
    origin: str
    secret: bytes

    @classmethod
    def from_environment(cls) -> MediaFiles | None:
        root = os.environ.get("TENNIS_WEB_MEDIA_ROOT")
        origin = os.environ.get("TENNIS_WEB_MEDIA_ORIGIN")
        secret = os.environ.get("TENNIS_WEB_MEDIA_SECRET")
        if root is None and origin is None and secret is None:
            return None
        if not root or not origin or not secret or len(secret.encode()) < 32:
            raise ValueError(
                "Set TENNIS_WEB_MEDIA_ROOT, TENNIS_WEB_MEDIA_ORIGIN and a 32-byte TENNIS_WEB_MEDIA_SECRET"
            )
        url = urlsplit(origin)
        loopback = url.scheme == "http" and url.hostname in {
            "localhost",
            "127.0.0.1",
            "::1",
        }
        if (
            (url.scheme != "https" and not loopback)
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.path not in {"", "/"}
            or url.query
            or url.fragment
            or any(character.isspace() for character in origin)
            or "\\" in origin
            or url.port == 0
        ):
            raise ValueError(
                "TENNIS_WEB_MEDIA_ORIGIN must be an HTTPS origin or an HTTP loopback origin"
            )
        directory = Path(root).resolve(strict=True)
        if not directory.is_dir():
            raise ValueError("TENNIS_WEB_MEDIA_ROOT must be a directory")
        return cls(directory, f"{url.scheme}://{url.netloc}", secret.encode())

    def file(self, match_id: int, point_id: str) -> Path | None:
        if stored_point_id(point_id) is None:
            return None
        match_root = self.root / f"m-{match_id}"
        candidate = match_root / f"{point_id}.mp4"
        # Only serve the operator's file for this exact point, within the configured root.
        if candidate.resolve() != candidate or not candidate.is_file():
            return None
        return candidate

    def playback(
        self,
        match_id: int,
        point_id: str,
        account_id: UUID,
        session_id: UUID,
        media: PointMedia,
        source: EstimationSource,
    ) -> PointPlayback:
        signed, expires = sign_token(
            {
                "aud": _MEDIA_AUDIENCE,
                "sub": str(account_id),
                "sid": str(session_id),
                "match": match_id,
                "point": point_id,
            },
            self.secret,
        )
        path = MEDIA_PATH.format(id=f"m-{match_id}", point_id=point_id)
        query = urlencode({"token": signed})
        return PointPlayback(
            source=source,
            video_available=True,
            clip_id=media.clip_id,
            url=f"{self.origin}{path}?{query}",
            expires_at=datetime.fromtimestamp(expires, UTC),
        )

    def verify(self, token: str, match_id: int, point_id: str) -> tuple[UUID, UUID]:
        claims = verify_token(token, self.secret, _MEDIA_AUDIENCE)
        if claims.get("match") != match_id or claims.get("point") != point_id:
            raise ValueError("Invalid playback scope")
        return UUID(claims["sub"]), UUID(claims["sid"])
