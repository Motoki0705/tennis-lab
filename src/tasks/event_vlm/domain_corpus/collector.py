"""Collect anonymous HTML/PDF after reviewing terms and checking robots.txt."""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from email.message import Message
from email.utils import parsedate_to_datetime
from hashlib import sha256
from http.client import HTTPException
from io import BytesIO
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from protego import Protego
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from src.utils.io import write_json_atomic

from .schemas import (
    BlockedStatus,
    MediaType,
    RawArtifact,
    RobotsCheck,
    SourceCandidate,
    SourceRecord,
)
from .store import CorpusStore, exclusive_file

USER_AGENT = "CorpusCollector/1.0"
_ROBOTS_LIMIT = 512 * 1024
_DOCUMENT_LIMIT = 32 * 1024 * 1024


@dataclass(frozen=True)
class Response:
    status: int
    headers: Mapping[str, str]
    body: bytes

    def header(self, name: str) -> str:
        return self.headers.get(name.lower(), "")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


def _get(url: str, max_bytes: int) -> Response:
    opener = build_opener(_NoRedirect())
    request = Request(url, headers={"User-Agent": USER_AGENT})
    try:
        stream = opener.open(request, timeout=10)
    except HTTPError as exc:
        stream = exc
    with stream:
        status = stream.getcode()
        # For documents call sites only need the status on refusal or redirection.
        read_body = status == 200 or max_bytes == _ROBOTS_LIMIT
        body: bytes = stream.read(max_bytes + 1) if read_body else b""
        return Response(status, {k.lower(): v for k, v in stream.headers.items()}, body)


def _content_type(response: Response) -> tuple[str, str | None]:
    content_type = response.header("content-type")
    if not content_type:
        return "", None
    message = Message()
    message["Content-Type"] = content_type
    return message.get_content_type(), message.get_content_charset()


def _robots_rules(body: bytes) -> tuple[Protego, bool]:
    text = body.decode("utf-8-sig")
    records = []
    for line in text.splitlines():
        directive = line.partition("#")[0].strip()
        if not directive:
            continue
        key, separator, value = directive.partition(":")
        if not separator or not re.fullmatch(r"[a-zA-Z][a-zA-Z-]*", key.strip()):
            raise ValueError("invalid robots.txt directive")
        records.append((key.strip().lower(), value.strip()))
    has_group = False
    has_known_record = False
    training_opt_out = False
    for key, value in records:
        if key == "user-agent":
            if not re.fullmatch(r"\*|[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?", value):
                raise ValueError("invalid robots.txt user-agent")
            has_group = has_known_record = True
        elif key in {"allow", "disallow", "crawl-delay", "request-rate", "visit-time"}:
            if not has_group:
                raise ValueError("robots.txt rule without a user-agent")
            if key in {"allow", "disallow"} and value and not value.startswith("/"):
                raise ValueError("invalid robots.txt path")
            if key == "crawl-delay" and (
                not re.fullmatch(r"\d+(?:\.\d+)?", value, re.ASCII)
                or not math.isfinite(float(value))
            ):
                raise ValueError("invalid robots.txt crawl-delay")
            if key == "request-rate" and not re.fullmatch(
                r"[1-9][0-9]{0,8}/[1-9][0-9]{0,8}[smhd]?",
                value,
                re.I,
            ):
                raise ValueError("unsupported robots.txt request-rate")
            if key == "visit-time":
                raise ValueError("robots.txt specifies a visit time window")
        elif key == "sitemap":
            has_known_record = True
        elif key == "content-signal":
            has_known_record = True
            training_opt_out |= bool(
                re.search(r"(?:^|,)\s*ai-train\s*=\s*no\s*(?:,|$)", value, re.I)
            )
    if records and not has_known_record:
        raise ValueError("unrecognized robots.txt content")
    return Protego.parse(text), training_opt_out


def _check_robots(
    url: str,
    robots_url: str,
    response: Response,
    checked_at: datetime,
    min_interval: float,
) -> RobotsCheck:
    verdict = "unknown"
    reason = f"robots.txt HTTP {response.status}"
    digest = None
    if len(response.body) > _ROBOTS_LIMIT:
        reason = "robots.txt exceeds the read limit"
    else:
        digest = sha256(response.body).hexdigest()
        if response.status in {404, 410}:
            verdict, reason = "allow", f"robots.txt absent (HTTP {response.status})"
        elif response.status == 200:
            try:
                if _content_type(response)[0] != "text/plain" or b"\0" in response.body:
                    raise ValueError("expected plain-text robots.txt")
                rules, training_opt_out = _robots_rules(response.body)
                rate = rules.request_rate(USER_AGENT)
                delay = rules.crawl_delay(USER_AGENT)
                min_interval = max(
                    min_interval,
                    delay or 0,
                    rate.seconds / rate.requests if rate else 0,
                )
                if training_opt_out or not rules.can_fetch(url, USER_AGENT):
                    verdict, reason = "deny", "robots.txt prohibits collection"
                else:
                    verdict, reason = "allow", "robots.txt allows the requested path"
            except (UnicodeError, ValueError) as exc:
                reason = str(exc)
    return RobotsCheck(
        target_url=url,
        url=robots_url,
        checked_at=checked_at,
        user_agent=USER_AGENT,
        status_code=response.status,
        content_hash=digest,
        verdict=verdict,
        reason=reason,
        min_interval_seconds=min_interval,
    )


class _DeferredRequest(OSError):
    pass


def _retry_after(response: Response, now: float) -> float:
    value = response.header("retry-after").strip()
    if value.isascii() and value.isdigit() and len(value) < 10:
        return now + int(value)
    if value:
        try:
            retry = parsedate_to_datetime(value)
            return (retry if retry.tzinfo else retry.replace(tzinfo=UTC)).timestamp()
        except (ValueError, OverflowError):
            pass
    return now + 60


class Collector:
    def __init__(
        self,
        store: CorpusStore,
        *,
        min_interval_seconds: float = 1.0,
        fetch: Callable[[str, int], Response] = _get,
        clock: Callable[[], float] = time.time,
        wait: Callable[[float], None] = time.sleep,
    ) -> None:
        if not math.isfinite(min_interval_seconds) or min_interval_seconds <= 0:
            raise ValueError("min_interval_seconds must be finite and positive")
        self.store = store
        self.min_interval = min_interval_seconds
        self.fetch = fetch
        self.clock = clock
        self.wait = wait

    def _request(
        self, url: str, interval: float, *, robots_for: str | None = None
    ) -> tuple[Response, RobotsCheck | None]:
        host = urlsplit(url).hostname
        assert host
        key = sha256(host.encode()).hexdigest()
        prefix = self.store.request_state_dir / key
        state = prefix.with_suffix(".json")
        with exclusive_file(prefix.with_suffix(".lock")):
            gap = interval
            if state.exists():
                previous = json.loads(state.read_bytes())
                now = self.clock()
                if now < previous["retry_after"]:
                    raise _DeferredRequest("host is in HTTP Retry-After cooldown")
                gap = max(interval, previous["interval"])
                remaining = previous["time"] + gap - now
                if remaining > 0:
                    self.wait(remaining)
            checkpoint = {
                "time": self.clock(),
                "interval": gap,
                "retry_after": 0.0,
            }
            write_json_atomic(state, checkpoint)
            try:
                response = self.fetch(
                    url, _ROBOTS_LIMIT if robots_for else _DOCUMENT_LIMIT
                )
                robots = None
                if robots_for:
                    robots = _check_robots(
                        robots_for,
                        url,
                        response,
                        datetime.fromtimestamp(self.clock(), UTC),
                        self.min_interval,
                    )
                    checkpoint["interval"] = max(gap, robots.min_interval_seconds)
                if response.status in {429, 503}:
                    checkpoint["retry_after"] = _retry_after(response, self.clock())
                return response, robots
            finally:
                checkpoint["time"] = self.clock()
                write_json_atomic(state, checkpoint)

    def collect(self, source: SourceCandidate) -> SourceRecord:
        metadata = source.model_dump(include=set(SourceCandidate.model_fields))
        source = SourceCandidate.model_validate(metadata)
        if source.origin != "original" or source.url is None:
            raise ValueError("only original web sources can be fetched")

        def blocked(
            status: BlockedStatus, reason: str, robots: RobotsCheck | None = None
        ) -> SourceRecord:
            return self.store.save_source(
                SourceRecord(**metadata, status=status, reason=reason, robots=robots)
            )

        check = source.collection_block()
        if check:
            return blocked(*check)
        try:
            previous = self.store.source(source.id)
        except FileNotFoundError:
            previous = None
        if previous and previous.status == "acquired":
            if (
                previous.model_dump(include=set(SourceCandidate.model_fields))
                != metadata
            ):
                raise ValueError(f"source {source.id} is pinned to this version")
            self.store.read_raw(source.id)
            return previous

        url = source.url
        parts = urlsplit(url)
        robots_url = f"{parts.scheme}://{parts.netloc}/robots.txt"
        try:
            _, robots = self._request(robots_url, self.min_interval, robots_for=url)
            assert robots is not None
        except (OSError, HTTPException) as exc:
            robots = RobotsCheck(
                target_url=url,
                url=robots_url,
                checked_at=datetime.fromtimestamp(self.clock(), UTC),
                user_agent=USER_AGENT,
                verdict="unknown",
                reason=f"robots.txt request failed: {exc}",
                min_interval_seconds=self.min_interval,
            )
        if robots.verdict != "allow":
            return blocked(
                "excluded" if robots.verdict == "deny" else "held",
                robots.reason,
                robots,
            )

        try:
            response, _ = self._request(url, robots.min_interval_seconds)
        except (OSError, HTTPException) as exc:
            return blocked("held", f"document request failed: {exc}", robots)
        if response.status != 200:
            reason = f"document HTTP {response.status}"
            if 300 <= response.status < 400:
                reason += ". Review the redirect destination separately"
            return blocked("held", reason, robots)
        media_type, charset = _content_type(response)
        document_type: MediaType
        if media_type == "application/pdf" and response.body.startswith(b"%PDF-"):
            document_type = "application/pdf"
        elif media_type == "text/html":
            document_type = "text/html"
        else:
            return blocked(
                "held", "unsupported document content type or signature", robots
            )
        if not 0 < len(response.body) <= _DOCUMENT_LIMIT:
            return blocked(
                "held", "empty document or document exceeds the read limit", robots
            )
        if document_type == "application/pdf":
            try:
                if PdfReader(BytesIO(response.body)).is_encrypted:
                    return blocked(
                        "held", "encrypted PDF requires access review", robots
                    )
            except PdfReadError:
                return blocked("held", "invalid PDF structure", robots)
        raw = RawArtifact(
            content_hash=sha256(response.body).hexdigest(),
            size_bytes=len(response.body),
            media_type=document_type,
            charset=charset,
            acquired_at=datetime.fromtimestamp(self.clock(), UTC),
        )
        return self.store.save_source(
            SourceRecord(**metadata, status="acquired", robots=robots, raw=raw),
            payload=response.body,
        )
