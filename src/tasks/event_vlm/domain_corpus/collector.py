"""Collect anonymous HTML/PDF after reviewing terms and checking robots.txt."""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.message import Message
from email.utils import parsedate_to_datetime
from functools import partial
from hashlib import sha256
from http.client import HTTPException, HTTPResponse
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


def _open(request: Request) -> HTTPResponse | HTTPError:
    opener = build_opener(_NoRedirect())
    try:
        stream: HTTPResponse = opener.open(request, timeout=10)
    except HTTPError as exc:
        return exc
    return stream


def _get(url: str, max_bytes: int, *, user_agent: str = USER_AGENT) -> Response:
    request = Request(url, headers={"User-Agent": user_agent})
    with _open(request) as stream:
        status = stream.getcode()
        if status is None:
            raise HTTPException("expected an HTTP response status")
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


@dataclass
class _RobotsGroup:
    agents: set[str] = field(default_factory=set)
    access_rules: list[str] = field(default_factory=list)
    interval: float = 0.0


def _robots_interval(key: str, value: str) -> float:
    if key == "crawl-delay":
        if re.fullmatch(r"\d+(?:\.\d+)?", value, re.ASCII):
            seconds = float(value)
            if math.isfinite(seconds):
                return seconds
        raise ValueError("invalid robots.txt crawl-delay")
    match = re.fullmatch(r"([1-9][0-9]{0,8})/([1-9][0-9]{0,8})([smhd]?)", value, re.I)
    if match is None:
        raise ValueError("unsupported robots.txt request-rate")
    requests, period, unit = match.groups()
    seconds_per_unit = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}
    return int(period) * seconds_per_unit[unit.lower()] / int(requests)


def _robots_rules(body: bytes, url: str, user_agent: str) -> tuple[bool, float]:
    access_records: list[str] = []
    group = _RobotsGroup()
    groups = [group]
    has_records = has_extension = training_opt_out = False
    for line in body.decode("utf-8-sig").splitlines():
        directive = line.partition("#")[0].strip()
        if not directive:
            continue
        key, separator, value = directive.partition(":")
        key, value = key.strip().lower(), value.strip()
        if not separator or not re.fullmatch(r"[a-z][a-z-]*", key):
            raise ValueError("invalid robots.txt directive")
        has_records = True
        if key == "user-agent":
            if not re.fullmatch(r"\*|[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?", value):
                raise ValueError("invalid robots.txt user-agent")
            if group.access_rules:
                group = _RobotsGroup()
                groups.append(group)
            group.agents.add(value.lower())
            access_records.append(f"user-agent: {value}")
        elif key in {"allow", "disallow", "crawl-delay", "request-rate", "visit-time"}:
            if not group.agents:
                raise ValueError("robots.txt rule without a user-agent")
            if key == "visit-time":
                raise ValueError("robots.txt specifies a visit time window")
            if key in {"allow", "disallow"}:
                if value and not value.startswith("/"):
                    raise ValueError("invalid robots.txt path")
                rule = f"{key}: {value}"
                access_records.append(rule)
                group.access_rules.append(rule)
            else:
                group.interval = max(group.interval, _robots_interval(key, value))
        elif key == "sitemap":
            has_extension = True
        elif key == "content-signal":
            has_extension = True
            training_opt_out |= bool(
                re.search(r"(?:^|,)\s*ai-train\s*=\s*no\s*(?:,|$)", value, re.I)
            )
    if has_records and not (access_records or has_extension):
        raise ValueError("unrecognized robots.txt content")

    # RFC 9309 extensions may not split the group of standard records.
    agent = user_agent.split(maxsplit=1)[0].lower()
    allowed = Protego.parse("\n".join(access_records)).can_fetch(url, agent)
    product = agent.partition("/")[0]
    applicable = [group for group in groups if {product, agent} & group.agents]
    if not applicable:
        applicable = [group for group in groups if "*" in group.agents]
    selected_rules = "\n".join(
        rule for group in applicable for rule in group.access_rules
    )
    if (
        Protego.parse("User-agent: *\n" + selected_rules).can_fetch(url, agent)
        != allowed
    ):
        raise ValueError("robots.txt parser disagrees about applicable rules")
    interval = max((group.interval for group in applicable), default=0.0)
    return allowed and not training_opt_out, interval


def _check_robots(
    url: str,
    robots_url: str,
    response: Response,
    checked_at: datetime,
    min_interval: float,
    user_agent: str,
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
                allowed, interval = _robots_rules(response.body, url, user_agent)
                min_interval = max(min_interval, interval)
                if not allowed:
                    verdict, reason = "deny", "robots.txt prohibits collection"
                else:
                    verdict, reason = "allow", "robots.txt allows the requested path"
            except (UnicodeError, ValueError) as exc:
                reason = str(exc)
    return RobotsCheck(
        target_url=url,
        url=robots_url,
        checked_at=checked_at,
        user_agent=user_agent,
        status_code=response.status,
        content_hash=digest,
        verdict=verdict,
        reason=reason,
        min_interval_seconds=min_interval,
    )


class _DeferredRequest(OSError):
    pass


def _retry_after(response: Response, now: float) -> float | int | None:
    value = response.header("retry-after").strip()
    if value.isascii() and value.isdigit():
        try:
            deadline = math.ceil(now) + int(value.lstrip("0") or "0")
            str(deadline)  # The persisted JSON counter must be serializable.
        except (ValueError, OverflowError):
            return None
        return deadline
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
        fetch: Callable[[str, int], Response] | None = None,
        user_agent: str = USER_AGENT,
        clock: Callable[[], float] = time.time,
        wait: Callable[[float], None] = time.sleep,
    ) -> None:
        if not math.isfinite(min_interval_seconds) or min_interval_seconds <= 0:
            raise ValueError("min_interval_seconds must be finite and positive")
        if not re.fullmatch(
            r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?: [\x20-\x7e]+)?", user_agent
        ):
            raise ValueError(
                "user_agent requires a product/version and optional comment"
            )
        self.store = store
        self.min_interval = min_interval_seconds
        self.user_agent = user_agent
        self.fetch = (
            fetch if fetch is not None else partial(_get, user_agent=user_agent)
        )
        self.clock = clock
        self.wait = wait

    def _request(
        self,
        url: str,
        interval: float,
        *,
        robots_for: str | None = None,
        fetch: Callable[[str, int], Response] | None = None,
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
                retry_after = previous["retry_after"]
                if retry_after is None:
                    raise _DeferredRequest(
                        "host has an unrepresentable HTTP Retry-After value"
                    )
                if now < retry_after:
                    raise _DeferredRequest("host is in HTTP Retry-After cooldown")
                gap = max(interval, previous["interval"])
                earliest = previous["time"] + gap
                remaining = earliest - now
                if remaining > 0:
                    try:
                        self.wait(remaining)
                    except OverflowError as exc:
                        raise _DeferredRequest(
                            "host request interval is too long to wait"
                        ) from exc
                    if self.clock() < earliest:
                        raise _DeferredRequest("host request interval has not elapsed")
            checkpoint: dict[str, float | int | None] = {
                "time": self.clock(),
                "interval": gap,
                "retry_after": 0.0,
            }
            write_json_atomic(state, checkpoint)
            try:
                response = (fetch if fetch is not None else self.fetch)(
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
                        self.user_agent,
                    )
                    checkpoint["interval"] = max(gap, robots.min_interval_seconds)
                if response.status in {429, 503}:
                    checkpoint["retry_after"] = _retry_after(response, self.clock())
                return response, robots
            finally:
                checkpoint["time"] = self.clock()
                write_json_atomic(state, checkpoint)

    def check_robots(self, url: str) -> RobotsCheck:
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
                user_agent=self.user_agent,
                verdict="unknown",
                reason=f"robots.txt request failed: {exc}",
                min_interval_seconds=self.min_interval,
            )
        return robots

    def collect(self, source: SourceCandidate) -> SourceRecord:
        source = SourceCandidate.model_validate(
            source.model_dump(include=set(SourceCandidate.model_fields))
        )
        if source.origin != "original" or source.url is None:
            raise ValueError("only original web sources can be fetched")
        with self.store._source_lock(source.id):
            return self._collect(source)

    def _collect(self, source: SourceCandidate) -> SourceRecord:
        metadata = source.model_dump()

        def blocked(
            status: BlockedStatus, reason: str, robots: RobotsCheck | None = None
        ) -> SourceRecord:
            return self.store._save_source(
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
        assert url is not None
        robots = self.check_robots(url)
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
        return self.store._save_source(
            SourceRecord(**metadata, status="acquired", robots=robots, raw=raw),
            payload=response.body,
        )
