from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from errno import ENETUNREACH
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request

import pytest

from src.tasks.event_vlm.domain_corpus.collector import Collector, Response
from src.tasks.event_vlm.domain_corpus.store import CorpusStore
from src.tasks.event_vlm.domain_corpus.wide_supply import (
    BlobSpec,
    SupplyLimit,
    WideDownloads,
    licensed_source,
)
from src.tasks.event_vlm.domain_corpus.wide_wikipedia import _fetch_archive


@dataclass
class Host:
    mode: str
    now: float = 10

    def wait(self, interval: float) -> None:
        self.now += interval

    def robots(self, url: str, limit: int) -> Response:
        rule = "Disallow: /dump" if self.mode == "robots-denied" else "Allow: /"
        body = f"User-agent: CorpusCollector/1.0\n{rule}\n".encode()
        return Response(200, {"content-type": "text/plain"}, body)


class Stream(BytesIO):
    def __init__(self, status: int, headers: dict[str, str]) -> None:
        super().__init__(b"123")
        self.status = status
        self.headers = headers
        self.reads = 0

    def read(self, size: int | None = -1) -> bytes:
        self.reads += 1
        return super().read(size)

    def getcode(self) -> int:
        return self.status


@pytest.mark.parametrize(
    ("mode", "status", "calls", "bytes_read"),
    [
        ("robots-denied", "excluded", 0, 0),
        ("range-ignored", "held", 1, 0),
        ("range-changed", "held", 1, 0),
        ("verified", "acquired", 1, 3),
    ],
)
def test_ranged_download_checks_policy_headers_and_replay(
    tmp_path: Path, mode: str, status: str, calls: int, bytes_read: int
) -> None:
    store = CorpusStore("wide", root=tmp_path / "corpus", create=True)
    host = Host(mode)
    agent = "CorpusCollector/1.0 (https://publisher.example/contact)"
    collector = Collector(
        store,
        fetch=host.robots,
        user_agent=agent,
        clock=lambda: host.now,
        wait=host.wait,
    )
    stream = Stream(
        200 if mode == "range-ignored" else 206,
        {
            "content-type": "application/octet-stream",
            "content-range": "bytes 9-11/99"
            if mode == "range-changed"
            else "bytes 9-11/100",
            "content-length": "3",
        },
    )
    requests = []

    def open_range(request: Request) -> Stream:
        assert request.get_header("Range") == "bytes=9-11"
        assert request.get_header("User-agent") == agent
        requests.append(request)
        return stream

    downloads = WideDownloads(
        store.request_state_dir.parent / "wide",
        collector,
        opener=open_range,
        download_limit=3,
    )
    candidate = licensed_source(
        "dump",
        "https://publisher.example/dump",
        "https://publisher.example/terms",
        "Publisher grants archive reuse",
        "CC BY-SA 4.0",
        checked_at=datetime.now(UTC),
    )
    spec = BlobSpec(3, ("application/octet-stream",), 100, byte_range=(9, 12))
    result = downloads.read(candidate, spec)
    assert result.receipt["status"] == status
    assert result.receipt["bytes_read"] == bytes_read
    assert result.receipt["robots"]["user_agent"] == agent
    assert len(requests) == calls
    assert stream.reads == int(bytes_read > 0)
    assert downloads.read(candidate, spec) == result
    assert len(requests) == calls
    if result.payload is not None:
        assert result.receipt["sha256"] == sha256(b"123").hexdigest()
        with pytest.raises(SupplyLimit, match="download budget"):
            downloads.read(candidate.model_copy(update={"id": "second"}), spec)
        result.payload.write_bytes(b"124")
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            downloads.read(candidate, spec)


@pytest.mark.parametrize("robots_status", [None, 403, 429])
def test_wiki_range_resume_rechecks_robots_after_transport_failure(
    tmp_path: Path, robots_status: int | None
) -> None:
    store = CorpusStore("wide", root=tmp_path / "corpus", create=True)
    host = Host("verified")
    seen = []

    def robots(url: str, limit: int) -> Response:
        seen.append("robots")
        if len(seen) == 1:
            if robots_status is not None:
                return Response(robots_status, {}, b"")
            raise URLError(OSError(ENETUNREACH, "Network is unreachable"))
        return host.robots(url, limit)

    def open_range(_request: Request) -> Stream:
        seen.append("body")
        return Stream(
            206,
            {
                "content-type": "application/octet-stream",
                "content-range": "bytes 9-11/100",
                "content-length": "3",
            },
        )

    collector = Collector(store, fetch=robots, clock=lambda: host.now, wait=host.wait)
    downloads = WideDownloads(
        store.request_state_dir.parent / "wide", collector, opener=open_range
    )
    source = licensed_source(
        "dump",
        "https://publisher.example/dump",
        "https://publisher.example/terms",
        "Publisher grants archive reuse",
        "CC BY-SA 4.0",
        checked_at=datetime.now(UTC),
    )
    spec = BlobSpec(3, ("application/octet-stream",), 100, byte_range=(9, 12))
    first = downloads.read(source, spec)
    assert first.payload is None
    result = _fetch_archive(downloads, source, spec)
    if robots_status is None:
        assert seen == ["robots", "robots", "body"]
        assert result.receipt["robots"]["verdict"] == "allow"
        assert result.payload == downloads.ledger / "dump-retry-1.payload"
        assert downloads.read(source, spec) == first
    else:
        assert seen == ["robots"]
        assert result == first
        assert result.receipt["robots"]["status_code"] == robots_status
