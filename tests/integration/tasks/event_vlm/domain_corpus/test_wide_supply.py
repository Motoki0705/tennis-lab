from __future__ import annotations

from datetime import UTC, datetime
from errno import ENETUNREACH
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request

import pytest

from src.tasks.event_vlm.domain_corpus.collector import Collector, Response
from src.tasks.event_vlm.domain_corpus.store import CorpusStore
from src.tasks.event_vlm.domain_corpus.wide_supply import (
    BlobSpec,
    WideDownloads,
    licensed_source,
)
from src.tasks.event_vlm.domain_corpus.wide_wikipedia import _fetch_archive
from tests.support.tasks.event_vlm.domain_corpus.wide_supply_fixtures import (
    Host,
    Stream,
)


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
