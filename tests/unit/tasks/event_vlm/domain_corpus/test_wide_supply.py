from __future__ import annotations

from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from urllib.request import Request

import pytest

from src.tasks.event_vlm.domain_corpus.collector import Collector
from src.tasks.event_vlm.domain_corpus.store import CorpusStore
from src.tasks.event_vlm.domain_corpus.wide_supply import (
    BlobSpec,
    SupplyLimit,
    WideDownloads,
    licensed_source,
)
from tests.support.tasks.event_vlm.domain_corpus.wide_supply_fixtures import (
    Host,
    Stream,
)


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
