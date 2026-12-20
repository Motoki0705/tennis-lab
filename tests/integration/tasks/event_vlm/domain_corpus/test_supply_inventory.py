from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.tasks.event_vlm.domain_corpus.collector import Collector, Response
from src.tasks.event_vlm.domain_corpus.store import CorpusStore
from tests.support.tasks.event_vlm.domain_corpus.supply_inventory_fixtures import (
    _ROBOTS,
    _URL,
    inventory,
)


def test_replay_refuses_replaced_payload(tmp_path: Path) -> None:
    store = CorpusStore("api", root=tmp_path / "store", create=True)
    replies = {
        _ROBOTS: Response(404, {}, b""),
        _URL: Response(200, {"content-type": "application/json"}, b'{"count": 12}'),
    }
    time = 100.0

    def advance(seconds: float) -> None:
        nonlocal time
        time += seconds

    online = Collector(
        store, fetch=lambda url, _: replies[url], clock=lambda: time, wait=advance
    )
    candidate = inventory.reviewed("item", _URL, _URL, "Licensed API", "CC BY 4.0")
    record, count = inventory.ApiSurvey(online, tmp_path, replay=False).read(
        candidate, {"application/json"}, parse=json.loads
    )
    assert record["status"] == "measured"
    assert count == {"count": 12}

    def unexpected_fetch(url: str, _: int) -> Response:
        pytest.fail(f"replay sent a network request to {url}")

    replay = inventory.ApiSurvey(
        Collector(store, fetch=unexpected_fetch), tmp_path, replay=True
    )
    assert replay.read(candidate, {"application/json"}, parse=json.loads) == (
        record,
        count,
    )
    (tmp_path / "item.payload").write_bytes(b'{"count": 50}')
    with pytest.raises(ValueError, match="payload SHA-256 mismatch"):
        replay.read(candidate, {"application/json"}, parse=json.loads)
