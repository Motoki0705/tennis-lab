from __future__ import annotations

import csv
import json
from io import StringIO
from pathlib import Path

import pytest

from src.tennis_scene.analytics.__main__ import main
from tests.support.tennis_scene.analytics_ingest import (
    IngestFixture,
    digest,
    make_ingest_fixture,
    write_sums,
)
from tests.support.tennis_scene.ingest_cli import _scores
from tests.support.tennis_scene.ingest_cli import inputs as inputs


def test_cli_rejects_a_changed_match_with_the_original_pin(
    inputs: IngestFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = inputs.root / "manifest.json"
    checked = inputs.cli_args()
    assert main(["audit", *checked]) == 0
    capsys.readouterr()

    path.write_bytes(path.read_bytes() + b"\n")
    write_sums(inputs.root)
    for command, extra in (("audit", []), ("ingest", ["--owner-team", "1"])):
        assert main([command, *checked, *extra]) == 1
        assert "Match manifest SHA-256 mismatch" in capsys.readouterr().err


def test_overlap_after_serve_matches_source_events_and_reports_cross_split(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inputs = make_ingest_fixture(
        tmp_path, duplicate="after_serve", duplicate_split="test"
    )
    scored = _scores(inputs)
    original, duplicate = scored.clips[:2]
    assert [event.subtype for event in duplicate.annotated_clip.events] == [
        "bounce",
        "groundstroke_forehand",
        "net_fault",
    ]
    assert original.match_point_key == duplicate.match_point_key
    assert original.score_after == duplicate.score_after
    assert scored.chain_links == 2
    assert main(["audit", *inputs.cli_args()]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["cross_split_point_count"] == 1
    assert report["cross_split_point_keys"] == [original.match_point_key]
    assert report["match_point_count"] == 3
    assert main(["audit", *inputs.cli_args(), "--format", "csv"]) == 0
    rows = {
        row["key"]: row["data"]
        for row in csv.DictReader(StringIO(capsys.readouterr().out))
        if row["section"] == "summary"
    }
    assert rows["cross_split_point_count"] == "1"
    assert json.loads(rows["cross_split_point_keys"]) == [original.match_point_key]


def test_cli_audit_is_deterministic_and_recovers_counts_reasons_and_ids(
    inputs: IngestFixture,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    formats = {}
    for format in ("json", "csv"):
        command = ["audit", *inputs.cli_args(), "--format", format]
        assert main(command) == 0
        first = capsys.readouterr()
        assert main(command) == 0
        assert capsys.readouterr() == first
        formats[format] = first.out
    report = json.loads(formats["json"])
    assert report["input_hashes"]["match_sha256sums_sha256"] == digest(
        inputs.root / "SHA256SUMS"
    )
    assert report["input_hashes"]["projects_json_sha256"] == inputs.annotation_sha256
    assert report["clip_count"] == 3
    assert report["time_alignment"]["max_error_sec"] == 0
    assert report["score_chain"]["verified_links"] == 2
    assert report["score_chain"]["match_complete"] is False
    assert report["columns"]["terminal_cause"] == {
        "available": 2,
        "total": 3,
        "rate": 2 / 3,
        "missing_by_reason": {"no_terminal_net_fault_label": 1},
    }
    assert report["event_counts"]["adopted"] == 18
    assert report["event_counts"]["excluded_by_reason"] == {
        "bounce after terminal net": 1
    }
    assert report["event_counts"]["by_subtype"]["smash"] == 0
    assert report["clips"][0]["excluded_source_events"] == [
        {"source_event_id": "e008", "reason": "bounce after terminal net"}
    ]
    assert report["clips"][0]["score_after"] == {"games": [0, 0], "points": [1, 0]}
    rows = {
        (row["section"], row["key"]): row["data"]
        for row in csv.DictReader(StringIO(formats["csv"]))
    }
    assert json.loads(rows["summary", "input_hashes"]) == report["input_hashes"]
    assert (
        json.loads(rows["column", "terminal_cause"])
        == report["columns"]["terminal_cause"]
    )
    assert json.loads(rows["clip", "match_001/clip_009"]) == report["clips"][0]
