from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import Mock
from uuid import uuid4

import pytest
from sqlalchemy import Connection

from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_web.backend import matches

pytestmark = pytest.mark.unit


def test_match_list_reuses_six_published_summaries_without_loading_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved = []
    start_time = datetime(2026, 12, 6, tzinfo=UTC)
    for match_id in range(1, 7):
        saved.append({
            "id": match_id,
            "owner_team_id": 1,
            "ingest_run_id": match_id,
            "dataset_id": "fixture",
            "video_id": str(match_id),
            "outcome_gt_sha256": None,
            "db_started_at": start_time,
            "db_visibility": "snapshot-1",
            "summary": {
                "id": f"m-{match_id}",
                "title": f"fixture / {match_id}",
                "played_on": None,
                "imported_at": "2026-12-06T00:00:00Z",
                "venue": None,
                "sport": "soft_tennis",
                "format": {"kind": "doubles", "games_to_play": None},
                "sides": [
                    {"id": side, "label": side, "label_is_placeholder": True, "players": []}
                    for side in ("A", "B")
                ],
                "players": [], "pairs": [],
                "result": {"games": None, "winner": None, "status": "unknown"},
                "coverage": {
                    "points_total": 0, "points_with_winner": 0,
                    "points_with_confirmed_winner": 0, "unresolved_point_candidates": 0,
                    "shots_total": 0, "shots_with_landing": 0,
                },
                "source": {
                    "input_policy": "gt", "release": "fixture", "manifest_sha256": None,
                    "generation": "generation", "definition_version": None,
                    "generated_at": "2026-12-06T00:00:00Z",
                },
                "metrics_status": "current",
                "is_demo": False,
            },
        })
    connection = Mock(spec=Connection)
    connection.execute.return_value.mappings.return_value.all.return_value = saved
    read_inputs = Mock(side_effect=AssertionError("the list loaded analysis inputs"))
    monkeypatch.setattr(matches, "_read_match_inputs", read_inputs)
    changed: set[int] = set()

    def revision(
        _connection: Connection, match: Row, _mode: str, _version: str,
    ) -> bool:
        return match["id"] not in changed

    read_revision = Mock(side_effect=revision)
    monkeypatch.setattr(matches, "projection_is_current", read_revision)
    account = uuid4()
    reads = matches.MatchListReads({})
    for _ in range(3):
        result = matches.list_matches(connection, account, reads)
        assert [item.id for item in result] == [f"m-{match_id}" for match_id in range(1, 7)]
        assert [item.metrics_status for item in result] == ["current"] * 6
    assert read_revision.call_count == 6

    changed.add(2)
    for row in saved:
        row["db_visibility"] = "snapshot-2"
    result = matches.list_matches(connection, account, reads)
    assert [item.metrics_status for item in result] == [
        "current", "stale", "current", "current", "current", "current",
    ]
    read_inputs.assert_not_called()
