"""Frozen terminal GT rows for the synthetic V4 ingest fixture."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.tennis_scene.analytics.ingest.score_adapter import ScoredVideo, read_scores
from src.tennis_scene.analytics.ingest.v4_reader import read_v4
from tests.support.tennis_scene.analytics_ingest import make_ingest_fixture


@pytest.fixture
def gt_inputs(tmp_path: Path) -> tuple[ScoredVideo, dict[str, Any]]:
    fixture = make_ingest_fixture(tmp_path)
    release = read_v4(
        fixture.root,
        manifest_sha256=fixture.manifest_sha256,
        verify_scene_exports=False,
    )
    video = read_scores(release, fixture.projects, fixture.resolver())
    rows = []
    for clip in video.clips:
        score = clip.confirmed
        assert score is not None
        rows.append(
            {
                "clip_id": clip.v4.clip_id,
                "point_key": "point",
                "match_point_key": clip.match_point_key,
                "terminal_cause": "unknown",
                "cause_detail": None,
                "undetermined_reason": "clip_truncated",
                "deciding_contact_event_id": None,
                "deciding_contact_side": None,
                "winner_side": -1,
                "winner_team": score.winner,
                "terminal_event_id": None,
                "terminal_frame": None,
                "terminal_time_s": None,
                "serve_attempts": [],
                "confidence": "low",
                "rationale": "Point leaves view.",
                "evidence": {"cameras": ["cam0"], "frames": [0]},
                "provenance": "human_reviewed",
                "reviewer": "human:fixture",
                "winner_consistency": "consistent",
            }
        )
    rows[0].update(
        terminal_cause="net_error",
        undetermined_reason=None,
        deciding_contact_event_id="e006",
        deciding_contact_side=1,
        terminal_event_id="e007",
        terminal_frame=26,
        terminal_time_s=26 / 30,
        serve_attempts=[
            {
                "serve_number": 1,
                "replay_index": 0,
                "result": "let",
                "fault_cause": None,
                "source_event_id": "e001",
            },
            {
                "serve_number": 1,
                "replay_index": 1,
                "result": "in",
                "fault_cause": None,
                "source_event_id": "e004",
            },
        ],
    )
    return video, {
        "schema": "tennis_point_outcome_gt",
        "version": 1,
        "dataset_id": video.release.dataset_id,
        "video_id": video.release.video_id,
        "inputs": {
            "v4_manifest_sha256": video.release.manifest_sha256,
            "projects_sha256": video.projects_sha256,
        },
        "protocol": "knowledge/runs/fixture/README.md",
        "points": rows,
    }
