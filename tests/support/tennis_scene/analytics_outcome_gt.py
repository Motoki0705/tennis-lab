"""Build a v1 point outcome GT document over an ingest fixture's scored clips."""

from __future__ import annotations

from typing import Any

from src.tennis_scene.analytics.ingest.score_adapter import ScoredVideo


def outcome_gt_document(video: ScoredVideo) -> dict[str, Any]:
    """One reviewed row per clip: a net error with two serves, then unknowns."""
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
    return {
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
