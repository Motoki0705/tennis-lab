"""Build explicit fixtures for the S3 SHOT_ATTRIBUTION_FIELDS contract."""

from collections.abc import Mapping
from typing import Any

from src.tennis_scene.analytics.hitter import DEFAULT_THRESHOLDS


def shot_attribution_row(
    clip: Mapping[str, Any],
    event: Mapping[str, Any],
    match_point_key: str | None,
    **values: Any,
) -> dict[str, Any]:
    return {
        "owner_team_id": clip["owner_team_id"],
        "match_context_id": clip["match_context_id"],
        "clip_id": clip["id"],
        "dataset_clip_id": clip["clip_id"],
        "point_id": event["point_id"],
        "match_point_key": match_point_key,
        "ball_event_id": event["id"],
        "source_event_id": event["source_event_id"],
        "in_point": event["in_point"],
        "frame": event["frame"],
        "source_time_s": clip["global_start_sec"] + event["time_s"],
        "hitter_estimate_id": None,
        "hitter_rule_version": DEFAULT_THRESHOLDS.rule_version,
        "local_player_index": None,
        "local_player_id": None,
        "player_identity_map_id": None,
        "identity_scope": "fixture/match",
        "global_player_id": None,
        "team_pair_assignment_id": None,
        "pair_key": None,
        "court_side": None,
        "scoring_team": None,
        "identity_missing_reason": None,
        "pair_missing_reason": None,
        "scoring_team_missing_reason": None,
        **values,
    }
