"""Regenerate shot attribution from normalized S2 and S3 evidence."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from src.tennis_scene.analytics.events import statistically_eligible
from src.tennis_scene.analytics.hitter import DEFAULT_THRESHOLDS
from src.tennis_scene.analytics.identity.pairs import (
    ASSIGNMENT_VERSIONS,
    MAPPING_VERSION,
    active_pair_assignments,
)

SHOT_ATTRIBUTION_FIELDS = (
    "owner_team_id",
    "match_context_id",
    "clip_id",
    "dataset_clip_id",
    "point_id",
    "match_point_key",
    "ball_event_id",
    "source_event_id",
    "in_point",
    "frame",
    "source_time_s",
    "hitter_estimate_id",
    "hitter_rule_version",
    "local_player_index",
    "local_player_id",
    "player_identity_map_id",
    "identity_scope",
    "global_player_id",
    "team_pair_assignment_id",
    "pair_key",
    "court_side",
    "scoring_team",
    "identity_missing_reason",
    "pair_missing_reason",
    "scoring_team_missing_reason",
)


def hitter_missing_reason(
    hitter: Mapping[str, Any] | None,
    source: Mapping[str, Any],
) -> str | None:
    if hitter is None:
        return "hitter_estimate_missing"
    provenance = hitter["evidence_json"]
    if "scene_assembly_sha256" in provenance:
        lineage_fields = (
            ("scene_assembly_sha256", "ball_observation_sha256")
            if "ball_observation_sha256" in provenance
            else ("scene_assembly_sha256",)
        )
    else:
        lineage_fields = ("scene_npz_sha256", "event_component_sha256")
    source_ref = {field: provenance.get(field) for field in lineage_fields}
    if source_ref not in source["compatible_hitter_sources"]:
        return "hitter_scene_lineage_mismatch"
    if hitter["resolution_status"] != "resolved":
        return "hitter_unresolved"
    if hitter["local_player_id"] is None or hitter["local_player_index"] is None:
        return "hitter_track_missing"
    return None


def derive_shot_attributions(
    records: Mapping[str, Sequence[dict[str, Any]]],
    *,
    hitter_rule_version: str = DEFAULT_THRESHOLDS.rule_version,
) -> list[dict[str, Any]]:
    """Use clip-local intervals at each eligible shot's original event frame."""
    assignments: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in active_pair_assignments(records["team_pair_assignments"]):
        if row["assignment_version"] in ASSIGNMENT_VERSIONS:
            assignments[row["clip_id"]].append(row)
    if not assignments:
        return []

    clips = {clip["id"]: clip for clip in records["clips"]}
    point_keys = {row["id"]: row["match_point_key"] for row in records["points"]}
    maps: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in records["player_identity_maps"]:
        if row["mapping_version"] == MAPPING_VERSION:
            maps[row["clip_id"], row["local_player_id"]].append(row)
    hitters = {
        row["ball_event_id"]: row
        for row in records["shot_hitter_estimates"]
        if row["rule_version"] == hitter_rule_version
    }

    result = []
    for event in records["ball_events"]:
        clip_id, frame = event["clip_id"], event["frame"]
        if (
            clip_id not in assignments
            or event["kind"] != "shot"
            or not statistically_eligible(event)
        ):
            continue
        clip = clips[clip_id]
        hitter = hitters.get(event["id"])
        source = assignments[clip_id][0]["evidence_json"]
        identity_reason = hitter_missing_reason(hitter, source)
        identity = None
        if identity_reason is None and hitter is not None:
            candidates = [
                row
                for row in maps[clip_id, hitter["local_player_id"]]
                if row["start_frame"] <= frame < row["end_frame"]
                and row["evidence_json"]["local_player_index"]
                == hitter["local_player_index"]
            ]
            if len(candidates) == 1:
                identity = candidates[0]
                if identity["global_player_id"] is None:
                    identity_reason = "frame_global_identity_unresolved"
            else:
                identity_reason = "identity_interval_missing_or_ambiguous"
        court = [
            row
            for row in assignments[clip_id]
            if row["start_frame"] <= frame < row["end_frame"]
        ]
        pair = None
        pair_reason: str | None = "global_identity_unresolved"
        if identity_reason is None and identity is not None:
            matches = [
                row
                for row in court
                if identity["id"]
                in (row["first_identity_map_id"], row["second_identity_map_id"])
                and row["pair_key"] is not None
            ]
            if len(matches) == 1:
                pair = matches[0]
                pair_reason = None
            elif len(court) == 1 and court[0]["pair_key"] is None:
                pair_reason = court[0]["evidence_json"]["pair_missing_reason"]
            else:
                pair_reason = "court_pair_interval_missing_or_ambiguous"
        result.append(
            {
                "owner_team_id": clip["owner_team_id"],
                "match_context_id": clip["match_context_id"],
                "clip_id": clip_id,
                "dataset_clip_id": clip["clip_id"],
                "point_id": event["point_id"],
                "match_point_key": point_keys.get(event["point_id"]),
                "ball_event_id": event["id"],
                "source_event_id": event["source_event_id"],
                "frame": frame,
                "source_time_s": clip["global_start_sec"] + event["time_s"],
                "in_point": event["in_point"],
                "hitter_estimate_id": hitter["id"] if hitter else None,
                "hitter_rule_version": hitter_rule_version,
                "local_player_index": hitter["local_player_index"] if hitter else None,
                "local_player_id": hitter["local_player_id"] if hitter else None,
                "player_identity_map_id": identity["id"] if identity else None,
                "identity_scope": source["identity_scope"],
                "global_player_id": identity["global_player_id"] if identity else None,
                "team_pair_assignment_id": pair["id"] if pair else None,
                "pair_key": pair["pair_key"] if pair else None,
                "court_side": pair["court_side"] if pair else None,
                "scoring_team": pair["scoring_team"] if pair else None,
                "identity_missing_reason": identity_reason,
                "pair_missing_reason": pair_reason,
                "scoring_team_missing_reason": (
                    pair["evidence_json"]["scoring_team_missing_reason"]
                    if pair
                    else "court_pair_unresolved"
                ),
            }
        )
    return result
