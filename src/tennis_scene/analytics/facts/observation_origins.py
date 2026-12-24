"""Project the recorded observations behind contact, spatial and review holds."""

from __future__ import annotations

from dataclasses import asdict
from math import ceil

from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.contracts import FactKind, FactRecord, HoldOrigin
from src.tennis_scene.analytics.geometry import (
    DEPTH_BIN_EDGES_M,
    FITTED_DEFINITION_VERSIONS,
    TIMING_COMPARISON,
)
from src.tennis_scene.analytics.hitter import DEFAULT_THRESHOLDS
from src.tennis_scene.analytics.identity.pairs import (
    ASSIGNMENT_VERSION,
    MAX_BRIDGED_GAP_SECONDS,
    MAX_PLAYER_SPEED_MPS,
)
from src.tennis_scene.analytics.positioning_contract import POSITION_TABLE
from src.tennis_scene.analytics.sequence_outcomes import SEQUENCE_BINDING
from src.tennis_scene.analytics.shot_analysis import CONTACT_ZONE_EDGES_M
from src.utils.physics.ball.localization import (
    MAX_EVENT_TIME_SIGMA_S,
    MAX_FLIGHT_DISAGREEMENT_M,
    MAX_GROUND_HEIGHT_ERROR_M,
    MAX_SAMPLE_RESIDUAL_M,
    MIN_NORMALIZED_VELOCITY_CHANGE,
    EventTimingComparison,
)

_LANDING_BINS = (FactKind.LANDING_LANE, FactKind.LANDING_DEPTH, FactKind.LANDING_COURSE)
_FIT_LIMITS = {
    "trajectory_residual_too_large": {"max_sample_residual_m": MAX_SAMPLE_RESIDUAL_M},
    "trajectory_flights_disagree": {
        "max_flight_disagreement_m": MAX_FLIGHT_DISAGREEMENT_M
    },
    "trajectory_time_unresolved": {
        "min_timing_precision_per_s_exclusive": 0.0,
        "max_time_sigma_s": MAX_EVENT_TIME_SIGMA_S,
        "min_normalized_velocity_change": MIN_NORMALIZED_VELOCITY_CHANGE,
    },
    "trajectory_ground_contact_unresolved": {
        "max_ground_height_error_m": MAX_GROUND_HEIGHT_ERROR_M
    },
}


def saved_fields(row: Record, *fields: str) -> Record:
    return {field: row[field] for field in fields if field in row}


def _timing_field(kind: FactKind) -> str:
    return "contact" if kind == FactKind.CONTACT_ZONE else "first_bounce_evidence"


def missing_trajectory_timing(fact: FactRecord, row: Record) -> bool:
    if (
        fact.source.table != "shot_geometry_features"
        or fact.hold_reason != "trajectory_time_unresolved"
    ):
        return False
    return TIMING_COMPARISON not in row["quality_json"].get(_timing_field(fact.kind), {})


def _contact(fact: FactRecord, row: Record, clip: Record) -> tuple[str, Record, Record]:
    uncertainty = row.get("frame_uncertainty")
    fps = clip.get("fps")
    provenance = row.get("provenance_json", {})
    thresholds = (
        {"accepted_court_sides": [-1, 1]}
        if fact.kind == FactKind.CONTACT_COURT_SIDE
        else {"required_status": "certain", "requires_statistical_eligibility": True}
        if fact.kind in (FactKind.CONTACT_KIND, FactKind.CONTACT_SUBTYPE)
        else {}
    )
    observations = {
        **saved_fields(
            row,
            "kind",
            "subtype",
            "status",
            "court_side",
            "confidence",
            "frame",
            "time_s",
            "frame_uncertainty",
            "adopted",
            "in_point",
            "statistical_eligible",
            "excluded_reason",
        ),
        "frame_uncertainty_s": uncertainty / fps
        if uncertainty is not None and fps
        else None,
        **saved_fields(provenance, "event_evidence"),
    }
    if fact.kind == FactKind.SHOT_OUTCOME:
        return "shot_outcome", thresholds, {**observations, **(fact.metadata or {})}
    return "contact_event", thresholds, observations


def _pair(fact: FactRecord, row: Record, clip: Record) -> tuple[str, Record, Record]:
    evidence = row["evidence_json"]
    fps = clip.get("fps")
    frames = row["end_frame"] - row["start_frame"]
    stable_s = evidence.get("min_stable_seconds")
    thresholds = saved_fields(
        evidence, "players_per_side", "root_net_deadband_m", "min_stable_seconds"
    )
    if stable_s is not None and fps:
        thresholds["minimum_stable_frames"] = max(2, ceil(fps * stable_s))
    if row.get("assignment_version") == ASSIGNMENT_VERSION:
        thresholds.update(
            max_bridged_gap_s=MAX_BRIDGED_GAP_SECONDS,
            max_player_speed_mps=MAX_PLAYER_SPEED_MPS,
        )
    if fact.kind == FactKind.SCORING_TEAM:
        thresholds.update(min_scoring_anchors=1, max_distinct_anchor_votes=1)
    return (
        "court_roster" if fact.kind == FactKind.COURT_PAIR else "scoring_team",
        thresholds,
        {
            **saved_fields(
                row,
                "start_frame",
                "end_frame",
                "assignment_version",
                "court_side",
                "first_identity_map_id",
                "second_identity_map_id",
                "pair_key",
                "scoring_team",
                "resolution_status",
            ),
            **saved_fields(
                evidence,
                "global_player_ids",
                "pair_missing_reason",
                "scoring_team_missing_reason",
                "anchor_count",
                "anchors",
                "bridged_gaps",
            ),
            "interval_frames": frames,
            "interval_s": frames / fps if fps else None,
        },
    )


def _geometry(
    fact: FactRecord, row: Record, profile: Record, clip: Record
) -> tuple[str, Record, Record]:
    quality = row["quality_json"]
    thresholds = saved_fields(quality, "line_call_margin_floor_m", "line_call_bounds_m")
    if (
        row.get("definition_version") in FITTED_DEFINITION_VERSIONS
        and fact.hold_reason is not None
    ):
        thresholds.update(_FIT_LIMITS.get(fact.hold_reason, {}))
    observations = {
        **saved_fields(
            row,
            "definition_version",
            "profile_id",
            "landing_source_kind",
            "first_bounce_frame",
            "first_bounce_time_s",
            "landing_missing_reason",
            "landing_result",
            "line_margin_m",
            "landing_depth_m",
        ),
        **saved_fields(
            quality,
            "hitter_court_side",
            "landing_region",
            "landing_context_reason",
            "landing_analysis_xyz_m",
            "landing_window_fully_observed",
            "line_call_held_reason",
            "line_call_nominal",
            "line_call_candidates",
            "line_call_error_xy_m",
            "line_call_height_error_m",
            "service_box_line_call_candidates",
        ),
    }
    if fact.kind in _LANDING_BINS:
        observations["bin_evidence"] = quality.get("landing_bin_evidence", {}).get(
            fact.kind, {}
        )
        if fact.kind == FactKind.LANDING_DEPTH:
            thresholds["depth_edges_m"] = DEPTH_BIN_EDGES_M
        if fact.kind == FactKind.LANDING_LANE and (
            match_format := quality.get("match_format")
        ) in ("singles", "doubles"):
            width = profile.get(f"{match_format}_width_m")
            if width is not None:
                thresholds["lane_edges_m"] = [-width / 6, width / 6]
    if fact.kind in (FactKind.LANDING_RESULT, FactKind.LANDING_COURSE):
        thresholds.update(saved_fields(profile, "ball_radius_m"))
        observations.update(
            saved_fields(quality, "contact_analysis_xyz_m", "contact_x_side")
        )
    if fact.kind == FactKind.CONTACT_ZONE:
        thresholds["absolute_y_edges_m"] = CONTACT_ZONE_EDGES_M
        observations = {
            **saved_fields(row, "definition_version", "contact_y_m"),
            **saved_fields(quality, "contact_zone", "contact_analysis_xyz_m"),
        }
    if fact.kind in (FactKind.CONTACT_HEIGHT, FactKind.OUTGOING_SPEED):
        observations = {
            **saved_fields(row, fact.source.field, "definition_version"),
            **saved_fields(quality, "speed_source_kind", "contact_height_range_m"),
        }
    holds_contact = fact.kind in (
        FactKind.CONTACT_ZONE,
        FactKind.LANDING_RESULT,
        FactKind.LANDING_COURSE,
        FactKind.CONTACT_HEIGHT,
        FactKind.OUTGOING_SPEED,
    )
    observations.update(saved_fields(quality, "contact") if holds_contact else {})
    if fact.kind not in (
        FactKind.CONTACT_ZONE,
        FactKind.CONTACT_HEIGHT,
        FactKind.OUTGOING_SPEED,
    ):
        observations.update(saved_fields(quality, "first_bounce_evidence"))
        if fact.hold_reason == "tracking_gap":
            observations.update(
                saved_fields(clip.get("metadata_json", {}), "unlabelable_intervals")
            )
    if fact.hold_reason == "trajectory_time_unresolved":
        saved_comparison = quality[_timing_field(fact.kind)][TIMING_COMPARISON]
        observations["timing_failed_checks"] = list(
            EventTimingComparison(**saved_comparison).failed_checks
        )
    return "trajectory_geometry", thresholds, observations


def observation_origin(
    fact: FactRecord,
    row: Record,
    clip: Record,
    profiles: dict[int, Record],
    reason: str,
) -> HoldOrigin | None:
    table = fact.source.table
    thresholds: Record = {}
    if table == "ball_events":
        stage, thresholds, observations = _contact(fact, row, clip)
    elif table == "shot_hitter_estimates":
        stage = "shot_hitter"
        if row.get("rule_version") == DEFAULT_THRESHOLDS.rule_version:
            thresholds = {**asdict(DEFAULT_THRESHOLDS), "max_relative_distance": 1.0}
        observations = saved_fields(
            row,
            "rule_version",
            "resolution_status",
            "best_score",
            "margin_to_second",
            "candidates_json",
            "evidence_json",
        )
    elif table == "team_pair_assignments":
        stage, thresholds, observations = _pair(fact, row, clip)
    elif table == "player_identity_maps":
        stage = "player_identity"
        observations = saved_fields(
            row,
            "mapping_version",
            "start_frame",
            "end_frame",
            "local_player_id",
            "global_player_id",
            "resolution_status",
            "evidence_json",
        )
    elif table == "shot_geometry_features":
        stage, thresholds, observations = _geometry(
            fact, row, profiles.get(row.get("profile_id"), {}), clip
        )
    elif table == "net_plane_crossings":
        stage = "net_crossing"
        thresholds = {"required_source": "observed"}
        observations = saved_fields(
            row, "source_kind", "time_s", "from_frame", "to_frame", "used_frames_json"
        )
    elif table == POSITION_TABLE:
        stage = "player_position"
        observations = saved_fields(
            row, "frame", "slot", "phase", "x", "y", "quality_json", "evidence_json"
        )
    elif table == "point_outcome_gt_labels":
        stage = "human_review"
        thresholds = {"required_winner_consistency": "consistent"}
        observations = saved_fields(
            row,
            "confidence",
            "label_source_kind",
            "undetermined_reason",
            "winner_consistency",
            "terminal_cause",
            "terminal_frame",
        )
        observations.update(
            saved_fields(row.get("evidence_json", {}), SEQUENCE_BINDING)
        )
    elif table == "point_outcome_gt_serve_attempts":
        stage = "human_serve_review"
        thresholds = {"known_result_basis_required": True}
        observations = saved_fields(
            row,
            "serve_number",
            "attempt_index",
            "replay_index",
            "result",
            "result_basis",
            "result_evidence_json",
        )
    elif table == "serve_attempts":
        stage = "serve_attempt"
        observations = saved_fields(
            row,
            "serve_number",
            "attempt_index",
            "replay_index",
            "result",
            "evidence_json",
        )
    elif table == "points":
        stage = "point_projection"
        observations = saved_fields(
            row,
            "score_status",
            "terminal_cause",
            "terminal_cause_source",
            "start_frame",
            "end_frame",
            "evidence_json",
        )
    else:
        return None
    return (
        HoldOrigin(stage, reason, thresholds, observations, (reason,))
        if observations
        else None
    )
