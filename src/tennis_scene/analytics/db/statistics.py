"""Persist reproducible statistics and read the evidence of a snapshot."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, replace
from typing import Any

from sqlalchemy import Connection, Engine, select

from src.tennis_scene.analytics.db.snapshots import insert_metric_snapshot
from src.tennis_scene.analytics.events import statistically_eligible
from src.tennis_scene.analytics.export import (
    DOMAIN_TABLES,
    MATCH_SEQUENCE_TABLES,
    OUTCOME_GT_TABLES,
    export_records,
    json_export_sha256,
    outcome_gt_records,
    query_records,
)
from src.tennis_scene.analytics.facts.policy import FactPolicy
from src.tennis_scene.analytics.facts.reader import statistics_ledger
from src.tennis_scene.analytics.facts.statistics_reading import StatisticsReading
from src.tennis_scene.analytics.geometry import readable_geometry
from src.tennis_scene.analytics.geometry_inputs import geometry_provenance
from src.tennis_scene.analytics.identity.attribution import derive_shot_attributions
from src.tennis_scene.analytics.identity.pairs import (
    ASSIGNMENT_VERSIONS,
    strict_identity_evidence,
)
from src.tennis_scene.analytics.ingest.input_files import sha256_value
from src.tennis_scene.analytics.input_policy import (
    SEQUENCE_MODES,
    InputPolicy,
    snapshot_policy,
    validate_inputs,
)
from src.tennis_scene.analytics.metrics import (
    ANNOTATED_SEQUENCE,
    MATCH_SEQUENCE_SOURCE,
    METRIC_DEFINITIONS,
    REVIEWED_SEQUENCE,
    MetricRecord,
)
from src.tennis_scene.analytics.point_outcome.auto_score import (
    SCORE_EVIDENCE,
    available_score,
)
from src.tennis_scene.analytics.positioning_contract import (
    POSITION_METRIC,
    POSITION_TABLE,
    POSITION_VERSION,
    ZONE_VERSION,
)
from src.tennis_scene.analytics.sequence_outcomes import SEQUENCE_BINDING
from src.tennis_scene.analytics.shot_analysis import shot_trajectory_record
from src.tennis_scene.analytics.shot_outcomes import (
    practical_shot_outcome,
    practical_zone,
    shot_analysis_outcome,
)
from src.tennis_scene.analytics.shot_pose_contract import SHOT_POSE_VERSION
from src.tennis_scene.analytics.statistics import aggregate_statistics
from src.tennis_scene.analytics.statistics_attribution import Row, Tables, group_rows
from src.tennis_scene.analytics.statistics_cells import Cell
from src.tennis_scene.analytics.statistics_confirmation import CONFIRMATION_POLICIES
from src.tennis_scene.analytics.statistics_estimates import estimate_records
from src.tennis_scene.analytics.statistics_inputs import (
    Contact,
    StatisticsInput,
    practical_input,
    shot_analysis_coverage,
    statistics_input,
)
from src.tennis_scene.analytics.statistics_line_calls import compare_geometry_line_calls
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy
from src.tennis_scene.analytics.statistics_outcomes import OUT_CAUSES, PointFacts
from src.tennis_scene.human_annotation.timeline import source_frame_index

STATISTICS_VERSION = "analytics_statistics.v10"
_GEOMETRY_AND_SERVE_EVIDENCE_VERSION = "analytics_statistics.v11"
_ANNOTATED_SEQUENCE_VERSION = "analytics_statistics.v12"
_REVIEWED_SEQUENCE_VERSION = "analytics_statistics.v14"
_PREVIOUS_PRACTICAL_STATISTICS_VERSIONS = (
    "analytics_statistics.v20",
    "analytics_statistics.v19",
    "analytics_statistics.v18",
    "analytics_statistics.v17",
    "analytics_statistics.v16",
    "analytics_statistics.v15",
)
PRACTICAL_STATISTICS_VERSION = "analytics_statistics.v21"
INPUT_TABLES = (
    "ingest_runs",
    "match_contexts",
    "clips",
    "points",
    "point_outcome_predictions",
    "event_streams",
    "ball_events",
    "shot_hitter_estimates",
    "flight_arcs",
    "shot_geometry_features",
    "net_plane_crossings",
    "court_net_profiles",
    "player_identity_maps",
    "team_pair_assignments",
    "serve_attempts",
)
_GAME_IDS = "game_ids"
_SOURCE_TABLES = {
    "serve_attempt_ids": "serve_attempts",
    "ball_event_ids": "ball_events",
    "point_ids": "points",
    "team_pair_assignment_ids": "team_pair_assignments",
    _GAME_IDS: "points",
    "outcome_gt_label_ids": "point_outcome_gt_labels",
    "shot_geometry_ids": "shot_geometry_features",
    "match_sequence_point_ids": "match_sequence_points",
    "player_position_ids": POSITION_TABLE,
}


def _input_tables(tables: Tables, *, include_positioning: bool = True) -> tuple[str, ...]:
    return (
        *INPUT_TABLES,
        *(name for name in (*OUTCOME_GT_TABLES, *MATCH_SEQUENCE_TABLES) if name in tables),
        *((POSITION_TABLE,) if include_positioning and tables.get(POSITION_TABLE) else ()),
    )


def _pins_match(record: object, expected: dict[str, int | str]) -> bool:
    return isinstance(record, dict) and all(
        record.get(key) == value for key, value in expected.items()
    )


def _validate_geometry_lineage(connection: Connection, tables: Tables) -> None:
    ingest = tables["ingest_runs"][0]
    pin = ingest["match_manifest_sha256"]
    clips = {clip["id"]: clip for clip in tables["clips"]}
    clip_rows, matches = DOMAIN_TABLES["clips"], DOMAIN_TABLES["match_contexts"]
    versions = set(
        connection.scalars(
            select(clip_rows.c.scene_schema_version)
            .join(matches, matches.c.id == clip_rows.c.match_context_id)
            .where(
                matches.c.owner_team_id == ingest["owner_team_id"],
                matches.c.ingest_run_id == ingest["id"],
            )
            .distinct()
        )
    )
    if len(versions) > 1:
        raise ValueError("Ingest run mixes SceneResult versions")
    summary = ingest["summary_json"]
    allowed = {2, 4, 5} if summary.get("input_mode") == "auto" else {4, 5}
    if versions - allowed:
        raise ValueError("Ingest run has an unsupported SceneResult version")
    expected = {key: geometry_provenance(clip, pin) for key, clip in clips.items()}
    for clip in clips.values():
        if clip["metadata_json"].get("scene_npz", {}).get("sha256") != clip["scene_npz_sha256"]:
            raise ValueError(
                f"Clip scene evidence differs from ingest for clip {clip['id']}"
            )
    events = {row["id"]: row for row in tables["ball_events"]}
    for stream in tables["event_streams"]:
        clip_pins = expected[stream["clip_id"]]
        digest = clip_pins.get("ball_observation_sha256") or clip_pins.get(
            "event_detection_sha256", clip_pins.get("scene_assembly_sha256")
        )
        if stream["input_sha256"] != digest:
            raise ValueError(f"Event stream source evidence differs for stream {stream['id']}")
    for row in events.values():
        event_pins = dict(expected[row["clip_id"]])
        if "event_detection_sha256" in event_pins:
            event_pins["event_component_sha256"] = event_pins.pop("event_detection_sha256")
        if not _pins_match(row["provenance_json"], event_pins):
            raise ValueError(
                f"Ball event source evidence differs from ingest for event {row['id']}. "
                "Reingest the pinned release before generating statistics."
            )

    arcs = {row["id"]: row for row in tables["flight_arcs"]}
    for arc in arcs.values():
        if not _pins_match(arc["quality_json"], expected[arc["clip_id"]]):
            raise ValueError(
                f"Flight arc source evidence differs from ingest for arc {arc['id']}"
            )
        for field in ("shot_event_id", "start_event_id", "end_event_id"):
            if (event_id := arc[field]) is not None and events[event_id][
                "clip_id"
            ] != arc["clip_id"]:
                raise ValueError(
                    f"Flight arc event is outside its clip for arc {arc['id']}"
                )
    for row in tables["net_plane_crossings"]:
        arc = arcs[row["flight_arc_id"]]
        if (
            row["clip_id"] != arc["clip_id"]
            or row["ball_event_id"] != arc["shot_event_id"]
        ):
            raise ValueError(
                f"Net crossing references a different flight arc for crossing {row['id']}"
            )

    for row in tables["shot_geometry_features"]:
        clip_id = row["clip_id"]
        if not readable_geometry(row):
            continue
        linked_arc = arcs.get(row["flight_arc_id"])
        if (
            linked_arc is None
            or linked_arc["clip_id"] != clip_id
            or linked_arc["shot_event_id"] != row["ball_event_id"]
            or events[row["ball_event_id"]]["clip_id"] != clip_id
            or not _pins_match(row["quality_json"], expected[clip_id])
        ):
            raise ValueError(
                f"S4 geometry source evidence differs from ingest for clip {clip_id}"
            )


def _fingerprint(
    tables: Tables, policy: InputPolicy, *, version: str = STATISTICS_VERSION,
    positioning_input: bool = False, fact_policy_sha256: str | None = None,
) -> str:
    payload = {
        table: [
            {
                key: value
                for key, value in row.items()
                if key not in ("created_at", "updated_at")
            }
            for row in tables[table]
        ]
        for table in _input_tables(tables, include_positioning=not positioning_input)
    }
    if not policy.best_estimate:
        for position in payload.get(POSITION_TABLE, ()):
            position.pop("estimation_support", None)
        for identity in payload["player_identity_maps"]:
            if "evidence_json" in identity:
                identity["evidence_json"] = strict_identity_evidence(identity["evidence_json"])
        # Re-ingest and geometry backfill can add samples used only by the best reading.
        # Positioning also uses this strict projection of the input rows.
        for clip in payload["clips"]:
            metadata = clip.get("metadata_json")
            if metadata is not None and "adopted_bounce_positions" in metadata:
                clip["metadata_json"] = {k: v for k, v in metadata.items() if k != "adopted_bounce_positions"}
        for shot in payload["shot_geometry_features"]:
            quality = shot.get("quality_json")
            if quality is not None and "estimation_support" in quality:
                shot["quality_json"] = {k: v for k, v in quality.items() if k != "estimation_support"}
    if "shot_attributions" in tables:
        payload["shot_attributions"] = tables["shot_attributions"]
    fingerprint: str = json_export_sha256(
        {
            "version": version,
            **({"geometry_estimation_version": 4} if policy.best_estimate else {}),
            **({"identity_estimates": "first_serve.v2"} if policy.best_estimate else {}),
            **({"shot_outcomes": "one_sided.v1"} if policy.best_estimate else {}),
            "input_policy": policy.to_record(),
            **({"sequence_estimation": "minimum_rejection_path.v2"}
               if policy.mode == ANNOTATED_SEQUENCE and policy.best_estimate else {}),
            **({"reviewed_estimation": 3} if policy.mode == REVIEWED_SEQUENCE and policy.best_estimate else {}),
            **({"fact_policy_sha256": fact_policy_sha256} if fact_policy_sha256 is not None else {}),
            "definitions": {} if positioning_input else {
                key: definition.definition_version
                for key, definition in METRIC_DEFINITIONS.items()
                if key != POSITION_METRIC or POSITION_TABLE in payload
            },
            "inputs": payload,
        },
    )
    return fingerprint


def positioning_input_sha256(tables: Tables, policy: InputPolicy) -> str:
    version = f"{POSITION_VERSION}/{ZONE_VERSION}"
    # Position observations precede the choice of statistical reading.
    return _fingerprint(tables, replace(policy, best_estimate=False), version=version, positioning_input=True)


def shot_pose_input_sha256(tables: Tables, policy: InputPolicy) -> str:
    """Fingerprint the strict input rows that select and label shot pose samples."""
    return _fingerprint(
        tables, replace(policy, best_estimate=False), version=SHOT_POSE_VERSION, positioning_input=True,
    )


def annotated_sequence_generation(tables: Tables, policy: InputPolicy) -> str:
    """Fingerprint the actual input rows used by the annotated sequence generation."""
    if policy.mode != ANNOTATED_SEQUENCE:
        raise ValueError("An annotated sequence input policy is required")
    return _fingerprint(tables, policy, version=_ANNOTATED_SEQUENCE_VERSION)


def statistics_generation_matches(
    tables: Tables, current_policy: InputPolicy, saved_policy: InputPolicy,
    generation: str | None, *, require_current_version: bool = False,
    fact_policy_sha256: str | None = None,
) -> bool:
    """Check whether the saved generation still describes these validated inputs."""
    if current_policy != saved_policy:
        return False
    if require_current_version or fact_policy_sha256 is not None:
        return generation == _fingerprint(tables, saved_policy, version=PRACTICAL_STATISTICS_VERSION,
                                          fact_policy_sha256=fact_policy_sha256)
    versions: tuple[str, ...]
    if saved_policy.mode == REVIEWED_SEQUENCE:
        versions = (_REVIEWED_SEQUENCE_VERSION,)
    elif saved_policy.mode == ANNOTATED_SEQUENCE:
        versions = (_ANNOTATED_SEQUENCE_VERSION,)
    else:
        versions = (STATISTICS_VERSION, _GEOMETRY_AND_SERVE_EVIDENCE_VERSION)
    return any(
        generation == _fingerprint(tables, saved_policy, version=version)
        for version in (PRACTICAL_STATISTICS_VERSION, *_PREVIOUS_PRACTICAL_STATISTICS_VERSIONS, *versions)
    )


def _cell_key(record: MetricRecord) -> tuple[str, str, str, str | None, str]:
    return (
        record.metric_id,
        record.subject_type,
        record.subject_id,
        record.bin_version,
        json.dumps(record.filters, sort_keys=True),
    )


def _store_cells(
    engine: Engine,
    tables: Tables,
    generation: str,
    cells: list[Cell],
    fact_policy: FactPolicy | None = None,
    fact_policy_payload: bytes | None = None,
) -> list[Row]:
    match = tables["match_contexts"][0]
    match_id, owner_team_id = match["id"], match["owner_team_id"]
    snapshots = DOMAIN_TABLES["metric_snapshots"]
    scope = DOMAIN_TABLES["match_contexts"]
    visibility = (
        "private"
        if any(
            row["visibility"] == "private"
            for table in _input_tables(tables)
            for row in tables[table]
        )
        else "team"
    )
    with engine.begin() as connection:
        connection.execute(
            select(scope.c.id)
            .where(scope.c.id == match_id, scope.c.owner_team_id == owner_team_id)
            .with_for_update()
        ).scalar_one()
        existing = {}
        for row in connection.execute(
            select(snapshots).where(
                snapshots.c.match_context_id == match_id,
                snapshots.c.owner_team_id == owner_team_id,
                snapshots.c.archived.is_(False),
                snapshots.c.filters["generation"].astext == generation,
            )
        ).mappings():
            record = MetricRecord.from_record(row)
            key = _cell_key(record)
            if key in existing:
                raise ValueError("Duplicate cells for this statistics generation")
            existing[key] = (row["id"], record)
        records = [cell.record for cell in cells]
        if fact_policy is not None:
            assert fact_policy_payload is not None
            records = [replace(record, filters={**record.filters, "fact_policy_sha256": fact_policy.sha256})
                       for record in records]
            first = records[0]
            records[0] = replace(first, filters={**first.filters, "fact_policy": fact_policy_payload.decode("utf-8")})
        if existing and {_cell_key(record) for record in records} != existing.keys():
            raise ValueError(
                "Existing statistics generation has a different cell inventory"
            )
        output = []
        for cell, record in zip(cells, records, strict=True):
            found = existing.get(_cell_key(record))
            if found is None:
                row_id = insert_metric_snapshot(
                    connection,
                    owner_team_id=owner_team_id,
                    match_context_id=match_id,
                    record=record,
                    visibility=visibility,
                )
            else:
                row_id, saved = found
                if saved != record:
                    raise ValueError(
                        "Existing statistics generation disagrees with regenerated counts"
                    )
            output.append(
                {
                    "id": row_id,
                    **record.to_record(),
                    "unknown_by_reason": cell.unknown_by_reason,
                }
            )
    return output


def saved_fact_policy(digest: str | None, payloads: Iterable[str]) -> FactPolicy | None:
    documents = tuple(payloads)
    if digest is None and not documents:
        return None
    if digest is None or len(documents) != 1 or not isinstance(documents[0], str):
        raise ValueError("A saved statistics generation requires one pinned fact policy document")
    policy = FactPolicy.load(documents[0].encode("utf-8"))
    if policy.sha256 != digest:
        raise ValueError("The saved fact policy SHA-256 differs from its statistics generation")
    return policy


def _point_result(point: PointFacts) -> Row:
    sequence = point.row["score_source"] == MATCH_SEQUENCE_SOURCE
    return {
        "point_id": point.id,
        **({"estimated_inputs": estimate_records(
            item for inputs in point.play_inputs.values() for item in inputs
        )} if point.play_inputs else {}),
        **({"identity_estimates": estimate_records((
            *point.pair_estimates, *point.team_estimates, *point.server_estimates, *point.receiver_estimates,
        ))} if point.pair_estimates or point.team_estimates or point.server_estimates or point.receiver_estimates else {}),
        "coverage_estimates": estimate_records(point.coverage_estimates),
        "score_status": point.row["score_status"],
        "score_source": point.row["score_source"],
        "score_before": point.row["score_before_json"]
        if sequence or available_score(point.row)
        else None,
        "score_after": point.row["score_after_json"]
        if sequence or available_score(point.row)
        else None,
        SCORE_EVIDENCE: point.row["evidence_json"].get(SCORE_EVIDENCE),
        **({SEQUENCE_BINDING: binding} if (binding := point.row["evidence_json"].get(SEQUENCE_BINDING)) is not None else {}),
        "server_team": point.server,
        "winner_team": point.winner,
        "terminal_cause": point.cause,
        "terminal_cause_source": point.cause_source,
        "terminal_cause_confirmation": point.cause_route,
        "terminal_cause_unknown_reason": point.cause_unknown_reason,
        "outcome_gt_label_id": point.outcome_gt.label_id if point.outcome_gt else None,
        "outcome_gt_label_source_kind": point.outcome_gt.source_kind
        if point.outcome_gt
        else None,
        "outcome_gt_hold": point.outcome_gt_hold,
        "error_assessment": point.assessment,
        "error_assessment_source": point.row["error_assessment_source"]
        if point.assessment
        else None,
        "terminal_ball_event_id": point.terminal_shot_id,
        "terminal_serve_attempt_id": point.terminal_serve_attempt_id,
        "terminal_ball_event_ids": point.terminal_event_ids,
        "terminal_serve_attempt_ids": point.terminal_attempt_ids,
        "unreturned_ball_event_id": point.unreturned_shot_id,
        "winner_ball_event_id": point.terminal_shot_id
        if point.cause == "unreturned"
        else None,
        "terminal_binding_reason": point.terminal_reason,
        "double_fault": point.double_fault,
        "double_fault_confirmation": point.double_fault_route,
        "ace": point.ace,
        "ace_confirmation": point.ace_route,
        "return_in_play": point.return_in_play,
        "return_confirmation": point.return_route,
        "rally_contact_ids": point.rally_contact_ids,
        "rally_completed_ids": point.rally_completed_ids,
        "serve_attempt_ids": [attempt["id"] for attempt in point.attempts],
        "note": point.row["note"] if point.row["score_status"] == "confirmed" else None,
        "manual_point_supplement": point.clip["metadata_json"].get(
            "manual_point_supplement"
        ),
        "diagnostics": point.diagnostics,
    }


def _contact_result(
    contact: Contact, clips: dict[int, Row], *,
    practical_contact: Contact | None, reading: StatisticsReading | None,
) -> Row:
    geometry = contact.geometry
    trajectory, trajectory_hold = shot_trajectory_record(geometry, clips)
    outcome = shot_analysis_outcome(contact)
    practical = practical_shot_outcome(practical_contact, reading) if practical_contact is not None else None
    return {
        "ball_event_id": contact.id,
        "estimated_inputs": estimate_records((
            *contact.estimates, *contact.role_estimates, *contact.immediate_estimates, *contact.line_estimates,
            *((contact.reviewed_out,) if contact.reviewed_out is not None else ()),
            *(item for view in contact.views for item in view.number_estimates),
            *(item for fields in contact.geometry_inputs.values() for item in fields),
            *contact.attribution_inputs("player"), *contact.attribution_inputs("pair"), *contact.attribution_inputs("team"),
        )),
        "point_id": contact.point_id,
        "shot_role": contact.role,
        "shot_role_missing_reason": "shot_role_unknown"
        if contact.role is None and contact.exclusion is None
        else None,
        "immediate_result": contact.immediate,
        "immediate_confirmation_routes": contact.immediate_routes,
        "excluded_reason": contact.exclusion,
        "unknown_reason": contact.eligibility_reason
        if contact.exclusion is None
        else None,
        "shot_geometry_ids": contact.geometry_ids,
        "stroke": contact.stroke,
        "contact_zone": contact.zone.zone,
        "contact_zone_missing_reason": contact.zone.missing_reason,
        "practical_contact_zone": practical_zone(practical_contact, reading)[0] if practical_contact is not None else None,
        "shot_analysis_exclusion": contact.analysis_exclusion,
        "shot_analysis_team": contact.team,
        "shot_analysis_outcome": outcome.to_record(),
        "practical_shot_analysis_outcome": asdict(practical) if practical is not None else None,
        "trajectory_saved": trajectory is not None,
        "trajectory_missing_reason": trajectory_hold,
        "trajectory_evidence": {
            "version": trajectory["version"],
            "source_kind": trajectory["source_kind"],
            "input": trajectory["input"],
            "segment_sample_counts": [len(run) for run in trajectory["segments"]],
        } if trajectory is not None else None,
        "bins": contact.bins,
        "bin_withheld_reasons": contact.bin_reasons,
        "landing_call": contact.landing_call,
        "landing_confirmation": contact.landing_route,
        "geometry_line_call_allowed": contact.geometry_line_call_allowed,
        "outcome_gt_label_ids": [ref.label_id for ref in contact.outcome_gt],
        "landing_missing_reason": (
            contact.landing_geometry["landing_missing_reason"]
            if contact.landing_geometry
            else "geometry_missing"
        ),
        "views": [
            {
                "ball_event_id": view.id,
                "clip_id": view.event["clip_id"],
                "event_stream_id": view.event["event_stream_id"],
                "frame": view.event["frame"],
                "point_id": view.event["point_id"],
                "role": view.role,
                "immediate_result": view.immediate,
                "immediate_confirmation": view.immediate_route,
                "evidence_ball_event_ids": view.evidence_event_ids,
                "serve_attempt_id": view.attempt["id"] if view.attempt else None,
                "serve_context_hold": view.context_hold,
                "attribution": asdict(view.attribution),
            }
            for view in contact.views
        ],
    }


def _availability(tables: Tables, data: StatisticsInput) -> Row:
    """Count actual rows and clips with at least one observation per column."""
    clips = {row["id"]: row for row in tables["clips"]}
    events = {row["id"]: row for row in tables["ball_events"]}
    columns: dict[str, tuple[list[tuple[int, Any]], str]] = {}
    for name, attribute in (
        ("winner_team", "winner"),
        ("server_team", "server"),
        ("terminal_cause", "cause"),
        ("error_assessment", "assessment"),
        ("terminal_ball_event_id", "terminal_shot_id"),
        ("terminal_serve_attempt_id", "terminal_serve_attempt_id"),
        ("double_fault", "double_fault"),
        ("ace", "ace"),
        ("return_in_play", "return_in_play"),
        ("rally_contact_ids", "rally_contact_ids"),
        ("rally_completed_ids", "rally_completed_ids"),
    ):
        columns[f"points.{name}"] = (
            [
                (point.clip["id"], getattr(point, attribute))
                for point in data.local_points.values()
            ],
            "persisted_point_rows",
        )
    for name in ("score_before_json", "score_after_json", "end_frame"):
        columns[f"points.{name}"] = (
            [
                (
                    point.clip["id"],
                    point.row[name]
                    if (
                        point.row["score_status"] == "confirmed"
                        or point.row["score_source"] == MATCH_SEQUENCE_SOURCE
                        or (name != "end_frame" and available_score(point.row))
                    )
                    else None,
                )
                for point in data.local_points.values()
            ],
            "persisted_point_rows",
        )
    for name in ("serve_number", "replay_index", "ball_event_id", "result"):
        columns[f"serve_attempts.{name}"] = (
            [
                (row["clip_id"], row[name] if row[name] != "unknown" else None)
                for row in tables["serve_attempts"]
            ],
            "persisted_serve_attempt_rows",
        )

    views = [
        view
        for contact in data.contacts
        for view in contact.views
        if statistically_eligible(events[view.id]) and (
            events[view.id]["in_point"] or events[view.id]["event_source"] != "annotation"
        )
    ]
    contact_unit = (
        "eligible_predicted_contacts" if any(event["event_source"] != "annotation" for event in events.values())
        else "adopted_in_point_shots"
    )
    for name, attribute in (("role", "role"), ("immediate", "immediate")):
        columns[f"shots.{name}"] = (
            [(view.event["clip_id"], getattr(view, attribute)) for view in views],
            contact_unit,
        )
    for name in ("team", "pair", "player"):
        columns[f"shots.{name}"] = (
            [
                (view.event["clip_id"], getattr(view.attribution, name))
                for view in views
            ],
            contact_unit,
        )
    geometry_ids = {
        row_id for contact in data.contacts for row_id in contact.geometry_ids
    }
    by_shot = {
        row["ball_event_id"]: row
        for row in tables["shot_geometry_features"]
        if row["id"] in geometry_ids
    }
    columns["shots.confirmed_landing_call"] = (
        [
            (view.event["clip_id"], contact.landing_call)
            for contact in data.contacts
            for view in contact.views
            if by_shot.get(view.id, {}).get("landing_source_kind") == "observed"
        ],
        f"{contact_unit}_with_observed_landing",
    )
    line_policy = CONFIRMATION_POLICIES["conditional.landing_out_rate"]
    columns["shots.independently_confirmed_landing_call"] = (
        [
            (
                view.event["clip_id"],
                contact.landing_call
                if contact.landing_route in line_policy.independent
                else None,
            )
            for contact in data.contacts
            for view in contact.views
            if by_shot.get(view.id, {}).get("landing_source_kind") == "observed"
        ],
        f"{contact_unit}_with_observed_landing",
    )
    for name in (
        "contact_x_m",
        "contact_y_m",
        "contact_z_m",
        "contact_height_m",
        "incoming_speed_mps",
        "outgoing_speed_mps",
        "outgoing_heading_rad",
        "first_bounce_frame",
        "first_bounce_x_m",
        "first_bounce_y_m",
        "first_bounce_z_m",
        "landing_depth_m",
        "landing_lane",
        "landing_course",
        "line_margin_m",
        "landing_source_kind",
    ):
        columns[f"geometry.{name}"] = (
            [
                (view.event["clip_id"], by_shot.get(view.id, {}).get(name))
                for view in views
            ],
            contact_unit,
        )
    observed_calls = ("in", *OUT_CAUSES)
    columns["geometry.landing_result"] = (
        [
            (view.event["clip_id"], call if call in observed_calls else None)
            for view in views
            for call in (by_shot.get(view.id, {}).get("landing_result"),)
        ],
        contact_unit,
    )
    for axis in ("contact_height", "landing_lane", "landing_depth", "landing_course"):
        columns[f"bins.{axis}"] = (
            [
                (
                    view.event["clip_id"],
                    by_shot.get(view.id, {}).get("bins_json", {}).get(axis),
                )
                for view in views
            ],
            contact_unit,
        )
    crossings = tables["net_plane_crossings"]
    for name in (
        "fractional_frame",
        "time_s",
        "time_to_net_s",
        "crossing_in_net_span",
        "x_m",
        "z_center_m",
        "net_height_m",
        "net_clearance_center_m",
        "net_clearance_bottom_m",
    ):
        columns[f"net_crossings.{name}"] = (
            [(row["clip_id"], row[name]) for row in crossings],
            "persisted_crossing_rows",
        )
    report = {}
    for name, (values, unit) in columns.items():
        resolved = {key for key, value in values if value is not None}
        available = sum(value is not None for _, value in values)
        report[name] = {
            "unit": unit,
            "available": available,
            "total": len(values),
            "rate": available / len(values) if values else None,
            "clips_available": len(resolved),
            "total_clips": len(clips),
            "clip_rate": len(resolved) / len(clips) if clips else None,
            "clip_ids": [clips[key]["clip_id"] for key in sorted(resolved)],
        }
    return report


def read_statistics_tables(
    connection: Connection,
    match_context_id: int,
    owner_team_id: int,
    mode: str,
    sources: dict[str, tuple[str, ...]] | None,
    outcome_gt: OutcomeGtPolicy | None,
    manifest_sha256: str | None = None,
    *,
    geometry_line_call_reference: bool = False,
    best_estimate: bool = False,
    comparison_estimator: str | None = None,
) -> tuple[dict[str, list[Row]], InputPolicy]:
    """Read a validated generation scope under the selected input policy."""
    tables = export_records(
        connection,
        match_context_id=match_context_id,
        owner_team_id=owner_team_id,
        include_metric_snapshots=False,
        include_outcome_gt=False,
        mode=mode,
    )
    ingest = tables["ingest_runs"][0]
    if manifest_sha256 is not None and ingest["match_manifest_sha256"] != manifest_sha256:
        raise ValueError("Manifest SHA-256 disagrees with the selected ingest run")
    summary = ingest["summary_json"]
    if summary.get("comparison_estimator") != comparison_estimator:
        raise ValueError("Select the estimator of the stored sequence comparison")
    policy = InputPolicy.for_mode(
        mode,
        event_source=summary.get("event_source", "annotation"),
        oracle=summary.get("oracle_clip_boundaries", True),
        sources=sources,
        outcome_gt=outcome_gt,
        geometry_line_call_reference=geometry_line_call_reference,
        best_estimate=best_estimate,
        sequence_identity=summary.get("identity_condition"),
    )
    validate_inputs(tables, policy)
    if policy.mode in SEQUENCE_MODES:
        _validate_sequence_projection(tables)
    _validate_geometry_lineage(connection, tables)
    if "shot_attributions" not in tables and any(
        row["assignment_version"] in ASSIGNMENT_VERSIONS for row in tables["team_pair_assignments"]
    ):
        tables["shot_attributions"] = derive_shot_attributions(tables)
    if policy.outcome_gt is not None:
        tables.update(outcome_gt_records(
            connection,
            owner_team_id=owner_team_id,
            ingest_run_id=ingest["id"],
            point_ids=[row["id"] for row in tables["points"]],
            gt_sha256=policy.outcome_gt.gt_sha256,
            clip_ids=[row["id"] for row in tables["clips"]] if policy.mode == REVIEWED_SEQUENCE else None,
        ))
    if policy.mode == REVIEWED_SEQUENCE:
        from src.tennis_scene.analytics.db.positioning import read_position_rows

        _validate_reviewed_outcomes(tables)
        tables[POSITION_TABLE] = read_position_rows(
            connection, tables["match_contexts"][0], positioning_input_sha256(tables, policy)
        )
    return tables, policy


def _validate_reviewed_outcomes(tables: Tables) -> None:
    [sequence] = tables["match_sequence_runs"]
    [ingest] = tables["ingest_runs"]
    releases = tables["point_outcome_gt_releases"]
    if len(releases) != 1 or (
        releases[0]["summary_json"].get("sequence_result_sha256") != sequence["result_sha256"]
        or releases[0]["release_manifest_sha256"] != ingest["match_manifest_sha256"]
        or sequence["settings"].get("sequence_rules") != "bounded_single_point"
    ):
        raise ValueError("Select an outcome GT release bound to this bounded sequence")
    labels = tables["point_outcome_gt_labels"]
    if Counter(row["clip_id"] for row in labels) != Counter(row["id"] for row in tables["clips"]):
        raise ValueError("Reviewed outcomes must cover the pinned clip inventory")
    projections = {row["id"]: row for row in tables["match_sequence_points"]}
    for label in labels:
        binding = label["evidence_json"].get(SEQUENCE_BINDING)
        if binding is None or binding["point_id"] != label["point_id"]:
            raise ValueError("Reviewed outcome has no valid sequence binding")
        projection = projections.get(binding["projection_id"])
        if binding["projection_id"] is not None and (
            projection is None or (projection["clip_id"], projection["point_id"]) != (label["clip_id"], label["point_id"])
        ):
            raise ValueError("Reviewed outcome is bound to a different point")
        held = binding["hold_reason"] is not None
        if held == (binding["score"] is not None) or (not held and (projection is None or label["point_id"] is None)):
            raise ValueError("An admitted reviewed outcome requires its point and confirmed score")


def _reviewed_outcome_report(tables: Tables, data: StatisticsInput) -> list[Row]:
    [release] = tables["point_outcome_gt_releases"]
    clips = {row["id"]: row["clip_id"] for row in tables["clips"]}
    report = []
    for label in tables["point_outcome_gt_labels"]:
        binding = label["evidence_json"][SEQUENCE_BINDING]
        point = data.local_points.get(label["point_id"])
        winner = point.winner if point is not None else None
        cause = point.cause if point is not None else None
        report.append({
            "clip_id": clips[label["clip_id"]],
            "point_id": label["point_id"],
            "winner_team": winner,
            "winner_source": "projects_json" if winner is not None else None,
            "server_team": point.server if point is not None else None,
            "server_player": point.server_player if point is not None else None,
            "server_player_hold": point.server_player_hold if point is not None else None,
            "score_after": point.row["score_after_json"] if point is not None else None,
            "winner_hold": binding["hold_reason"],
            "terminal_cause": cause,
            "terminal_cause_source": point.cause_source if point is not None else None,
            "terminal_cause_hold": point.cause_unknown_reason if point is not None else binding["hold_reason"],
            "gt_version": release["gt_version"],
            "gt_sha256": release["gt_sha256"],
            "gt_label_id": label["id"],
            "label_source_kind": label["label_source_kind"],
            "confidence": label["confidence"],
        })
    return report


def _validate_sequence_projection(tables: Tables) -> None:
    from src.tennis_scene.analytics.ingest.sequence_store import (
        attempt_columns,
        point_columns,
    )

    [ingest] = tables["ingest_runs"]
    [match] = tables["match_contexts"]
    runs = tables["match_sequence_runs"]
    if len(runs) != 1:
        raise ValueError("Annotated sequence statistics require one persisted sequence run")
    [run] = runs
    if (
        run["input_sha256"] != ingest["derived_inputs_sha256"]
        or run["result_version"] != ingest["definition_version"]
        or run["rule_version"] != match["rules_json"].get("version")
        or run["settings"]["rules"] != match["rules_json"]
        or run["input_pins"]["player_identity_links_sha256"] != ingest["summary_json"]["identity_links_sha256"]
        or run["input_pins"]["reconstruction_manifest_sha256"] != ingest["match_manifest_sha256"]
    ):
        raise ValueError("Annotated sequence result disagrees with its pinned ingest")
    comparison = ingest["summary_json"].get("comparison_estimator")
    if comparison is not None and (
        comparison != run["estimator"]
        or comparison != run["settings"].get("comparison_estimator")
        or "comparison_observation_sha256" not in run["input_pins"]
    ):
        raise ValueError("Sequence comparison estimator or observation pin differs")
    clips = {row["id"]: row for row in tables["clips"]}
    events = {row["id"]: row for row in tables["ball_events"]}
    projected = {row["id"]: row for row in tables["points"]}
    projections = tables["match_sequence_points"]
    if set(clips) != {row["clip_id"] for row in projections} or set(projected) != {
        row["point_id"] for row in projections if row["point_id"] is not None
    }:
        raise ValueError("Annotated sequence rows do not cover the match inventory")
    source_frames = (
        {
            clip_id: {event["source_event_id"]: event["frame"] for event in rows}
            for clip_id, rows in group_rows(tables["ball_events"], "clip_id").items()
        }
        if run["settings"].get("sequence_rules") == "bounded_single_point"
        else None
    )
    by_point = {}
    for row in projections:
        point_id = row["point_id"]
        if (point_id is not None) != row["evidence"]["same_point"]:
            raise ValueError("Annotated sequence point projection disagrees with point correspondence")
        if point_id is None:
            continue
        clip_id = row["clip_id"]
        point = projected[point_id]
        anchor = events[row["anchor_event_id"]]
        fields = point_columns(
            {
                **row,
                "clip_id": clips[clip_id]["clip_id"],
                "anchor_source_event_id": anchor["source_event_id"],
            },
            source_event_frames=source_frames[clip_id] if source_frames is not None else None,
        )
        if (
            anchor["clip_id"] != clip_id or anchor["point_id"] != point_id
            or anchor["frame"] != row["anchor_frame"]
            or any(point[key] != value for key, value in fields.items())
        ):
            raise ValueError("Stored point differs from the annotated sequence projection")
        by_point[point_id] = row
    for attempt in tables["serve_attempts"]:
        event = events[attempt["ball_event_id"]]
        projection = by_point[attempt["point_id"]]["attempts"].get(event["source_event_id"])
        if (
            projection is None or not projection["same_point"]
            or projection["frame"] != event["frame"]
            or any(attempt[key] != value for key, value in attempt_columns(projection).items())
        ):
            raise ValueError("Stored delivery differs from the annotated sequence projection")


def generate_statistics(
    engine: Engine,
    *,
    match_context_id: int,
    owner_team_id: int,
    manifest_sha256: str,
    outcome_gt: OutcomeGtPolicy | None = None,
    identity_manifest_sha256: str | None = None,
    mode: str = "gt",
    input_sources: dict[str, tuple[str, ...]] | None = None,
    geometry_line_call_reference: bool = False,
    best_estimate: bool = False,
    comparison_estimator: str | None = None,
    fact_policy_payload: bytes | None = None,
) -> Row:
    """Generate cells. ``outcome_gt=None`` uses no GT. There is no default policy."""
    if best_estimate and fact_policy_payload is not None:
        raise ValueError("Choose best estimates or a fact policy")
    pin = sha256_value(manifest_sha256, "manifest-sha256")
    with engine.connect() as connection:
        connection.execution_options(isolation_level="REPEATABLE READ")
        tables, policy = read_statistics_tables(
            connection, match_context_id, owner_team_id, mode, input_sources, outcome_gt, pin,
            geometry_line_call_reference=geometry_line_call_reference,
            best_estimate=best_estimate,
            comparison_estimator=comparison_estimator,
        )
    ingest = tables["ingest_runs"][0]
    identity_manifests = {
        digest
        for table in ("team_pair_assignments", "player_identity_maps")
        for row in tables[table]
        if (digest := row["evidence_json"].get("benchmark_manifest_sha256")) is not None
    }
    if identity_manifest_sha256 is not None:
        identity_manifest_sha256 = sha256_value(
            identity_manifest_sha256, "identity-manifest-sha256"
        )
    if identity_manifests != (
        {identity_manifest_sha256} if identity_manifest_sha256 else set()
    ):
        raise ValueError(
            "Specify the SHA-256 of the identity benchmark stored for this match"
        )
    fact_policy = FactPolicy.load(fact_policy_payload) if fact_policy_payload is not None else None
    version = PRACTICAL_STATISTICS_VERSION
    digest = fact_policy.sha256 if fact_policy is not None else None
    generation = _fingerprint(tables, policy, version=version, fact_policy_sha256=digest)
    ledger = statistics_ledger(tables, policy)
    practical = practical_input(tables, ledger, policy, fact_policy)
    data, cells = aggregate_statistics(
        tables, generation=generation, input_policy=policy,
        ledger=ledger, practical=practical,
    )
    snapshots = _store_cells(engine, tables, generation, cells, fact_policy, fact_policy_payload)
    practical_contacts = {view.id: contact for contact in practical.contacts for view in contact.views}
    clips = {row["id"]: row for row in tables["clips"]}
    geometry_report = {"geometry_line_call_comparison": compare_geometry_line_calls(
        data.contacts, clips, policy.sources["line_call"],
    )} if policy.geometry_line_call_reference else {}
    return {
        **geometry_report,
        **({"point_outcomes": _reviewed_outcome_report(tables, data)} if policy.mode == REVIEWED_SEQUENCE else {}),
        "statistics_version": version,
        "estimation_mode": policy.estimation_mode,
        "generation": generation,
        "input_policy": policy.to_record(),
        "fact_policy_sha256": digest,
        "outcome_gt_policy": policy.to_record()["outcome_gt"],
        "outcome_gt_diagnostics": data.outcome_gt_diagnostics,
        "mode": policy.mode,
        "inactive_ball_intervals": [asdict(item) for item in data.inactive_intervals],
        "cell_status_counts": dict(Counter(cell["status"] for cell in snapshots)),
        "estimate_kind_counts": dict(Counter(cell["estimate_kind"] for cell in snapshots)),
        "owner_team_id": owner_team_id,
        "match_context_id": match_context_id,
        "ingest_run_id": ingest["id"],
        "manifest_sha256": pin,
        "identity_manifest_sha256": identity_manifest_sha256,
        "projects_json_sha256": ingest["projects_json_sha256"],
        "manual_supplement_sha256": ingest["manual_supplement_sha256"],
        "clip_count": len(tables["clips"]),
        "clips_by_split": dict(Counter(clip["split"] for clip in tables["clips"])),
        "availability": _availability(tables, data),
        "net_crossing_status_counts": dict(
            Counter(crossing["status"] for crossing in tables["net_plane_crossings"])
        ),
        "net_crossings_outside_span": sum(
            row["crossing_in_net_span"] is False
            for row in tables["net_plane_crossings"]
        ),
        "landing_missing_by_reason": dict(
            Counter(
                contact.landing_geometry["landing_missing_reason"]
                if contact.landing_geometry
                else "geometry_missing"
                for contact in data.contacts
                if contact.exclusion is None
                and (
                    contact.landing_geometry is None
                    or contact.landing_geometry["landing_missing_reason"] is not None
                )
            )
        ),
        "coverage": [
            {
                "point_id": point.id,
                "clip_ids": [view.clip["clip_id"] for view in point.local]
                or [
                    next(
                        clip["clip_id"]
                        for clip in tables["clips"]
                        if clip["id"] == point.clip_id
                    )
                ],
                "match_point_key": point.key.match_point_key if point.key else None,
                "unknown_reason": point.reason,
                "point_row_ids": [view.id for view in point.local],
                "shot_ids": [shot.id for shot in point.shots],
                **({"match_sequence_point_id": point.sequence["id"]} if point.sequence is not None else {}),
            }
            for point in data.points
        ],
        "point_results": [_point_result(point) for point in data.local_points.values()],
        "shot_analysis": shot_analysis_coverage(data.contacts),
        "shot_results": [
            _contact_result(shot, clips, practical_contact=practical_contacts.get(shot.id), reading=practical.reading)
            for shot in data.contacts
        ],
        "metric_snapshots": snapshots,
    }


def _source_location(clip: Row, match: Row, frame: int | None) -> Row | None:
    if frame is None:
        return None
    start, fps = clip["global_start_sec"], clip["fps"]
    time = start + frame / fps
    metadata = clip["metadata_json"]
    origins = {row["camera_id"]: row for row in metadata.get("camera_origins", ())}
    project = {
        row["camera_id"]: row
        for row in match["time_conversion_json"].get("sources", ())
    }
    media = {row["camera_id"]: row for row in metadata.get("source_media", ())}
    cameras = []
    for camera_id in sorted(origins.keys() | project.keys() | media.keys()):
        origin = origins.get(camera_id, {})
        record = {
            "camera_id": camera_id,
            "path": project.get(camera_id, {}).get("path"),
            "clip_media": media.get(camera_id),
            "source_frame": None,
            "source_frame_missing_reason": "camera_origin_unavailable",
        }
        if all(
            key in origin
            for key in (
                "source_frame_start",
                "source_frame_end",
                "source_fps",
                "offset_sec",
            )
        ):
            first, last = origin["source_frame_start"], origin["source_frame_end"]
            transform = {
                "offset_sec": origin["offset_sec"],
                "fps": origin["source_fps"],
                "frame_count": last + 1,
            }
            if (
                source_frame_index(start, **transform) == first
                and source_frame_index(
                    start + (clip["num_frames"] - 1) / fps, **transform
                )
                == last
                and 0 <= frame < clip["num_frames"]
            ):
                record["source_frame"] = source_frame_index(time, **transform)
                record["source_frame_missing_reason"] = None
            else:
                record["source_frame_missing_reason"] = "camera_origin_range_mismatch"
            record["source_fps"] = origin["source_fps"]
            record["source_frame_range"] = [first, last]
        cameras.append(record)
    return {"clip_frame": frame, "global_time_s": time, "cameras": cameras}


class _Evidence:
    def __init__(self, tables: Tables, policy: InputPolicy, fact_policy: FactPolicy | None):
        self.tables = tables
        self.rows = {
            table: {row["id"]: row for row in tables[table]}
            for table in _input_tables(tables)
        }
        self.match = tables["match_contexts"][0]
        ledger = statistics_ledger(tables, policy)
        self.data = statistics_input(tables, input_policy=policy, ledger=ledger)
        practical = practical_input(tables, ledger, policy, fact_policy)
        self.practical_reading = practical.reading
        self.practical_contacts = {view.id: contact for contact in practical.contacts for view in contact.views}
        self.contacts = {
            view.id: contact for contact in self.data.contacts for view in contact.views
        }
        self.points = {
            view.id: point for point in self.data.points for view in point.local
        }

    def clip(self, clip_id: int) -> Row:
        clip = self.rows["clips"][clip_id]
        return {
            "id": clip_id,
            "clip_id": clip["clip_id"],
            "split": clip["split"],
            "global_time_range_s": [clip["global_start_sec"], clip["global_end_sec"]],
            "fps": clip["fps"],
            "start": _source_location(clip, self.match, 0),
            "end": _source_location(clip, self.match, clip["num_frames"] - 1),
            "provenance": clip["metadata_json"],
        }

    def event(self, event_id: int) -> Row:
        row = self.rows["ball_events"][event_id]
        clip = self.rows["clips"][row["clip_id"]]
        return {
            "event": row,
            "event_stream": self.rows["event_streams"].get(row["event_stream_id"]),
            "source": _source_location(clip, self.match, row["frame"]),
            "clip": self.clip(clip["id"]),
        }

    def shot(self, shot_id: int) -> Row:
        record = self.event(shot_id)
        contact = self.contacts.get(shot_id)
        if contact is None:
            return record
        geometry = [
            self.rows["shot_geometry_features"][key] for key in contact.geometry_ids
        ]
        arc_ids = {row["flight_arc_id"] for row in geometry} - {None}
        event_ids = {view.id for view in contact.views} | set(contact.evidence_ids)
        attempts = {view.attempt["id"] for view in contact.views if view.attempt}
        return {
            **record,
            "binding": _contact_result(
                contact, self.rows["clips"], practical_contact=self.practical_contacts.get(contact.id),
                reading=self.practical_reading,
            ),
            "point": self.point(contact.point_id)
            if contact.point_id is not None
            else None,
            ("predicted_contact_evidence" if contact.predicted else "annotation_evidence"): [
                self.event(key) for key in sorted(event_ids - {shot_id})
            ],
            "serve_attempts": [
                self.rows["serve_attempts"][key] for key in sorted(attempts)
            ],
            "geometry": geometry,
            "flight_arcs": [self.rows["flight_arcs"][key] for key in sorted(arc_ids)],
            "net_crossings": [
                row
                for row in self.tables["net_plane_crossings"]
                if row["flight_arc_id"] in arc_ids
            ],
            "court_net_profiles": [
                self.rows["court_net_profiles"][key]
                for key in sorted({row["profile_id"] for row in geometry})
            ],
            "hitter_estimates": self.attribution_rows(
                contact, "shot_hitter_estimates", "hitter_ids"
            ),
            "identity_maps": self.attribution_rows(
                contact, "player_identity_maps", "identity_ids"
            ),
            "pair_assignments": self.attribution_rows(
                contact, "team_pair_assignments", "pair_ids"
            ),
        }

    def attribution_rows(self, contact: Contact, table: str, field: str) -> list[Row]:
        return [
            self.rows[table][key]
            for key in sorted(
                {
                    key
                    for view in contact.views
                    for key in getattr(view.attribution, field)
                }
            )
        ]

    def point(self, point_id: int) -> Row:
        point = self.points[point_id]
        return {
            "point_id": point_id,
            "match_point_key": point.key.match_point_key if point.key else None,
            "views": [
                {
                    "point": view.row,
                    "clip": self.clip(view.clip["id"]),
                    "start": _source_location(
                        view.clip, self.match, view.row["start_frame"]
                    ),
                    "end": _source_location(
                        view.clip, self.match, view.row["end_frame"]
                    ),
                    "binding": _point_result(view),
                    "serve_attempts": view.attempts,
                    **(
                        {
                            "outcome_prediction": self.rows["point_outcome_predictions"][prediction_id],
                            "event_stream": self.rows["event_streams"][
                                self.rows["point_outcome_predictions"][prediction_id]["event_stream_id"]
                            ],
                        }
                        if (prediction_id := view.row["outcome_prediction_id"]) is not None
                        else {}
                    ),
                }
                for view in point.local
            ],
            "contacts": [shot.id for shot in point.shots],
        }

    def outcome_gt_label(self, label_id: int) -> Row:
        label = self.rows["point_outcome_gt_labels"][label_id]
        return {
            "label": label,
            "release": self.rows["point_outcome_gt_releases"][label["release_id"]],
            "serve_attempts": sorted(
                (
                    row
                    for row in self.tables["point_outcome_gt_serve_attempts"]
                    if row["label_id"] == label_id
                ),
                key=lambda row: row["attempt_index"],
            ),
            "point": self.point(label["point_id"]),
        }

    def sequence_point(self, row_id: int) -> Row:
        row = self.rows["match_sequence_points"][row_id]
        clip = self.rows["clips"][row["clip_id"]]
        frame = row["anchor_frame"]
        choices = set(row["evidence"]["option_indices"])
        anchor = self.rows["ball_events"].get(row["anchor_event_id"])

        def covers_anchor(option: Row) -> bool:
            evidence = option["evidence"]
            if anchor is not None and "observation_window" in evidence:
                return anchor["source_event_id"] in evidence["source_event_ids"]
            return bool(option["start_frame"] <= frame < option["stop_frame"])

        options = [
            option for option in self.tables["match_sequence_options"]
            if option["clip_id"] == clip["id"] and (
                option["option_index"] in choices or (
                    option["status"] != "supported" and covers_anchor(option)
                )
            )
        ]
        choice_ids = {option["id"] for option in options}
        sources = {
            key for option in options for key in option["evidence"]["source_event_ids"]
        }
        return {
            "projection": row,
            "run": self.rows["match_sequence_runs"][row["sequence_run_id"]],
            "source": _source_location(clip, self.match, frame),
            "options": options,
            "transitions": [
                edge for edge in self.tables["match_sequence_transitions"] if edge["option_id"] in choice_ids
            ],
            "events": [
                self.event(event["id"]) for event in self.tables["ball_events"]
                if event["clip_id"] == clip["id"] and event["source_event_id"] in sources
            ],
        }

    def item(self, table: str, row_id: int) -> Row:
        if table == POSITION_TABLE:
            row = self.rows[table][row_id]
            clip = self.rows["clips"][row["clip_id"]]
            return {
                "position": row,
                "source": _source_location(clip, self.match, row["frame"]),
                "clip": self.clip(clip["id"]),
            }
        if table == "points":
            return self.point(row_id)
        if table == "point_outcome_gt_labels":
            return self.outcome_gt_label(row_id)
        if table == "match_sequence_points":
            return self.sequence_point(row_id)
        if table == "ball_events":
            return self.shot(row_id)
        if table == "shot_geometry_features":
            geometry = self.rows[table][row_id]
            return {"shot_geometry": geometry, **self.event(geometry["ball_event_id"])}
        if table == "team_pair_assignments":
            assignment = self.rows[table][row_id]
            clip = self.rows["clips"][assignment["clip_id"]]
            return {
                "assignment": assignment,
                "clip": self.clip(clip["id"]),
                "start": _source_location(clip, self.match, assignment["start_frame"]),
                "end": _source_location(clip, self.match, assignment["end_frame"] - 1),
            }
        attempt = self.rows[table][row_id]
        return {
            "serve_attempt": attempt,
            "point": self.point(attempt["point_id"]),
            "shot": self.shot(attempt["ball_event_id"])
            if attempt["ball_event_id"]
            else None,
        }


def statistics_evidence(
    connection: Connection, *, owner_team_id: int, snapshot_id: int
) -> Row:
    rows = query_records(
        connection,
        DOMAIN_TABLES["metric_snapshots"],
        owner_team_id=owner_team_id,
        row_id=snapshot_id,
    )
    if not rows:
        raise ValueError(f"No metric snapshot {snapshot_id} in the requested scope")
    snapshot = rows[0]
    if snapshot["archived"]:
        raise ValueError("Archived metric evidence uses a previous contract. Regenerate with metrics generate.")
    policy = snapshot_policy(snapshot["filters"])
    tables, current_policy = read_statistics_tables(
        connection, snapshot["match_context_id"], owner_team_id,
        policy.mode, dict(policy.sources), policy.outcome_gt,
        geometry_line_call_reference=policy.geometry_line_call_reference,
        best_estimate=policy.best_estimate,
        comparison_estimator=snapshot["filters"].get("comparison_estimator"),
    )
    generation = snapshot["filters"].get("generation")
    digest = snapshot["filters"].get("fact_policy_sha256")
    if not statistics_generation_matches(
        tables, current_policy, policy, generation, require_current_version=True,
        fact_policy_sha256=digest,
    ):
        raise ValueError(
            "Metric evidence uses a previous generation or does not match the current input rows. "
            "Generate statistics for the current inputs."
        )
    fact_policy = None
    if digest is not None:
        snapshots = DOMAIN_TABLES["metric_snapshots"]
        payloads = connection.execute(select(snapshots.c.filters["fact_policy"].astext).where(
            snapshots.c.owner_team_id == owner_team_id,
            snapshots.c.match_context_id == snapshot["match_context_id"],
            snapshots.c.archived.is_(False),
            snapshots.c.filters["generation"].astext == generation,
            snapshots.c.filters.has_key("fact_policy"),
        )).scalars()
        fact_policy = saved_fact_policy(digest, payloads)
    evidence = _Evidence(tables, policy, fact_policy)
    excluded_units = (
        snapshot["filters"].get("confirmation_evidence", {}).get("excluded_units", {})
    )
    items = []
    for group, ids in sorted(snapshot["source_ids"].items()):
        unit = (
            group.removeprefix("numerator_")
            .removeprefix("denominator_")
            .removeprefix("excluded_")
            .removeprefix("support_")
        )
        if unit not in _SOURCE_TABLES:
            raise ValueError(f"Unknown statistics evidence group {group}")
        table = _SOURCE_TABLES[unit]
        for row_id in ids:
            if type(row_id) is not int or row_id not in evidence.rows.get(table, {}):
                raise ValueError(
                    f"Invalid {group} reference {row_id!r} for snapshot {snapshot_id}"
                )
            record = evidence.item(table, row_id)
            if group == f"excluded_{unit}":
                details = excluded_units.get(str(row_id))
                if details is None:
                    raise ValueError(
                        f"Missing confirmation evidence for excluded unit {row_id}"
                    )
                record = {**record, "confirmation": details}
            items.append(
                {
                    "group": group,
                    "table": table,
                    "id": row_id,
                    "record": record,
                }
            )
    ingest = tables["ingest_runs"][0]
    return {
        "metric_snapshot": snapshot,
        "ingest_run": ingest,
        "match_context": evidence.match,
        "evidence": items,
    }
