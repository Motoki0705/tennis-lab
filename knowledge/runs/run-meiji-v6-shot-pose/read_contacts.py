"""Capture the scoped analytics contact facts from the pinned read-only V6 DB."""

import argparse
import json
import os
from pathlib import Path

from sqlalchemy import create_engine, select

from src.tennis_scene.analytics.db.models import MatchContext
from src.tennis_scene.analytics.db.statistics import (
    read_statistics_tables,
    statistics_generation_matches,
)
from src.tennis_scene.analytics.statistics_inputs import statistics_input
from src.tennis_web.backend.snapshots import read_generation

RELEASE = "24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955"
RESULT = "647506697e86eaf7a81d105910bfe95c15e74f6a1f99e7b9e3b8c9372f2280a2"
OUTCOME_GT = "897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654"


def capture(connection, team_id, match_id):
    match = (
        connection.execute(
            select(MatchContext.__table__).where(
                MatchContext.owner_team_id == team_id, MatchContext.id == match_id
            )
        )
        .mappings()
        .one()
    )
    generation = read_generation(connection, match)
    policy = generation.policy
    if (
        policy.mode != "reviewed_sequence"
        or policy.sources["point_winner"] != ("projects_json",)
        or policy.outcome_gt is None
        or policy.outcome_gt.gt_sha256 != OUTCOME_GT
        or policy.outcome_gt.min_confidence != "high"
        or set(policy.outcome_gt.sources) != {"human_reviewed", "human_corrected"}
    ):
        raise ValueError(
            "Select the reviewed V6 generation with the pinned outcome policy"
        )
    tables, actual_policy = read_statistics_tables(
        connection,
        match_id,
        team_id,
        policy.mode,
        dict(policy.sources),
        policy.outcome_gt,
        RELEASE,
        geometry_line_call_reference=policy.geometry_line_call_reference,
        comparison_estimator=generation.comparison_estimator,
    )
    if not statistics_generation_matches(tables, actual_policy, policy, generation.id):
        raise ValueError("Stored generation fingerprint is stale")
    [sequence] = tables["match_sequence_runs"]
    if (
        sequence["settings"]["sequence_rules"] != "bounded_single_point"
        or sequence["result_sha256"] != RESULT
    ):
        raise ValueError("Select the pinned bounded_single_point sequence")

    data = statistics_input(tables, input_policy=actual_policy)
    contacts = {view.id: contact for contact in data.contacts for view in contact.views}
    hitters = {row["id"]: row for row in tables["shot_hitter_estimates"]}
    attributions = {row["ball_event_id"]: row for row in tables["shot_attributions"]}
    clips = {row["id"]: row for row in tables["clips"]}
    rows = []
    for event in tables["ball_events"]:
        if (
            event["kind"] != "shot"
            or not event["statistical_eligible"]
            or not event["in_point"]
        ):
            continue
        contact = contacts.get(event["id"])
        attribution = attributions.get(event["id"], {})
        hitter = hitters.get(attribution.get("hitter_estimate_id"), {})
        resolved = hitter.get("resolution_status") == "resolved"
        clip = clips[event["clip_id"]]
        views = contact.views if contact is not None else ()
        geometry = contact.geometry if contact is not None else None
        rows.append(
            {
                "clip": clip["clip_id"],
                "scene_sha256": clip["scene_npz_sha256"],
                "frame": event["frame"],
                "source_event_id": event["source_event_id"],
                "frame_uncertainty": event["frame_uncertainty"],
                "shot_type": event["subtype"],
                "status": event["status"],
                "player_index": hitter["local_player_index"] if resolved else None,
                "track_id": hitter["local_player_id"] if resolved else None,
                "player_id": attribution.get("global_player_id"),
                "hitter_reason": hitter.get("rejection_reason")
                if hitter
                else attribution.get("hitter_missing_reason"),
                "geometry_frame": geometry["contact_frame"]
                if geometry is not None
                else None,
                "eligibility_reason": (
                    contact.exclusion or contact.eligibility_reason
                    if contact is not None
                    else "canonical_contact_missing"
                ),
                "immediate": contact.immediate if contact is not None else None,
                "routes": [route.value for route in contact.immediate_routes]
                if contact is not None
                else [],
                "sources": sorted(
                    {view.immediate_source for view in views if view.immediate_source}
                ),
                "serve_fault_causes": sorted(
                    {
                        attempt["fault_cause"]
                        for attempt in (contact.attempts if contact else ())
                        if attempt["fault_cause"]
                    }
                ),
            }
        )

    if len(clips) != 69 or len(rows) != 330:
        raise ValueError("V6 inventory disagrees with the pinned release")
    if any(len(contact.views) != 1 for contact in data.contacts):
        raise ValueError("The pinned release should have one source view per contact")
    return {
        "schema": "v6_pose_research_contacts.v1",
        "manifest_sha256": RELEASE,
        "sequence_result_sha256": RESULT,
        "outcome_gt_sha256": OUTCOME_GT,
        "generation_id": generation.id,
        "winner_count": sum(point.winner is not None for point in data.points),
        "rows": sorted(
            rows, key=lambda row: (row["clip"], row["frame"], row["source_event_id"])
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team-id", type=int, required=True)
    parser.add_argument("--match-id", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    engine = create_engine(os.environ["POSE_RESEARCH_DATABASE_URL"])
    with engine.connect().execution_options(
        isolation_level="REPEATABLE READ"
    ) as connection:
        connection.exec_driver_sql("SET TRANSACTION READ ONLY")
        if (
            connection.exec_driver_sql("SHOW transaction_read_only").scalar_one()
            != "on"
        ):
            raise RuntimeError("A read-only transaction is required")
        report = capture(connection, args.team_id, args.match_id)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        f"Scoped contact capture: {len(report['rows'])} contacts, read-only transaction"
    )
