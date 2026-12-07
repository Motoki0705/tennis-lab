"""Read and project only evidence tables belonging to the selected scope."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from sqlalchemy import Connection, select

from src.tennis_scene.analytics.events import validate_contact_refinement_scope
from src.tennis_scene.analytics.export import (
    DOMAIN_TABLES,
    Record,
    export_scopes,
    outcome_gt_scopes,
    query_records,
)
from src.tennis_scene.analytics.facts.auto_path import selected_auto_points
from src.tennis_scene.analytics.facts.configuration import ingest_configuration
from src.tennis_scene.analytics.facts.context import Projection, Tables
from src.tennis_scene.analytics.facts.contracts import FactLedger, Scope
from src.tennis_scene.analytics.facts.hold_origins import attach_hold_origins
from src.tennis_scene.analytics.facts.observations import (
    project_contacts,
    project_geometry,
    project_hitters,
    project_pairs,
)
from src.tennis_scene.analytics.facts.outcomes import project_gt_labels, project_points
from src.tennis_scene.analytics.facts.point_origins import PointOrigins
from src.tennis_scene.analytics.facts.reviewed_teams import bound_reviewed_labels
from src.tennis_scene.analytics.facts.saved_predictions import add_saved_predictions
from src.tennis_scene.analytics.facts.sequence_path import sequence_paths
from src.tennis_scene.analytics.facts.serves import project_gt_serves, project_serves
from src.tennis_scene.analytics.facts.shot_outcomes import project_shot_outcomes
from src.tennis_scene.analytics.facts.spatial import (
    project_crossing_times,
    project_position_zones,
)
from src.tennis_scene.analytics.identity.pairs import active_pair_assignments
from src.tennis_scene.analytics.metrics import REVIEWED_SEQUENCE
from src.tennis_scene.analytics.positioning_contract import POSITION_TABLE

if TYPE_CHECKING:
    from src.tennis_scene.analytics.input_policy import InputPolicy
    from src.tennis_scene.analytics.statistics_inputs import StatisticsInput
    from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy

_FACT_TABLES = (
    "match_contexts",
    "clips",
    "points",
    "event_streams",
    "point_outcome_predictions",
    "ball_events",
    "shot_hitter_estimates",
    "court_net_profiles",
    "shot_geometry_features",
    "net_plane_crossings",
    POSITION_TABLE,
    "player_identity_maps",
    "team_pair_assignments",
    "serve_attempts",
    "match_sequence_runs",
    "match_sequence_points",
    "match_sequence_options",
    "match_sequence_transitions",
)


def project_facts(
    tables: Tables, scope: Scope, *, reviewed: bool | None = None,
    reviewed_gt_sha256: str | None = None,
    include_shot_outcomes: bool = False, statistics: StatisticsInput | None = None,
    outcome_gt: OutcomeGtPolicy | None = None,
    statistics_policy: InputPolicy | None = None,
    frozen_policy: bool = False,
) -> FactLedger:
    validate_contact_refinement_scope(
        (stream.get("producer"), stream.get("producer_version"))
        for stream in tables.get("event_streams", ())
    )
    if "team_pair_assignments" in tables:
        tables = {
            **tables,
            "team_pair_assignments": active_pair_assignments(tables["team_pair_assignments"]),
        }
    projection = Projection(tables, frozen_policy=frozen_policy)
    contacts = project_contacts(projection)
    project_hitters(projection, contacts)
    reviewed_labels = (
        bound_reviewed_labels(tables, gt_sha256=reviewed_gt_sha256)
        if reviewed is not False else ()
    )
    if reviewed is True and not reviewed_labels:
        raise ValueError("The selected scope has no reviewed sequence binding")
    selected_gt = (
        statistics_policy.outcome_gt
        if statistics_policy is not None
        else _reviewed_outcome_policy(tables, reviewed_labels, outcome_gt, include_shot_outcomes)
    )
    pairs = project_pairs(projection, reviewed_labels=reviewed_labels)
    landings = project_geometry(projection, contacts)
    project_crossing_times(projection, contacts)
    project_position_zones(projection, contacts)
    paths = sequence_paths(tables, frozen_policy=frozen_policy)
    auto_paths = selected_auto_points(projection)
    sequence = project_points(projection, pairs, paths.selected, auto_paths)
    project_serves(projection, sequence, contacts, landings)
    statistics_labels: set[int] = set()
    if selected_gt is not None:
        release_ids = {
            row["id"] for row in tables.get("point_outcome_gt_releases", ())
            if row["gt_sha256"] == selected_gt.gt_sha256
        }
        statistics_labels.update(
            row["id"] for row in tables.get("point_outcome_gt_labels", ())
            if row["release_id"] in release_ids and row["point_id"] is not None
            and selected_gt.hold(row) is None
        )
    labels = project_gt_labels(projection, sequence, statistics_labels=frozenset(statistics_labels))
    project_gt_serves(projection, labels, contacts)
    add_saved_predictions(projection, landings)
    runs = tables.get("ingest_runs", ())
    configuration = ingest_configuration(runs[0]) if runs else None
    if include_shot_outcomes and statistics is None:
        statistics = _bind_statistics_observations(
            tables, FactLedger(scope, tuple(projection.records.values()), configuration),
            reviewed_labels, selected_gt, statistics_policy,
        )
    if statistics is not None:
        project_shot_outcomes(projection, statistics.contacts, contacts)
    attach_hold_origins(projection, PointOrigins(projection, paths, auto_paths))
    mode = configuration["input_mode"] if configuration is not None else None
    if statistics_policy is not None:
        mode = statistics_policy.mode
    elif reviewed_labels:
        mode = REVIEWED_SEQUENCE
    return FactLedger(scope, tuple(projection.records.values()), configuration, mode)


def _reviewed_outcome_policy(
    tables: Tables, labels: Sequence[Record], outcome_gt: OutcomeGtPolicy | None,
    include_shot_outcomes: bool,
) -> OutcomeGtPolicy | None:
    if not labels:
        return None
    if outcome_gt is not None or not include_shot_outcomes:
        return outcome_gt
    from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy

    releases = {label["release_id"] for label in labels}
    [release] = [row for row in tables["point_outcome_gt_releases"] if row["id"] in releases]
    return OutcomeGtPolicy.from_args(
        release["gt_sha256"], ("human_reviewed", "human_corrected"), "high",
    )


def _bind_statistics_observations(
    tables: Tables, ledger: FactLedger, reviewed_labels: Sequence[Record],
    outcome_gt: OutcomeGtPolicy | None, statistics_policy: InputPolicy | None,
) -> StatisticsInput:
    from src.tennis_scene.analytics.identity.attribution import derive_shot_attributions
    from src.tennis_scene.analytics.input_policy import InputPolicy
    from src.tennis_scene.analytics.statistics_inputs import statistics_input

    inputs = {name: list(rows) for name, rows in tables.items()}
    if "shot_attributions" not in inputs:
        inputs["shot_attributions"] = derive_shot_attributions(tables)
    policy = statistics_policy
    if reviewed_labels and policy is None:
        release_ids = {label["release_id"] for label in reviewed_labels}
        [release] = [row for row in tables["point_outcome_gt_releases"] if row["id"] in release_ids]
        selected = [row for row in tables["point_outcome_gt_labels"] if row["release_id"] == release["id"]]
        label_ids = {label["id"] for label in selected}
        inputs.update(
            point_outcome_gt_releases=[release], point_outcome_gt_labels=selected,
            point_outcome_gt_serve_attempts=[
                row for row in tables["point_outcome_gt_serve_attempts"]
                if row["label_id"] in label_ids
            ],
        )
        [run] = tables["ingest_runs"]
        policy = InputPolicy.for_mode(
            REVIEWED_SEQUENCE, oracle=bool(run["summary_json"].get("oracle_clip_boundaries")),
            outcome_gt=outcome_gt, sequence_identity=run["summary_json"].get("identity_condition"),
        )
    return statistics_input(inputs, input_policy=policy, ledger=ledger)


def statistics_ledger(tables: Tables, policy: InputPolicy) -> FactLedger:
    """Project the same rows and input policy that the statistics reader uses."""
    [match] = tables["match_contexts"]
    scope = Scope(match["owner_team_id"], match["ingest_run_id"], match["id"])
    return project_facts(
        tables, scope, reviewed=policy.mode == REVIEWED_SEQUENCE,
        reviewed_gt_sha256=policy.outcome_gt.gt_sha256 if policy.outcome_gt is not None else None,
        include_shot_outcomes=True, statistics_policy=policy,
    )


def read_facts(
    connection: Connection,
    *,
    ingest_run_id: int | None = None,
    match_context_id: int | None = None,
    owner_team_id: int | None = None,
    reviewed: bool | None = None,
    reviewed_gt_sha256: str | None = None,
) -> FactLedger:
    """Project a fixed scope from the caller's read snapshot."""
    rows, scope = read_fact_tables(
        connection, ingest_run_id=ingest_run_id, match_context_id=match_context_id,
        owner_team_id=owner_team_id,
    )
    return project_facts(
        rows, scope, reviewed=reviewed, reviewed_gt_sha256=reviewed_gt_sha256,
        include_shot_outcomes=True,
    )


def _current_position_rows(rows: list[Record], pairs: list[Record]) -> list[Record]:
    """Select one materialized positioning generation per match in row-ID order."""
    # The writer inserts an entire generation in one transaction under a match lock.
    newest = {row["match_context_id"]: row["input_sha256"] for row in rows}
    current = [row for row in rows if row["input_sha256"] == newest[row["match_context_id"]]]
    pair_ids = {str(row["id"]) for row in pairs}
    stale_matches = set()
    for row in current:
        evidence = row["evidence_json"]
        pair = evidence.get("pair")
        cited = set(evidence.get("team_assignment_ids", ()))
        if pair is not None:
            cited.add(pair["id"])
        if cited - pair_ids:
            stale_matches.add(row["match_context_id"])
    return [row for row in current if row["match_context_id"] not in stale_matches]


def read_fact_tables(
    connection: Connection,
    *,
    ingest_run_id: int | None = None,
    match_context_id: int | None = None,
    owner_team_id: int | None = None,
) -> tuple[dict[str, list[Record]], Scope]:
    """Read the ledger evidence and its ingest pins from one snapshot."""
    if (ingest_run_id is None) == (match_context_id is None):
        raise ValueError("Select exactly one ingest run or match context")
    root_name = "match_contexts" if match_context_id is not None else "ingest_runs"
    root_id = match_context_id if match_context_id is not None else ingest_run_id
    root_rows = query_records(
        connection,
        DOMAIN_TABLES[root_name],
        owner_team_id=owner_team_id,
        row_id=root_id,
    )
    if not root_rows:
        raise ValueError(
            f"No {root_name} record with ID {root_id} in the requested scope"
        )
    [root] = root_rows
    owner = root["owner_team_id"]
    run_id = root["ingest_run_id"] if match_context_id is not None else root["id"]
    conditions = export_scopes(
        owner_team_id=owner,
        ingest_run_id=run_id,
        match_context_id=match_context_id,
        cited_only=True,
    )
    scoped_tables = tuple(
        (DOMAIN_TABLES[name], conditions[name]) for name in _FACT_TABLES
    )
    points, clips = DOMAIN_TABLES["points"], DOMAIN_TABLES["clips"]
    gt_tables = outcome_gt_scopes(
        owner_team_id=owner,
        ingest_run_id=run_id,
        point_ids=select(points.c.id).where(conditions["points"]),
        clip_ids=select(clips.c.id).where(conditions["clips"]),
    )
    rows = {
        table.name: [
            dict(row)
            for row in connection.execute(
                select(table)
                .where(table.c.owner_team_id == owner, predicate)
                .order_by(table.c.id)
            ).mappings()
        ]
        for table, predicate in (*scoped_tables, *gt_tables)
    }
    rows["ingest_runs"] = (
        query_records(connection, DOMAIN_TABLES["ingest_runs"], owner_team_id=owner, row_id=run_id)
        if match_context_id is not None else root_rows
    )
    pairs = active_pair_assignments(rows["team_pair_assignments"])
    rows["team_pair_assignments"] = pairs
    rows[POSITION_TABLE] = _current_position_rows(rows[POSITION_TABLE], pairs)
    return rows, Scope(owner, run_id, match_context_id)
