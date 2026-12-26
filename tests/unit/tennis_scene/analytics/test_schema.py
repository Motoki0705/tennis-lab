from __future__ import annotations

import pytest
from alembic.script import ScriptDirectory
from sqlalchemy import CheckConstraint, DateTime, Index, UniqueConstraint

from src.tennis_scene.analytics.db.connection import migration_config
from src.tennis_scene.analytics.db.models import Base

ACCESS_TABLES = {"organizations", "teams", "users", "team_memberships"}
PUBLISHED_MATCH_SUMMARIES = "published_match_summaries"
REFERENCES = {
    "court_net_profiles": set(),
    "ingest_runs": set(),
    "match_contexts": {"ingest_runs", "court_net_profiles"},
    "clips": {"match_contexts"},
    "points": {"clips", "point_outcome_predictions"},
    "point_outcome_predictions": {"clips", "event_streams"},
    "point_score_predictions": {"point_outcome_predictions"},
    "event_streams": {"clips"},
    "ball_events": {"clips", "points", "event_streams"},
    "match_sequence_runs": {"match_contexts"},
    "match_sequence_points": {"match_sequence_runs", "clips", "points", "ball_events"},
    "match_sequence_options": {"match_sequence_runs", "clips"},
    "match_sequence_transitions": {"match_sequence_runs", "clips", "match_sequence_options"},
    "shot_hitter_estimates": {"ball_events"},
    "flight_arcs": {"clips", "points", "ball_events"},
    "shot_geometry_features": {"ball_events", "flight_arcs", "court_net_profiles"},
    "net_plane_crossings": {"flight_arcs", "ball_events", "court_net_profiles"},
    "player_identity_maps": {"clips"},
    "team_pair_assignments": {"clips", "player_identity_maps"},
    "player_position_samples": {"clips", "points", "ball_events"},
    "shot_pose_samples": {"clips", "points", "ball_events"},
    "clip_body_motions": {"clips"},
    "serve_attempts": {"points", "ball_events"},
    "metric_snapshots": {"match_contexts"},
    "point_outcome_gt_releases": {"ingest_runs"},
    "point_outcome_gt_labels": {"point_outcome_gt_releases", "points", "ball_events"},
    "point_outcome_gt_serve_attempts": {"point_outcome_gt_labels", "ball_events"},
}


def test_analytics_migrations_link_shot_serve_and_positioning_under_one_head() -> None:
    script = ScriptDirectory.from_config(migration_config())
    assert script.revision_map.heads == ("0021_clip_body_motion",)
    assert [revision.revision for revision in script.walk_revisions(base="0010")] == [
        "0021_clip_body_motion", "0020_shot_pose", "0019_position_support",
        "0018_nullable_gt_winner", "0017_annotation_names", "0016_outcome_gt_generations",
        "0015_fact_test_score_receipts", "0014_published_match_summaries",
        "0013_positioning", "0012", "0011", "0010",
    ]


def test_access_tables_have_unique_external_and_membership_keys() -> None:
    tables = Base.metadata.tables
    assert set(tables) == ACCESS_TABLES | {*REFERENCES, PUBLISHED_MATCH_SUMMARIES, "fact_test_score_receipts"}
    keys = {
        "organizations": ("slug",),
        "teams": ("organization_id", "slug"),
        "users": ("external_subject",),
        "team_memberships": ("team_id", "user_id"),
    }
    for table_name, key in keys.items():
        table = tables[table_name]
        assert any(
            isinstance(constraint, UniqueConstraint)
            and tuple(constraint.columns.keys()) == key
            for constraint in table.constraints
        )
    assert set(tables["users"].c.keys()) == {
        "id",
        "external_subject",
        "email",
        "display_name",
        "is_active",
        "created_at",
        "updated_at",
    }
    assert (
        next(iter(tables["teams"].c.organization_id.foreign_keys)).target_fullname
        == "organizations.id"
    )
    assert {fk.target_fullname for fk in tables["team_memberships"].foreign_keys} == {
        "teams.id",
        "users.id",
    }


@pytest.mark.parametrize("table_name", list(REFERENCES))
def test_domain_tables_enforce_ownership_and_index_the_team_prefix(
    table_name: str,
) -> None:
    table = Base.metadata.tables[table_name]
    assert not table.c.owner_team_id.nullable
    assert not table.c.visibility.nullable
    assert table.c.visibility.server_default.arg == "team"
    for column in (table.c.created_at, table.c.updated_at):
        assert isinstance(column.type, DateTime) and column.type.timezone
    assert any(
        isinstance(constraint, CheckConstraint)
        and str(constraint.sqltext)
        == "visibility IN ('private', 'team', 'org', 'public')"
        for constraint in table.constraints
    )
    # PostgreSQL also creates an index for each unique constraint.
    indexes: list[Index | UniqueConstraint] = [
        *table.indexes,
        *(item for item in table.constraints if isinstance(item, UniqueConstraint)),
    ]
    assert any(
        len(index.columns) > 1 and list(index.columns)[0] is table.c.owner_team_id
        for index in indexes
    )
    direct_fk = [
        constraint
        for constraint in table.foreign_key_constraints
        if constraint.referred_table.name == "teams"
    ]
    assert len(direct_fk) == 1
    assert direct_fk[0].elements[0].target_fullname == "teams.id"
    domain_fks = set(table.foreign_key_constraints) - set(direct_fk)
    assert {fk.referred_table.name for fk in domain_fks} == REFERENCES[table_name]
    for fk in domain_fks:
        assert fk.column_keys[0] == "owner_team_id"
        assert fk.elements[0].column.key == "owner_team_id"
