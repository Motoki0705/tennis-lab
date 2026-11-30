"""Store the frozen point outcome GT with its source kind beside one ingest run."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import SchemaItem

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

_RELEASES = "point_outcome_gt_releases"
_LABELS = "point_outcome_gt_labels"
_ATTEMPTS = "point_outcome_gt_serve_attempts"
_SHA256_PATTERN = "'^[a-f0-9]{64}$'"


def _common_columns(table: str) -> tuple[SchemaItem, ...]:
    return (
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column(
            "owner_team_id", sa.BigInteger(), sa.ForeignKey("teams.id"), nullable=False
        ),
        sa.Column("visibility", sa.Text(), server_default="team", nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "visibility IN ('private', 'team', 'org', 'public')",
            name=op.f(f"ck_{table}_visibility"),
        ),
    )


def _check(table: str, name: str, condition: str) -> sa.CheckConstraint:
    return sa.CheckConstraint(condition, name=op.f(f"ck_{table}_{name}"))


def _sha256(table: str, column: str) -> sa.CheckConstraint:
    return _check(table, column, f"{column} ~ {_SHA256_PATTERN}")


def upgrade() -> None:
    op.create_table(
        _RELEASES,
        *_common_columns(_RELEASES),
        sa.Column("ingest_run_id", sa.BigInteger(), nullable=False),
        sa.Column("dataset_id", sa.Text(), nullable=False),
        sa.Column("video_id", sa.Text(), nullable=False),
        sa.Column("gt_schema", sa.Text(), nullable=False),
        sa.Column("gt_version", sa.Integer(), nullable=False),
        sa.Column("gt_sha256", sa.Text(), nullable=False),
        sa.Column("protocol", sa.Text(), nullable=False),
        sa.Column("annotation_manifest_sha256", sa.Text(), nullable=False),
        sa.Column("projects_json_sha256", sa.Text(), nullable=False),
        sa.Column("serve_observations_sha256", sa.Text()),
        sa.Column("release_manifest_sha256", sa.Text(), nullable=False),
        sa.Column("release_lineage", sa.Text(), nullable=False),
        sa.Column("adapter_version", sa.Text(), nullable=False),
        sa.Column("summary_json", postgresql.JSONB(none_as_null=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "dataset_id", "video_id", "ingest_run_id"],
            [
                "ingest_runs.owner_team_id",
                "ingest_runs.dataset_id",
                "ingest_runs.video_id",
                "ingest_runs.id",
            ],
        ),
        sa.UniqueConstraint("owner_team_id", "id"),
        sa.UniqueConstraint(
            "owner_team_id",
            "ingest_run_id",
            "gt_schema",
            "gt_version",
            name="uq_point_outcome_gt_releases_version",
        ),
        _check(_RELEASES, "gt_schema", "gt_schema IN ('tennis_point_outcome_gt')"),
        _check(_RELEASES, "gt_version", "gt_version IN (1)"),
        _check(
            _RELEASES,
            "release_lineage",
            "release_lineage IN ('same_release', 'base_release')",
        ),
        _sha256(_RELEASES, "gt_sha256"),
        _sha256(_RELEASES, "annotation_manifest_sha256"),
        _sha256(_RELEASES, "projects_json_sha256"),
        _sha256(_RELEASES, "serve_observations_sha256"),
        _sha256(_RELEASES, "release_manifest_sha256"),
    )
    op.create_index(
        op.f(f"ix_{_RELEASES}_owner_team_id_ingest_run_id"),
        _RELEASES,
        ["owner_team_id", "ingest_run_id"],
    )
    op.create_table(
        _LABELS,
        *_common_columns(_LABELS),
        sa.Column("release_id", sa.BigInteger(), nullable=False),
        sa.Column("clip_id", sa.BigInteger(), nullable=False),
        sa.Column("point_id", sa.BigInteger(), nullable=False),
        sa.Column("point_key", sa.Text(), nullable=False),
        sa.Column("match_point_key", sa.Text()),
        sa.Column("terminal_cause", sa.Text(), nullable=False),
        sa.Column("cause_detail", sa.Text()),
        sa.Column("undetermined_reason", sa.Text()),
        sa.Column("deciding_contact_event_id", sa.BigInteger()),
        sa.Column("deciding_contact_side", sa.Integer()),
        sa.Column("terminal_event_id", sa.BigInteger()),
        sa.Column("terminal_frame", sa.Integer()),
        sa.Column("terminal_time_s", sa.Double()),
        sa.Column("winner_team", sa.Text(), nullable=False),
        sa.Column("winner_side", sa.Integer(), nullable=False),
        sa.Column("winner_consistency", sa.Text(), nullable=False),
        sa.Column("confidence", sa.Text(), nullable=False),
        sa.Column("label_source_kind", sa.Text(), nullable=False),
        sa.Column("reviewer", sa.Text(), nullable=False),
        sa.Column("rationale", sa.Text(), nullable=False),
        sa.Column("evidence_json", postgresql.JSONB(none_as_null=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "release_id"],
            [f"{_RELEASES}.owner_team_id", f"{_RELEASES}.id"],
        ),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "clip_id", "point_id"],
            ["points.owner_team_id", "points.clip_id", "points.id"],
        ),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "clip_id", "deciding_contact_event_id"],
            ["ball_events.owner_team_id", "ball_events.clip_id", "ball_events.id"],
        ),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "clip_id", "terminal_event_id"],
            ["ball_events.owner_team_id", "ball_events.clip_id", "ball_events.id"],
        ),
        sa.UniqueConstraint("owner_team_id", "id"),
        sa.UniqueConstraint("owner_team_id", "clip_id", "id"),
        sa.UniqueConstraint("owner_team_id", "release_id", "point_id"),
        _check(
            _LABELS,
            "terminal_cause",
            "terminal_cause IN ('net_error', 'out_long', 'out_wide', 'out_both', "
            "'double_fault', 'unreturned', 'other', 'unknown')",
        ),
        _check(_LABELS, "confidence", "confidence IN ('high', 'low')"),
        _check(
            _LABELS,
            "label_source_kind",
            "label_source_kind IN ('ai_draft', 'human_reviewed', 'human_corrected')",
        ),
        _check(_LABELS, "winner_team", "winner_team IN ('A', 'B')"),
        _check(_LABELS, "winner_side", "winner_side IN (-1, 1)"),
        _check(_LABELS, "deciding_contact_side", "deciding_contact_side IN (-1, 1)"),
        _check(
            _LABELS,
            "winner_consistency",
            "winner_consistency IN ('consistent', 'conflict')",
        ),
        _check(
            _LABELS,
            "undetermined_reason",
            "(terminal_cause = 'unknown') = (undetermined_reason IS NOT NULL)",
        ),
        _check(
            _LABELS,
            "cause_detail",
            "(terminal_cause IN ('unreturned', 'other')) = (cause_detail IS NOT NULL)",
        ),
        _check(
            _LABELS,
            "reviewer",
            "(label_source_kind = 'ai_draft' AND reviewer LIKE 'ai:_%') "
            "OR (label_source_kind <> 'ai_draft' AND reviewer LIKE 'human:_%')",
        ),
        _check(
            _LABELS,
            "terminal_time",
            "(terminal_frame IS NULL) = (terminal_time_s IS NULL) "
            "AND (terminal_frame IS NULL OR (terminal_frame >= 0 AND terminal_time_s >= 0))",
        ),
    )
    op.create_index(
        op.f(f"ix_{_LABELS}_owner_team_id_clip_id"),
        _LABELS,
        ["owner_team_id", "clip_id"],
    )
    op.create_table(
        _ATTEMPTS,
        *_common_columns(_ATTEMPTS),
        sa.Column("label_id", sa.BigInteger(), nullable=False),
        sa.Column("clip_id", sa.BigInteger(), nullable=False),
        sa.Column("ball_event_id", sa.BigInteger()),
        sa.Column("attempt_index", sa.Integer(), nullable=False),
        sa.Column("serve_number", sa.Integer()),
        sa.Column("replay_index", sa.Integer()),
        sa.Column("result", sa.Text(), nullable=False),
        sa.Column("fault_cause", sa.Text()),
        sa.Column("result_basis", sa.Text(), nullable=False),
        sa.Column("result_evidence_json", postgresql.JSONB(none_as_null=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "clip_id", "label_id"],
            [f"{_LABELS}.owner_team_id", f"{_LABELS}.clip_id", f"{_LABELS}.id"],
        ),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "clip_id", "ball_event_id"],
            ["ball_events.owner_team_id", "ball_events.clip_id", "ball_events.id"],
        ),
        sa.UniqueConstraint("owner_team_id", "label_id", "attempt_index"),
        _check(_ATTEMPTS, "serve_number", "serve_number IN (1, 2)"),
        _check(_ATTEMPTS, "result", "result IN ('in', 'fault', 'let', 'unknown')"),
        _check(
            _ATTEMPTS,
            "result_basis",
            "result_basis IN ('returned_after_bounce', 'visual_ace', 'selected_visual_observation', 'unknown')",
        ),
        _check(
            _ATTEMPTS,
            "result_evidence",
            "jsonb_typeof(result_evidence_json) = 'object' AND "
            "(result_basis <> 'unknown' OR "
            "coalesce(jsonb_typeof(result_evidence_json->'reason') = 'string', false))",
        ),
        _check(
            _ATTEMPTS,
            "fault_cause",
            "fault_cause IN ('net_fault', 'out_long', 'out_wide', 'out_both', 'other')",
        ),
        _check(
            _ATTEMPTS, "fault_cause_result", "result = 'fault' OR fault_cause IS NULL"
        ),
        _check(
            _ATTEMPTS,
            "order",
            "attempt_index >= 0 AND (serve_number IS NULL) = (replay_index IS NULL) "
            "AND (replay_index IS NULL OR replay_index >= 0)",
        ),
    )
    op.create_index(
        op.f(f"ix_{_ATTEMPTS}_owner_team_id_ball_event_id"),
        _ATTEMPTS,
        ["owner_team_id", "ball_event_id"],
    )


def downgrade() -> None:
    op.drop_table(_ATTEMPTS)
    op.drop_table(_LABELS)
    op.drop_table(_RELEASES)
