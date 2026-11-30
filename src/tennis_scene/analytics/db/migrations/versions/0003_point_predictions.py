"""Add versioned point outcome and score predictions beside the point ledger."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import SchemaItem

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

_OUTCOMES = "point_outcome_predictions"
_SCORES = "point_score_predictions"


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
        sa.Column("clip_id", sa.BigInteger(), nullable=False),
        sa.Column("estimator_version", sa.Text(), nullable=False),
        sa.Column("input_sha256", sa.Text(), nullable=False),
        sa.Column(
            "provenance_json", postgresql.JSONB(none_as_null=True), nullable=False
        ),
        sa.Column("evidence_json", postgresql.JSONB(none_as_null=True), nullable=False),
        sa.CheckConstraint(
            "visibility IN ('private', 'team', 'org', 'public')",
            name=op.f(f"ck_{table}_visibility"),
        ),
        sa.CheckConstraint(
            "input_sha256 ~ '^[a-f0-9]{64}$'",
            name=op.f(f"ck_{table}_input_sha256"),
        ),
    )


def upgrade() -> None:
    op.create_table(
        _OUTCOMES,
        *_common_columns(_OUTCOMES),
        sa.Column("point_key", sa.Text(), nullable=False),
        sa.Column("match_point_key", sa.Text()),
        sa.Column("input_mode", sa.Text(), nullable=False),
        sa.Column("terminal_cause", sa.Text(), nullable=False),
        sa.Column("winner_side", sa.Integer()),
        sa.Column("terminal_frame", sa.Integer()),
        sa.Column("terminal_time_s", sa.Double()),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "clip_id"], ["clips.owner_team_id", "clips.id"]
        ),
        sa.UniqueConstraint("owner_team_id", "clip_id", "id"),
        sa.UniqueConstraint(
            "owner_team_id",
            "clip_id",
            "point_key",
            "estimator_version",
            "input_mode",
            "input_sha256",
            name="uq_point_outcome_predictions_inputs",
        ),
        sa.CheckConstraint(
            "input_mode IN ('oracle_v4', 'auto_events')",
            name=op.f("ck_point_outcome_predictions_input_mode"),
        ),
        sa.CheckConstraint(
            "terminal_cause IN ('net_error', 'out_long', 'out_wide', 'out_both', "
            "'double_fault', 'unreturned', 'other', 'unknown')",
            name=op.f("ck_point_outcome_predictions_terminal_cause"),
        ),
        sa.CheckConstraint(
            "winner_side IN (-1, 1)",
            name=op.f("ck_point_outcome_predictions_winner_side"),
        ),
        sa.CheckConstraint(
            "terminal_frame >= 0 AND terminal_time_s >= 0",
            name=op.f("ck_point_outcome_predictions_terminal_time"),
        ),
    )
    op.create_index(
        op.f("ix_point_outcome_predictions_owner_team_id_match_point_key"),
        _OUTCOMES,
        ["owner_team_id", "match_point_key"],
    )
    op.create_table(
        _SCORES,
        *_common_columns(_SCORES),
        sa.Column("prediction_id", sa.BigInteger(), nullable=False),
        sa.Column("anchor_policy", sa.Text(), nullable=False),
        sa.Column("server_team", sa.Text()),
        sa.Column("winner_team", sa.Text()),
        sa.Column("score_before_json", postgresql.JSONB(none_as_null=True)),
        sa.Column("score_after_json", postgresql.JSONB(none_as_null=True)),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "clip_id", "prediction_id"],
            [f"{_OUTCOMES}.owner_team_id", f"{_OUTCOMES}.clip_id", f"{_OUTCOMES}.id"],
        ),
        sa.UniqueConstraint(
            "owner_team_id",
            "clip_id",
            "prediction_id",
            "anchor_policy",
            "estimator_version",
            "input_sha256",
            name="uq_point_score_predictions_inputs",
        ),
        sa.CheckConstraint(
            "anchor_policy IN ('P0', 'P1', 'P2')",
            name=op.f("ck_point_score_predictions_anchor_policy"),
        ),
        sa.CheckConstraint(
            "server_team IN ('A', 'B')",
            name=op.f("ck_point_score_predictions_server_team"),
        ),
        sa.CheckConstraint(
            "winner_team IN ('A', 'B')",
            name=op.f("ck_point_score_predictions_winner_team"),
        ),
    )
    op.create_index(
        op.f("ix_point_score_predictions_owner_team_id_clip_id"),
        _SCORES,
        ["owner_team_id", "clip_id"],
    )


def downgrade() -> None:
    op.drop_table(_SCORES)
    op.drop_table(_OUTCOMES)
