"""Store frame-specific player position samples and their source evidence."""

import sqlalchemy as sa
from alembic import op
from alembic.util import CommandError
from sqlalchemy.dialects.postgresql import JSONB

revision = "0013_positioning"
down_revision = "0012"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "player_position_samples",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "owner_team_id", sa.BigInteger(), sa.ForeignKey("teams.id"), nullable=False
        ),
        sa.Column("visibility", sa.Text(), nullable=False, server_default="team"),
        sa.Column("match_context_id", sa.BigInteger(), nullable=False),
        sa.Column("clip_id", sa.BigInteger(), nullable=False),
        sa.Column("point_id", sa.BigInteger()),
        sa.Column("event_id", sa.BigInteger()),
        sa.Column("input_sha256", sa.Text(), nullable=False),
        sa.Column("phase", sa.Text(), nullable=False),
        sa.Column("frame", sa.Integer()),
        sa.Column("slot", sa.Integer(), nullable=False),
        sa.Column("local_track_id", sa.Integer()),
        sa.Column("player_id", sa.Text()),
        sa.Column("side", sa.Text()),
        sa.Column("winner_side", sa.Text()),
        sa.Column("outcome", sa.Text()),
        sa.Column("outcome_missing_reason", sa.Text()),
        sa.Column("x", sa.Double()),
        sa.Column("y", sa.Double()),
        sa.Column("missing_reason", sa.Text()),
        sa.Column("zone", sa.Text()),
        sa.Column("zone_missing_reason", sa.Text()),
        sa.Column("quality_json", JSONB(none_as_null=True), nullable=False),
        sa.Column("evidence_json", JSONB(none_as_null=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "match_context_id", "clip_id"],
            ["clips.owner_team_id", "clips.match_context_id", "clips.id"],
        ),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "clip_id", "point_id"],
            ["points.owner_team_id", "points.clip_id", "points.id"],
        ),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "clip_id", "event_id"],
            ["ball_events.owner_team_id", "ball_events.clip_id", "ball_events.id"],
        ),
        sa.UniqueConstraint(
            "owner_team_id",
            "clip_id",
            "input_sha256",
            "phase",
            "event_id",
            "slot",
            name="uq_player_position_samples_moment_slot",
            postgresql_nulls_not_distinct=True,
        ),
        sa.CheckConstraint(
            "visibility IN ('private', 'team', 'org', 'public')", name="visibility"
        ),
        sa.CheckConstraint("input_sha256 ~ '^[a-f0-9]{64}$'", name="input_sha256"),
        sa.CheckConstraint(
            "phase IN ('serve_contact', 'shot_contact', 'point_end')", name="phase"
        ),
        sa.CheckConstraint("side IN ('A', 'B')", name="side"),
        sa.CheckConstraint("winner_side IN ('A', 'B')", name="winner_side"),
        sa.CheckConstraint("outcome IN ('won', 'lost')", name="outcome"),
        sa.CheckConstraint(
            "zone IN ('net_to_service_line', 'service_line_to_baseline', 'behind_baseline')",
            name="zone",
        ),
        sa.CheckConstraint("slot BETWEEN 0 AND 3", name="slot"),
        sa.CheckConstraint(
            "(event_id IS NULL AND frame IS NULL) OR (event_id IS NOT NULL AND frame IS NOT NULL AND frame >= 0)",
            name="event_frame",
        ),
        sa.CheckConstraint(
            "(x IS NULL AND y IS NULL AND missing_reason IS NOT NULL) OR "
            "(x IS NOT NULL AND y IS NOT NULL AND x > '-Infinity'::float8 AND x < 'Infinity'::float8 AND "
            "y > '-Infinity'::float8 AND y < 'Infinity'::float8 AND "
            "frame IS NOT NULL AND side IS NOT NULL AND player_id IS NOT NULL AND missing_reason IS NULL)",
            name="coordinates",
        ),
        sa.CheckConstraint(
            "(zone IS NULL) <> (zone_missing_reason IS NULL) AND (zone IS NULL OR x IS NOT NULL)",
            name="zone_availability",
        ),
        sa.CheckConstraint(
            "(outcome IS NULL AND outcome_missing_reason IS NOT NULL AND (side IS NULL OR winner_side IS NULL)) OR "
            "(side IS NOT NULL AND winner_side IS NOT NULL AND outcome IS NOT NULL AND outcome_missing_reason IS NULL "
            "AND outcome = CASE WHEN side = winner_side THEN 'won' ELSE 'lost' END)",
            name="outcome_availability",
        ),
    )
    op.create_index(
        op.f("ix_player_position_samples_owner_team_id_match_context_id_input_sha256"),
        "player_position_samples",
        ["owner_team_id", "match_context_id", "input_sha256"],
    )


def downgrade() -> None:
    op.execute("LOCK TABLE player_position_samples, metric_snapshots IN SHARE ROW EXCLUSIVE MODE")
    active = op.get_bind().execute(sa.text(
        "SELECT EXISTS (SELECT 1 FROM player_position_samples) OR EXISTS "
        "(SELECT 1 FROM metric_snapshots WHERE metric_id = 'position.zone_share')"
    )).scalar_one()
    if active:
        raise CommandError("Player positions or zone share snapshots require analytics revision 0013_positioning")
    op.drop_table("player_position_samples")
