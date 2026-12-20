"""Store hitter posture features and the skeleton window at annotated shot contacts."""

import sqlalchemy as sa
from alembic import op
from alembic.util import CommandError
from sqlalchemy.dialects.postgresql import JSONB

revision = "0020_shot_pose"
down_revision = "0019_position_support"
branch_labels = None
depends_on = None


def _feature(column: str) -> sa.CheckConstraint:
    return sa.CheckConstraint(
        f"({column}_deg IS NULL) <> ({column}_missing_reason IS NULL) AND "
        f"({column}_deg IS NULL OR {column}_deg BETWEEN 0 AND 180)",
        name=column,
    )


def upgrade() -> None:
    op.create_table(
        "shot_pose_samples",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("owner_team_id", sa.BigInteger(), sa.ForeignKey("teams.id"), nullable=False),
        sa.Column("visibility", sa.Text(), nullable=False, server_default="team"),
        sa.Column("match_context_id", sa.BigInteger(), nullable=False),
        sa.Column("clip_id", sa.BigInteger(), nullable=False),
        sa.Column("point_id", sa.BigInteger()),
        sa.Column("ball_event_id", sa.BigInteger(), nullable=False),
        sa.Column("input_sha256", sa.Text(), nullable=False),
        sa.Column("pose_version", sa.Text(), nullable=False),
        sa.Column("frame", sa.Integer(), nullable=False),
        sa.Column("frame_uncertainty", sa.Integer()),
        sa.Column("subtype", sa.Text()),
        sa.Column("stroke", sa.Text()),
        sa.Column("hitter_slot", sa.Integer()),
        sa.Column("local_track_id", sa.Integer()),
        sa.Column("player_id", sa.Text()),
        sa.Column("side", sa.Text()),
        sa.Column("pose_missing_reason", sa.Text()),
        sa.Column("outcome", sa.Text(), nullable=False),
        sa.Column("outcome_basis", sa.Text()),
        sa.Column("miss_kind", sa.Text()),
        sa.Column("outcome_held_reason", sa.Text()),
        sa.Column("trunk_lean_deg", sa.Double()),
        sa.Column("trunk_lean_missing_reason", sa.Text()),
        sa.Column("knee_flexion_deg", sa.Double()),
        sa.Column("knee_flexion_missing_reason", sa.Text()),
        sa.Column("quality_json", JSONB(none_as_null=True), nullable=False),
        sa.Column("skeleton_json", JSONB(none_as_null=True)),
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
            ["owner_team_id", "clip_id", "ball_event_id"],
            ["ball_events.owner_team_id", "ball_events.clip_id", "ball_events.id"],
        ),
        sa.UniqueConstraint("owner_team_id", "input_sha256", "ball_event_id"),
        sa.CheckConstraint("visibility IN ('private', 'team', 'org', 'public')", name="visibility"),
        sa.CheckConstraint("input_sha256 ~ '^[a-f0-9]{64}$'", name="input_sha256"),
        sa.CheckConstraint("pose_version IN ('shot_pose.v1')", name="pose_version"),
        sa.CheckConstraint("side IN ('A', 'B')", name="side"),
        sa.CheckConstraint("outcome IN ('success', 'miss', 'held')", name="outcome"),
        sa.CheckConstraint(
            "outcome_basis IN ('continued_play', 'reviewed_unreturned', 'reviewed_serve_in', "
            "'reviewed_terminal_error', 'reviewed_serve_fault')",
            name="outcome_basis",
        ),
        sa.CheckConstraint(
            "miss_kind IN ('net_error', 'out_long', 'out_wide', 'out_both', 'serve_fault')", name="miss_kind",
        ),
        sa.CheckConstraint("frame >= 0 AND (frame_uncertainty IS NULL OR frame_uncertainty >= 0)", name="frame"),
        sa.CheckConstraint(
            "(hitter_slot IS NULL) = (local_track_id IS NULL) AND (hitter_slot IS NULL OR hitter_slot BETWEEN 0 AND 3)",
            name="hitter_slot",
        ),
        sa.CheckConstraint(
            "(skeleton_json IS NULL) = (pose_missing_reason IS NOT NULL) AND "
            "(pose_missing_reason IS NOT NULL OR hitter_slot IS NOT NULL)",
            name="skeleton",
        ),
        sa.CheckConstraint(
            "(outcome = 'success' AND outcome_basis IN ('continued_play', 'reviewed_unreturned', 'reviewed_serve_in') "
            "AND miss_kind IS NULL AND outcome_held_reason IS NULL) OR "
            "(outcome = 'miss' AND outcome_basis IN ('reviewed_terminal_error', 'reviewed_serve_fault') "
            "AND miss_kind IS NOT NULL AND outcome_held_reason IS NULL) OR "
            "(outcome = 'held' AND outcome_basis IS NULL AND miss_kind IS NULL AND outcome_held_reason IS NOT NULL)",
            name="outcome_label",
        ),
        _feature("trunk_lean"),
        _feature("knee_flexion"),
    )
    op.create_index(
        op.f("ix_shot_pose_samples_owner_team_id_match_context_id_input_sha256"),
        "shot_pose_samples",
        ["owner_team_id", "match_context_id", "input_sha256"],
    )


def downgrade() -> None:
    op.execute("LOCK TABLE shot_pose_samples IN SHARE ROW EXCLUSIVE MODE")
    if op.get_bind().scalar(sa.text("SELECT EXISTS (SELECT 1 FROM shot_pose_samples)")):
        raise CommandError("Shot pose samples require analytics revision 0020_shot_pose")
    op.drop_table("shot_pose_samples")
