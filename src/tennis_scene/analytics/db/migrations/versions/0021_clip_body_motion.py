"""Store the compact body and ball motion of each clip for 3D replay."""

import sqlalchemy as sa
from alembic import op
from alembic.util import CommandError
from sqlalchemy.dialects.postgresql import JSONB

revision = "0021_clip_body_motion"
down_revision = "0020_shot_pose"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "clip_body_motions",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("owner_team_id", sa.BigInteger(), sa.ForeignKey("teams.id"), nullable=False),
        sa.Column("visibility", sa.Text(), nullable=False, server_default="team"),
        sa.Column("match_context_id", sa.BigInteger(), nullable=False),
        sa.Column("clip_id", sa.BigInteger(), nullable=False),
        sa.Column("motion_version", sa.Text(), nullable=False),
        sa.Column("frames", sa.Integer(), nullable=False),
        sa.Column("players", sa.Integer(), nullable=False),
        sa.Column("tracks_json", JSONB(none_as_null=True), nullable=False),
        sa.Column("evidence_json", JSONB(none_as_null=True), nullable=False),
        sa.Column("motion_sha256", sa.Text(), nullable=False),
        sa.Column("payload", sa.LargeBinary(), nullable=False),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "match_context_id", "clip_id"],
            ["clips.owner_team_id", "clips.match_context_id", "clips.id"],
        ),
        sa.UniqueConstraint("owner_team_id", "clip_id", "motion_version"),
        sa.CheckConstraint("visibility IN ('private', 'team', 'org', 'public')", name="visibility"),
        sa.CheckConstraint("motion_version IN ('body_motion.v1')", name="motion_version"),
        sa.CheckConstraint("motion_sha256 ~ '^[a-f0-9]{64}$'", name="motion_sha256"),
        sa.CheckConstraint("frames > 0 AND players BETWEEN 1 AND 4 AND octet_length(payload) > 0", name="size"),
    )
    # The payload is already compressed.
    op.execute("ALTER TABLE clip_body_motions ALTER COLUMN payload SET STORAGE EXTERNAL")


def downgrade() -> None:
    op.execute("LOCK TABLE clip_body_motions IN SHARE ROW EXCLUSIVE MODE")
    if op.get_bind().scalar(sa.text("SELECT EXISTS (SELECT 1 FROM clip_body_motions)")):
        raise CommandError("Clip body motions require analytics revision 0021_clip_body_motion")
    op.drop_table("clip_body_motions")
