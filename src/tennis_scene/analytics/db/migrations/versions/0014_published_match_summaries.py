"""Store validated match summaries for the Web match list."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0014_published_match_summaries"
down_revision = "0013_positioning"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "published_match_summaries",
        sa.Column("match_context_id", sa.BigInteger(), nullable=False),
        sa.Column("owner_team_id", sa.BigInteger(), nullable=False),
        sa.Column("input_revision", JSONB(none_as_null=True), nullable=False),
        sa.Column("input_fingerprints", JSONB(none_as_null=True), nullable=False),
        sa.Column("outcome_gt_sha256", sa.Text(), nullable=True),
        sa.Column("summary", JSONB(none_as_null=True), nullable=False),
        sa.PrimaryKeyConstraint("match_context_id", name=op.f("pk_published_match_summaries")),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "match_context_id"], ["match_contexts.owner_team_id", "match_contexts.id"],
            name=op.f("fk_published_match_summaries_owner_team_id_match_context_id"), ondelete="CASCADE",
        ),
    )


def downgrade() -> None:
    op.drop_table("published_match_summaries")
