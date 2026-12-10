"""Preserve one test scoring receipt per benchmark and input mode."""

import sqlalchemy as sa
from alembic import op
from alembic.util import CommandError
from sqlalchemy.dialects.postgresql import JSONB

revision = "0015_fact_test_score_receipts"
down_revision = "0014_published_match_summaries"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "fact_test_score_receipts",
        sa.Column("benchmark_sha256", sa.Text(), nullable=False),
        sa.Column("input_mode", sa.Text(), nullable=False),
        sa.Column("receipt", JSONB(none_as_null=True), nullable=False),
        sa.PrimaryKeyConstraint(
            "benchmark_sha256", "input_mode", name=op.f("pk_fact_test_score_receipts")
        ),
    )


def downgrade() -> None:
    if (
        op.get_bind()
        .execute(sa.text("SELECT 1 FROM fact_test_score_receipts LIMIT 1"))
        .first()
    ):
        raise CommandError(
            "Fact test score receipts require analytics revision 0015_fact_test_score_receipts"
        )
    op.drop_table("fact_test_score_receipts")
