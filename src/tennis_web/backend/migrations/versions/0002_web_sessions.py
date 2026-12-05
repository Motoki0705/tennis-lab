"""Store revocable Google sessions in the Web schema."""

import sqlalchemy as sa
from alembic import op

revision = "0002_web_sessions"
down_revision = "0001_web_access"
branch_labels = None
depends_on = None


def upgrade() -> None:
    schema = op.get_context().version_table_schema
    op.create_table(
        "sessions",
        sa.Column(
            "id", sa.Uuid(), server_default=sa.func.gen_random_uuid(), primary_key=True
        ),
        sa.Column("google_sub", sa.Text(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        schema=schema,
    )
    op.create_index("ix_sessions_google_sub", "sessions", ["google_sub"], schema=schema)


def downgrade() -> None:
    op.drop_table("sessions", schema=op.get_context().version_table_schema)
