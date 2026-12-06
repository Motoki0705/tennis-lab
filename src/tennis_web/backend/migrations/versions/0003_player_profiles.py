"""Store player display names within their existing analytics identity scope."""

import sqlalchemy as sa
from alembic import op

revision = "0003_player_profiles"
down_revision = "0002_web_sessions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "player_profiles",
        sa.Column("owner_team_id", sa.BigInteger(), primary_key=True),
        sa.Column("identity_scope", sa.Text(), primary_key=True),
        sa.Column("global_player_id", sa.Text(), primary_key=True),
        sa.Column("display_name", sa.Text(), nullable=False),
        sa.CheckConstraint("length(btrim(display_name)) > 0", name="player_display_name"),
        schema=op.get_context().version_table_schema,
    )


def downgrade() -> None:
    op.drop_table("player_profiles", schema=op.get_context().version_table_schema)
