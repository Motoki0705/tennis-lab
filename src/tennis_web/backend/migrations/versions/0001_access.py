"""Create the Web accounts, access scopes and consent records."""

import sqlalchemy as sa
from alembic import op

revision = "0001_web_access"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    schema = op.get_context().version_table_schema
    accounts = f"{schema}.accounts.id"
    op.create_table(
        "accounts",
        sa.Column(
            "id", sa.Uuid(), server_default=sa.func.gen_random_uuid(), primary_key=True
        ),
        sa.Column("google_sub", sa.Text(), nullable=False, unique=True),
        sa.Column("email", sa.Text(), nullable=False),
        sa.Column("display_name", sa.Text()),
        sa.Column("status", sa.Text(), server_default="pending", nullable=False),
        sa.Column("role", sa.Text(), server_default="player", nullable=False),
        sa.CheckConstraint(
            "status IN ('pending', 'approved', 'stopped')", name="account_status"
        ),
        sa.CheckConstraint("role IN ('player', 'admin')", name="account_role"),
        schema=schema,
    )
    op.create_table(
        "access_requests",
        sa.Column("account_id", sa.Uuid(), sa.ForeignKey(accounts), primary_key=True),
        sa.Column(
            "requested_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("approved_at", sa.DateTime(timezone=True)),
        sa.Column("approved_by", sa.Text()),
        sa.Column("stopped_at", sa.DateTime(timezone=True)),
        sa.Column("stopped_by", sa.Text()),
        sa.CheckConstraint(
            "(approved_at IS NULL) = (approved_by IS NULL)", name="approval_record"
        ),
        sa.CheckConstraint(
            "(stopped_at IS NULL) = (stopped_by IS NULL)", name="stop_record"
        ),
        schema=schema,
    )
    op.create_table(
        "account_players",
        sa.Column("account_id", sa.Uuid(), sa.ForeignKey(accounts), primary_key=True),
        sa.Column("owner_team_id", sa.BigInteger(), primary_key=True),
        sa.Column("identity_scope", sa.Text(), primary_key=True),
        sa.Column("global_player_id", sa.Text(), primary_key=True),
        schema=schema,
    )
    op.create_table(
        "match_grants",
        sa.Column("account_id", sa.Uuid(), sa.ForeignKey(accounts), primary_key=True),
        sa.Column("owner_team_id", sa.BigInteger(), primary_key=True),
        sa.Column("match_context_id", sa.BigInteger(), primary_key=True),
        schema=schema,
    )
    op.create_table(
        "media_consents",
        sa.Column("account_id", sa.Uuid(), sa.ForeignKey(accounts), primary_key=True),
        sa.Column("owner_team_id", sa.BigInteger(), primary_key=True),
        sa.Column("match_context_id", sa.BigInteger(), primary_key=True),
        sa.Column("granted", sa.Boolean(), nullable=False),
        sa.Column(
            "recorded_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("recorded_by", sa.Text(), nullable=False),
        schema=schema,
    )


def downgrade() -> None:
    schema = op.get_context().version_table_schema
    for table in (
        "media_consents",
        "match_grants",
        "account_players",
        "access_requests",
        "accounts",
    ):
        op.drop_table(table, schema=schema)
