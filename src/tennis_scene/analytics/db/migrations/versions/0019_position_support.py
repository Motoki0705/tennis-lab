"""Keep best-estimate inputs separate from the observed player positions."""

import sqlalchemy as sa
from alembic import op
from alembic.util import CommandError
from sqlalchemy.dialects.postgresql import JSONB

revision = "0019_position_support"
down_revision = "0018_nullable_gt_winner"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("player_position_samples", sa.Column("estimation_support", JSONB(none_as_null=True)))


def downgrade() -> None:
    op.execute("LOCK TABLE player_position_samples IN SHARE ROW EXCLUSIVE MODE")
    if op.get_bind().scalar(sa.text(
        "SELECT EXISTS (SELECT 1 FROM player_position_samples WHERE estimation_support IS NOT NULL)"
    )):
        raise CommandError("Position estimation support requires analytics revision 0019_position_support")
    op.drop_column("player_position_samples", "estimation_support")
