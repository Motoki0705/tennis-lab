"""Preserve point-outcome evidence when its winner is unresolved."""

import sqlalchemy as sa
from alembic import op
from alembic.util import CommandError

revision = "0018_nullable_gt_winner"
down_revision = "0017_annotation_names"
branch_labels = None
depends_on = None

_TABLE = "point_outcome_gt_labels"


def upgrade() -> None:
    op.alter_column(_TABLE, "winner_team", existing_type=sa.Text(), nullable=True)
    op.alter_column(_TABLE, "winner_side", existing_type=sa.Integer(), nullable=True)


def downgrade() -> None:
    if op.get_bind().scalar(
        sa.text(
            "SELECT EXISTS (SELECT 1 FROM point_outcome_gt_labels "
            "WHERE winner_team IS NULL OR winner_side IS NULL)"
        )
    ):
        raise CommandError(
            "Outcome labels with an unresolved winner require analytics revision 0018"
        )
    op.alter_column(_TABLE, "winner_team", existing_type=sa.Text(), nullable=False)
    op.alter_column(_TABLE, "winner_side", existing_type=sa.Integer(), nullable=False)
