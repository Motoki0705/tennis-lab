"""Accept medium confidence in point outcome GT."""

import sqlalchemy as sa
from alembic import op
from alembic.util import CommandError

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None

_LABELS = "point_outcome_gt_labels"
_CONFIDENCE = "ck_point_outcome_gt_labels_confidence"


def _constraint(condition: str) -> None:
    op.drop_constraint(op.f(_CONFIDENCE), _LABELS, type_="check")
    op.create_check_constraint(op.f(_CONFIDENCE), _LABELS, condition)


def upgrade() -> None:
    _constraint("confidence IN ('high', 'medium', 'low')")


def downgrade() -> None:
    bind = op.get_bind()
    medium = bind.scalar(sa.text(
        "SELECT count(*) FROM point_outcome_gt_labels WHERE confidence = 'medium'"
    ))
    snapshots = bind.scalar(sa.text(
        "SELECT count(*) FROM metric_snapshots WHERE NOT archived AND ("
        "filters#>>'{input_policy,outcome_gt,min_confidence}' = 'medium' OR "
        "filters#>>'{input_policy,outcome_gt,reference_below_high}' IS NOT NULL)"
    ))
    geometry_snapshots = bind.scalar(sa.text(
        "SELECT count(*) FROM metric_snapshots WHERE NOT archived AND "
        "filters#>>'{input_policy,geometry_line_call_reference}' = 'true'"
    ))
    if medium or snapshots or geometry_snapshots:
        raise CommandError(
            "Cannot downgrade analytics to 0007 with medium-confidence outcome GT labels "
            f"({medium}), active snapshots using newer outcome GT policies ({snapshots}), "
            f"or active snapshots using geometry line-call references ({geometry_snapshots}). "
            "Use a separate database or restore a backup at revision 0007."
        )
    _constraint("confidence IN ('high', 'low')")
