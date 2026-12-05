"""Store versioned GT and reviewed outcomes alongside bounded sequences."""

import sqlalchemy as sa
from alembic import op
from alembic.util import CommandError

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None

_RELEASES = "point_outcome_gt_releases"
_LABELS = "point_outcome_gt_labels"
_SNAPSHOTS = "metric_snapshots"


def _replace(table: str, suffix: str, condition: str) -> None:
    name = op.f(f"ck_{table}_{suffix}")
    op.drop_constraint(name, table, type_="check")
    op.create_check_constraint(name, table, condition)


def _policy(*, reviewed: bool) -> None:
    modes = "'gt', 'hybrid', 'auto', 'annotated_sequence'"
    outcome_gt = "filters#>'{input_policy,outcome_gt}'"
    reviewed_gate = ""
    if reviewed:
        modes += ", 'reviewed_sequence'"
        reviewed_gate = (
            " AND (filters->>'mode' <> 'reviewed_sequence' "
            f"OR jsonb_typeof({outcome_gt}) = 'object')"
        )
    _replace(
        _SNAPSHOTS,
        "current_input_policy",
        "archived OR coalesce(jsonb_typeof(filters->'input_policy') = 'object' "
        f"AND filters->>'mode' IN ({modes}) "
        "AND filters->>'mode' = filters#>>'{input_policy,mode}' "
        f"AND jsonb_typeof({outcome_gt}) IN ('null', 'object') "
        "AND (filters->>'mode' NOT IN ('auto', 'annotated_sequence') "
        f"OR {outcome_gt} = 'null'::jsonb){reviewed_gate}, false)",
    )


def upgrade() -> None:
    _replace(_RELEASES, "gt_version", "gt_version IN (1, 2)")
    op.alter_column(_LABELS, "point_id", existing_type=sa.BigInteger(), nullable=True)
    op.create_check_constraint(
        op.f("ck_point_outcome_gt_labels_unlinked_sequence_hold"),
        _LABELS,
        "point_id IS NOT NULL OR coalesce("
        "jsonb_typeof(evidence_json->'sequence_binding') = 'object' "
        "AND jsonb_typeof(evidence_json#>'{sequence_binding,hold_reason}') = 'string', false)",
    )
    op.create_unique_constraint(
        op.f("uq_point_outcome_gt_labels_owner_team_id_release_id_clip_id"),
        _LABELS,
        ["owner_team_id", "release_id", "clip_id"],
    )
    _policy(reviewed=True)


def downgrade() -> None:
    if (
        op.get_bind()
        .execute(
            sa.text(
                "SELECT EXISTS (SELECT 1 FROM point_outcome_gt_releases WHERE gt_version = 2 "
                "OR summary_json ? 'sequence_result_sha256') "
                "OR EXISTS (SELECT 1 FROM metric_snapshots WHERE filters->>'mode' = 'reviewed_sequence')"
            )
        )
        .scalar_one()
    ):
        raise CommandError(
            "Remove reviewed sequence outcomes and GT v2 before downgrading to 0009"
        )
    _policy(reviewed=False)
    op.drop_constraint(
        op.f("uq_point_outcome_gt_labels_owner_team_id_release_id_clip_id"),
        _LABELS,
        type_="unique",
    )
    op.drop_constraint(
        op.f("ck_point_outcome_gt_labels_unlinked_sequence_hold"),
        _LABELS,
        type_="check",
    )
    op.alter_column(_LABELS, "point_id", existing_type=sa.BigInteger(), nullable=False)
    _replace(_RELEASES, "gt_version", "gt_version IN (1)")
