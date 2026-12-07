"""Keep successive reviewed labels without invalidating pinned statistics."""

import sqlalchemy as sa
from alembic import op
from alembic.util import CommandError

revision = "0016_outcome_gt_generations"
down_revision = "0015_fact_test_score_receipts"
branch_labels = None
depends_on = None

_RELEASES = "point_outcome_gt_releases"
_VERSION = "uq_point_outcome_gt_releases_version"
_DIGEST = "uq_point_outcome_gt_releases_digest"
_ATTEMPTS = "point_outcome_gt_serve_attempts"
_BASIS = "ck_point_outcome_gt_serve_attempts_result_basis"


def _serve_basis(*, reviewed: bool) -> None:
    values = ["returned_after_bounce", "visual_ace", "selected_visual_observation", "unknown"]
    if reviewed:
        values.append("human_review_correction")
    op.drop_constraint(op.f(_BASIS), _ATTEMPTS, type_="check")
    op.create_check_constraint(op.f(_BASIS), _ATTEMPTS, f"result_basis IN ({', '.join(map(repr, values))})")


def upgrade() -> None:
    op.create_unique_constraint(op.f(_DIGEST), _RELEASES, ["owner_team_id", "ingest_run_id", "gt_sha256"])
    op.drop_constraint(op.f(_VERSION), _RELEASES, type_="unique")
    _serve_basis(reviewed=True)


def downgrade() -> None:
    if op.get_bind().scalar(sa.text(
        "SELECT EXISTS (SELECT 1 FROM point_outcome_gt_releases "
        "GROUP BY owner_team_id, ingest_run_id, gt_schema, gt_version HAVING count(*) > 1) "
        "OR EXISTS (SELECT 1 FROM point_outcome_gt_serve_attempts WHERE result_basis = 'human_review_correction')"
    )):
        raise CommandError("Successive GT revisions and reviewed serves require analytics revision 0016")
    _serve_basis(reviewed=False)
    op.create_unique_constraint(
        op.f(_VERSION), _RELEASES, ["owner_team_id", "ingest_run_id", "gt_schema", "gt_version"],
    )
    op.drop_constraint(op.f(_DIGEST), _RELEASES, type_="unique")
