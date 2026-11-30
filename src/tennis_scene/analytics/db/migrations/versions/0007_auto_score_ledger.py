"""Allow a reconstructed score on a rule point and archive earlier snapshots."""

import sqlalchemy as sa
from alembic import op
from alembic.util import CommandError

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None

_RULE_POINT_0006 = (
    "(terminal_cause_source <> 'point_rule' OR outcome_prediction_id IS NOT NULL) "
    "AND (outcome_prediction_id IS NULL OR (terminal_cause_source IN ('point_rule', 'unknown') "
    "AND score_status = 'unknown' AND score_source IS NULL "
    "AND score_before_json IS NULL AND score_after_json IS NULL "
    "AND error_assessment = 'undetermined' AND error_assessment_source IS NULL))"
)

_RULE_POINT_0007 = (
    "((terminal_cause_source <> 'point_rule' AND score_source IS DISTINCT FROM 'auto_score') "
    "OR outcome_prediction_id IS NOT NULL) "
    "AND (outcome_prediction_id IS NULL OR (terminal_cause_source IN ('point_rule', 'unknown') "
    "AND ((score_status = 'unknown' AND score_source IS NULL "
    "AND score_before_json IS NULL AND score_after_json IS NULL) "
    "OR (score_status = 'auto' AND score_source IS NOT DISTINCT FROM 'auto_score' "
    "AND score_before_json IS NOT NULL AND score_after_json IS NOT NULL "
    "AND server_team IS NOT NULL AND winner_team IS NOT NULL AND match_point_key IS NOT NULL)) "
    "AND error_assessment = 'undetermined' AND error_assessment_source IS NULL))"
)


def _rule_point_constraint(condition: str) -> None:
    op.drop_constraint(op.f("ck_points_rule_point"), "points", type_="check")
    op.create_check_constraint("rule_point", "points", condition)


def upgrade() -> None:
    _rule_point_constraint(_RULE_POINT_0007)
    op.drop_constraint(
        op.f("ck_metric_snapshots_new_snapshots_active"), "metric_snapshots", type_="check"
    )
    op.execute(
        "UPDATE metric_snapshots SET archived = true, "
        "filters = filters || '{\"archived_by_revision\": \"0007\"}'::jsonb "
        "WHERE NOT archived"
    )
    op.create_check_constraint(
        "new_snapshots_active", "metric_snapshots", "NOT archived", postgresql_not_valid=True
    )


def downgrade() -> None:
    bind = op.get_bind()
    blocked = []
    for label, table, condition in (
        ("Auto score ingests", "ingest_runs", "summary_json ? 'score_reconstruction'"),
        ("automatic scores", "points", "score_source = 'auto_score'"),
        (
            "snapshots using Auto scores or new definitions",
            "metric_snapshots",
            "NOT archived AND ("
            "filters#>>'{input_policy,score_anchor_policy}' IS NOT NULL "
            "OR (split_part(metric_id, '.', 1) IN ('game', 'score') AND definition_version <> '1'))",
        ),
    ):
        count = bind.scalar(sa.text(f"SELECT count(*) FROM {table} WHERE {condition}"))
        if count:
            blocked.append(f"{label}: {count}")
    if blocked:
        raise CommandError(
            "Cannot downgrade analytics to 0006 without losing data ("
            + "; ".join(blocked) + "). Use a separate database or restore a backup at revision 0006."
        )
    op.execute(
        "UPDATE metric_snapshots SET archived = false, filters = filters - 'archived_by_revision' "
        "WHERE archived AND filters->>'archived_by_revision' = '0007'"
    )
    _rule_point_constraint(_RULE_POINT_0006)
