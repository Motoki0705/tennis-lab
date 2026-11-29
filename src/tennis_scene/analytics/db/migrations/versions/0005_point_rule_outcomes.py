"""Link automatic point rows to their stored state-machine prediction and stream."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None

_CAUSES = (
    "net_error",
    "out_long",
    "out_wide",
    "out_both",
    "double_fault",
    "unreturned",
    "other",
)


def _cause_pairs(rule: bool) -> str:
    pairs = [(cause, "manual_confirmed") for cause in _CAUSES]
    pairs += [("net_error", "derived_v4_score"), ("double_fault", "derived_v4_score")]
    if rule:
        pairs += [(cause, "point_rule") for cause in _CAUSES]
    pairs.append(("unknown", "unknown"))
    values = ", ".join(f"('{cause}', '{source}')" for cause, source in pairs)
    return f"(terminal_cause, terminal_cause_source) IN ({values})"


_RULE_POINT = (
    "(terminal_cause_source <> 'point_rule' OR outcome_prediction_id IS NOT NULL) "
    "AND (outcome_prediction_id IS NULL OR (terminal_cause_source IN ('point_rule', 'unknown') "
    "AND score_status = 'unknown' AND score_source IS NULL "
    "AND score_before_json IS NULL AND score_after_json IS NULL "
    "AND error_assessment = 'undetermined' AND error_assessment_source IS NULL))"
)


def upgrade() -> None:
    op.create_unique_constraint(
        "uq_event_streams_owner_team_id_clip_id_id",
        "event_streams",
        ["owner_team_id", "clip_id", "id"],
    )
    op.add_column(
        "point_outcome_predictions",
        sa.Column("event_stream_id", sa.BigInteger()),
    )
    op.create_foreign_key(
        "fk_point_outcome_predictions_stream",
        "point_outcome_predictions",
        "event_streams",
        ["owner_team_id", "clip_id", "event_stream_id"],
        ["owner_team_id", "clip_id", "id"],
    )
    op.create_check_constraint(
        "stream_input",
        "point_outcome_predictions",
        "event_stream_id IS NULL OR input_mode = 'auto_events'",
    )

    op.add_column("points", sa.Column("outcome_prediction_id", sa.BigInteger()))
    op.add_column(
        "points",
        sa.Column(
            "evidence_json",
            JSONB(none_as_null=True),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
    )
    op.create_foreign_key(
        "fk_points_owner_team_id_clip_id_outcome_prediction_id",
        "points",
        "point_outcome_predictions",
        ["owner_team_id", "clip_id", "outcome_prediction_id"],
        ["owner_team_id", "clip_id", "id"],
    )
    op.create_unique_constraint(
        "uq_points_owner_team_id_outcome_prediction_id",
        "points",
        ["owner_team_id", "outcome_prediction_id"],
    )
    op.drop_constraint(
        op.f("ck_points_terminal_cause_provenance"), "points", type_="check"
    )
    op.create_check_constraint(
        "terminal_cause_provenance", "points", _cause_pairs(rule=True)
    )
    op.create_check_constraint("rule_point", "points", _RULE_POINT)


def downgrade() -> None:
    op.drop_constraint(op.f("ck_points_rule_point"), "points", type_="check")
    op.drop_constraint(
        op.f("ck_points_terminal_cause_provenance"), "points", type_="check"
    )
    op.create_check_constraint(
        "terminal_cause_provenance", "points", _cause_pairs(rule=False)
    )
    op.drop_constraint(
        "uq_points_owner_team_id_outcome_prediction_id", "points", type_="unique"
    )
    op.drop_constraint(
        "fk_points_owner_team_id_clip_id_outcome_prediction_id",
        "points",
        type_="foreignkey",
    )
    op.drop_column("points", "evidence_json")
    op.drop_column("points", "outcome_prediction_id")
    op.drop_constraint(
        op.f("ck_point_outcome_predictions_stream_input"),
        "point_outcome_predictions",
        type_="check",
    )
    op.drop_constraint(
        "fk_point_outcome_predictions_stream",
        "point_outcome_predictions",
        type_="foreignkey",
    )
    op.drop_column("point_outcome_predictions", "event_stream_id")
    op.drop_constraint(
        "uq_event_streams_owner_team_id_clip_id_id", "event_streams", type_="unique"
    )
