"""Link automatic point rows to their stored state-machine prediction and stream."""

import sqlalchemy as sa
from alembic import op
from alembic.util import CommandError
from sqlalchemy.dialects.postgresql import JSONB

revision = "0006"
down_revision = "0005"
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

_PREVIOUS_METRIC_VERSIONS = {
    "point.played_count": "1",
    "point.win_rate": "1",
    "serve.point_win_rate": "1",
    "return.point_win_rate": "1",
    "serve.first_in_rate": "4",
    "serve.first_point_win_rate": "4",
    "serve.second_point_win_rate": "4",
    "serve.double_fault_rate": "3",
    "serve.ace_rate": "3",
    "return.in_play_rate": "3",
    "point.terminal_cause_count": "3",
    "shot.terminal_error_rate": "3",
    "conditional.shot_error_rate": "4",
    "conditional.landing_out_rate": "4",
}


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

    # The earlier snapshots describe a different input policy and generation.
    # Save their archive provenance so downgrade can restore the former state.
    op.drop_constraint(
        op.f("ck_metric_snapshots_new_snapshots_active"), "metric_snapshots", type_="check"
    )
    op.execute(
        "UPDATE metric_snapshots SET archived = true, "
        "filters = filters || '{\"archived_by_revision\": \"0006\"}'::jsonb "
        "WHERE NOT archived"
    )
    op.create_check_constraint(
        "new_snapshots_active", "metric_snapshots", "NOT archived", postgresql_not_valid=True
    )


def _check_downgrade(bind: sa.Connection) -> None:
    newer_metrics = " OR ".join(
        f"(metric_id = '{metric}' AND definition_version <> '{version}')"
        for metric, version in _PREVIOUS_METRIC_VERSIONS.items()
    )
    sources = "filters#>'{input_policy,sources}'"
    new_sources = " OR ".join(
        f"({sources}->'{fact}') ? 'point_rule'"
        for fact in ("point_winner", "terminal_cause", "serve_attempt")
    )
    guards = (
        ("rule point rows", "points", "outcome_prediction_id IS NOT NULL OR evidence_json <> '{}'"),
        ("stream-linked point predictions", "point_outcome_predictions", "event_stream_id IS NOT NULL"),
        ("rule serve attempts", "serve_attempts", "source_kind = 'point_rule'"),
        (
            "snapshots using rule evidence or new definitions",
            "metric_snapshots",
            f"NOT archived AND (({newer_metrics}) OR ({new_sources}) OR "
            f"({sources}->'point_winner') IS DISTINCT FROM ({sources}->'score'))",
        ),
    )
    blocked = []
    for label, table, condition in guards:
        count = bind.scalar(sa.text(f"SELECT count(*) FROM {table} WHERE {condition}"))
        if count:
            blocked.append(f"{label}: {count}")
    if blocked:
        raise CommandError(
            "Cannot downgrade analytics to 0005 without losing data ("
            + "; ".join(blocked)
            + "). Use a separate database or restore a backup at revision 0005."
        )


def downgrade() -> None:
    _check_downgrade(op.get_bind())
    op.execute(
        "UPDATE metric_snapshots SET filters = filters #- '{input_policy,sources,point_winner}' "
        "WHERE NOT archived"
    )
    op.execute(
        "UPDATE metric_snapshots SET archived = false, filters = filters - 'archived_by_revision' "
        "WHERE archived AND filters->>'archived_by_revision' = '0006'"
    )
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
