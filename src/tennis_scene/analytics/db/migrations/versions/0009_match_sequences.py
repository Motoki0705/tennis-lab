"""Add scoped results for annotated match sequence inference."""

import sqlalchemy as sa
from alembic import op
from alembic.util import CommandError
from sqlalchemy.dialects import postgresql

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None

_INGEST_MODE = (
    "CASE coalesce(summary_json->>'input_mode', 'gt') "
    "WHEN 'auto' THEN projects_json_sha256 IS NULL "
    "AND manual_supplement_sha256 IS NULL AND derived_inputs_sha256 IS NOT NULL "
    "WHEN 'gt' THEN projects_json_sha256 IS NOT NULL AND derived_inputs_sha256 IS NULL "
    "WHEN 'hybrid' THEN projects_json_sha256 IS NOT NULL "
)
_ANNOTATED_INGEST = (
    "WHEN 'annotated_sequence' THEN projects_json_sha256 IS NULL "
    "AND manual_supplement_sha256 IS NULL AND derived_inputs_sha256 IS NOT NULL "
)
_CLIP_MODE = (
    "CASE coalesce(metadata_json->>'input_mode', 'gt') "
    "WHEN 'auto' THEN annotation_sha256 IS NULL AND scene_npz_sha256 IS NULL "
    "AND coalesce((metadata_json#>>'{scene_assembly,sha256}') ~ '^[a-f0-9]{64}$', false) "
    "WHEN 'gt' THEN annotation_sha256 IS NOT NULL AND scene_npz_sha256 IS NOT NULL "
    "WHEN 'hybrid' THEN annotation_sha256 IS NOT NULL AND scene_npz_sha256 IS NOT NULL "
)
_ANNOTATED_CLIP = "WHEN 'annotated_sequence' THEN annotation_sha256 IS NOT NULL AND scene_npz_sha256 IS NOT NULL "
_CAUSES = (
    "net_error",
    "out_long",
    "out_wide",
    "out_both",
    "double_fault",
    "unreturned",
    "other",
)


def _replace(table: str, suffix: str, condition: str) -> None:
    name = op.f(f"ck_{table}_{suffix}")
    op.drop_constraint(name, table, type_="check")
    op.create_check_constraint(name, table, condition)


def _policies(*, sequence: bool) -> None:
    _replace(
        "ingest_runs",
        "mode_inputs",
        _INGEST_MODE + (_ANNOTATED_INGEST if sequence else "") + "ELSE false END",
    )
    _replace(
        "clips",
        "mode_inputs",
        _CLIP_MODE + (_ANNOTATED_CLIP if sequence else "") + "ELSE false END",
    )
    modes = (
        "'gt', 'hybrid', 'auto', 'annotated_sequence'"
        if sequence
        else "'gt', 'hybrid', 'auto'"
    )
    gt_free = "NOT IN ('auto', 'annotated_sequence')" if sequence else "<> 'auto'"
    _replace(
        "metric_snapshots",
        "current_input_policy",
        "archived OR coalesce(jsonb_typeof(filters->'input_policy') = 'object' "
        f"AND filters->>'mode' IN ({modes}) "
        "AND filters->>'mode' = filters#>>'{input_policy,mode}' "
        "AND jsonb_typeof(filters#>'{input_policy,outcome_gt}') IN ('null', 'object') "
        f"AND (filters->>'mode' {gt_free} OR filters#>'{{input_policy,outcome_gt}}' = 'null'::jsonb), false)",
    )
    sources = {
        "manual_confirmed": _CAUSES,
        "derived_v4_score": ("net_error", "double_fault"),
        "point_rule": _CAUSES,
        "unknown": ("unknown",),
    }
    if sequence:
        sources["match_sequence"] = _CAUSES
    pairs = ", ".join(
        f"({cause!r}, {source!r})"
        for source, values in sources.items()
        for cause in values
    )
    _replace(
        "points",
        "terminal_cause_provenance",
        f"(terminal_cause, terminal_cause_source) IN ({pairs})",
    )


def upgrade() -> None:
    _policies(sequence=True)
    op.create_table(
        "match_sequence_runs",
        sa.Column("match_context_id", sa.BigInteger(), nullable=False),
        sa.Column("result_version", sa.Text(), nullable=False),
        sa.Column("estimator", sa.Text(), nullable=False),
        sa.Column("rule_version", sa.Text(), nullable=False),
        sa.Column("source_head", sa.Text(), nullable=False),
        sa.Column("input_sha256", sa.Text(), nullable=False),
        sa.Column("result_sha256", sa.Text(), nullable=False),
        sa.Column("rejected_groups", sa.Integer(), nullable=False),
        sa.Column("layer_count", sa.Integer(), nullable=False),
        sa.Column(
            "settings",
            postgresql.JSONB(none_as_null=True, astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "input_pins",
            postgresql.JSONB(none_as_null=True, astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column("owner_team_id", sa.BigInteger(), nullable=False),
        sa.Column("visibility", sa.Text(), server_default="team", nullable=False),
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "input_sha256 ~ '^[a-f0-9]{64}$'",
            name=op.f("ck_match_sequence_runs_input_sha256"),
        ),
        sa.CheckConstraint(
            "result_sha256 ~ '^[a-f0-9]{64}$'",
            name=op.f("ck_match_sequence_runs_result_sha256"),
        ),
        sa.CheckConstraint(
            "visibility IN ('private', 'team', 'org', 'public')",
            name=op.f("ck_match_sequence_runs_visibility"),
        ),
        sa.CheckConstraint(
            "rejected_groups >= 0 AND layer_count > 0",
            name=op.f("ck_match_sequence_runs_graph"),
        ),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "match_context_id"],
            ["match_contexts.owner_team_id", "match_contexts.id"],
            name=op.f("fk_match_sequence_runs_owner_team_id_match_context_id"),
        ),
        sa.ForeignKeyConstraint(
            ["owner_team_id"],
            ["teams.id"],
            name=op.f("fk_match_sequence_runs_owner_team_id"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_match_sequence_runs")),
        sa.UniqueConstraint(
            "owner_team_id",
            "match_context_id",
            "id",
            name=op.f("uq_match_sequence_runs_owner_team_id_match_context_id_id"),
        ),
        sa.UniqueConstraint(
            "owner_team_id",
            "match_context_id",
            name=op.f("uq_match_sequence_runs_owner_team_id_match_context_id"),
        ),
    )
    op.create_table(
        "match_sequence_points",
        sa.Column("sequence_run_id", sa.BigInteger(), nullable=False),
        sa.Column("match_context_id", sa.BigInteger(), nullable=False),
        sa.Column("clip_id", sa.BigInteger(), nullable=False),
        sa.Column("projection_key", sa.Text(), nullable=False),
        sa.Column("anchor_event_id", sa.BigInteger(), nullable=True),
        sa.Column("anchor_frame", sa.Integer(), nullable=True),
        sa.Column("point_id", sa.BigInteger(), nullable=True),
        sa.Column(
            "facts",
            postgresql.JSONB(none_as_null=True, astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "attempts",
            postgresql.JSONB(none_as_null=True, astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "evidence",
            postgresql.JSONB(none_as_null=True, astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column("owner_team_id", sa.BigInteger(), nullable=False),
        sa.Column("visibility", sa.Text(), server_default="team", nullable=False),
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "visibility IN ('private', 'team', 'org', 'public')",
            name=op.f("ck_match_sequence_points_visibility"),
        ),
        sa.CheckConstraint(
            "anchor_frame >= 0", name=op.f("ck_match_sequence_points_anchor_frame")
        ),
        sa.CheckConstraint(
            "point_id IS NULL OR (anchor_event_id IS NOT NULL AND anchor_frame IS NOT NULL)",
            name=op.f("ck_match_sequence_points_projected_anchor"),
        ),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "clip_id", "anchor_event_id"],
            ["ball_events.owner_team_id", "ball_events.clip_id", "ball_events.id"],
            name=op.f("fk_match_sequence_points_owner_team_id_clip_id_anchor_event_id"),
        ),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "clip_id", "point_id"],
            ["points.owner_team_id", "points.clip_id", "points.id"],
            name=op.f("fk_match_sequence_points_owner_team_id_clip_id_point_id"),
        ),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "match_context_id", "clip_id"],
            ["clips.owner_team_id", "clips.match_context_id", "clips.id"],
            name=op.f(
                "fk_match_sequence_points_owner_team_id_match_context_id_clip_id"
            ),
        ),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "match_context_id", "sequence_run_id"],
            [
                "match_sequence_runs.owner_team_id",
                "match_sequence_runs.match_context_id",
                "match_sequence_runs.id",
            ],
            name=op.f(
                "fk_match_sequence_points_owner_team_id_match_context_id_sequence_run_id"
            ),
        ),
        sa.ForeignKeyConstraint(
            ["owner_team_id"],
            ["teams.id"],
            name=op.f("fk_match_sequence_points_owner_team_id"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_match_sequence_points")),
        sa.UniqueConstraint(
            "owner_team_id",
            "point_id",
            name=op.f("uq_match_sequence_points_owner_team_id_point_id"),
        ),
        sa.UniqueConstraint(
            "owner_team_id",
            "sequence_run_id",
            "clip_id",
            "projection_key",
            name=op.f(
                "uq_match_sequence_points_owner_team_id_sequence_run_id_clip_id_projection_key"
            ),
        ),
    )
    op.create_table(
        "match_sequence_options",
        sa.Column("sequence_run_id", sa.BigInteger(), nullable=False),
        sa.Column("match_context_id", sa.BigInteger(), nullable=False),
        sa.Column("clip_id", sa.BigInteger(), nullable=False),
        sa.Column("option_index", sa.Integer(), nullable=False),
        sa.Column("start_frame", sa.Integer(), nullable=False),
        sa.Column("stop_frame", sa.Integer(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column(
            "evidence",
            postgresql.JSONB(none_as_null=True, astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column("owner_team_id", sa.BigInteger(), nullable=False),
        sa.Column("visibility", sa.Text(), server_default="team", nullable=False),
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('supported', 'no_legal_transition', 'no_complete_minimum_path')",
            name=op.f("ck_match_sequence_options_status"),
        ),
        sa.CheckConstraint(
            "visibility IN ('private', 'team', 'org', 'public')",
            name=op.f("ck_match_sequence_options_visibility"),
        ),
        sa.CheckConstraint(
            "option_index >= 0 AND start_frame >= 0 AND start_frame < stop_frame",
            name=op.f("ck_match_sequence_options_window"),
        ),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "match_context_id", "clip_id"],
            ["clips.owner_team_id", "clips.match_context_id", "clips.id"],
            name=op.f(
                "fk_match_sequence_options_owner_team_id_match_context_id_clip_id"
            ),
        ),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "match_context_id", "sequence_run_id"],
            [
                "match_sequence_runs.owner_team_id",
                "match_sequence_runs.match_context_id",
                "match_sequence_runs.id",
            ],
            name=op.f(
                "fk_match_sequence_options_owner_team_id_match_context_id_sequence_run_id"
            ),
        ),
        sa.ForeignKeyConstraint(
            ["owner_team_id"],
            ["teams.id"],
            name=op.f("fk_match_sequence_options_owner_team_id"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_match_sequence_options")),
        sa.UniqueConstraint(
            "owner_team_id",
            "clip_id",
            "sequence_run_id",
            "id",
            name=op.f(
                "uq_match_sequence_options_owner_team_id_clip_id_sequence_run_id_id"
            ),
        ),
        sa.UniqueConstraint(
            "owner_team_id",
            "sequence_run_id",
            "option_index",
            name=op.f(
                "uq_match_sequence_options_owner_team_id_sequence_run_id_option_index"
            ),
        ),
    )
    op.create_table(
        "match_sequence_transitions",
        sa.Column("sequence_run_id", sa.BigInteger(), nullable=False),
        sa.Column("match_context_id", sa.BigInteger(), nullable=False),
        sa.Column("clip_id", sa.BigInteger(), nullable=False),
        sa.Column("option_id", sa.BigInteger(), nullable=False),
        sa.Column("start_layer", sa.Integer(), nullable=False),
        sa.Column("stop_layer", sa.Integer(), nullable=False),
        sa.Column("before_state", sa.Integer(), nullable=False),
        sa.Column("after_state", sa.Integer(), nullable=False),
        sa.Column(
            "before",
            postgresql.JSONB(none_as_null=True, astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "after",
            postgresql.JSONB(none_as_null=True, astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "facts",
            postgresql.JSONB(none_as_null=True, astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "evidence",
            postgresql.JSONB(none_as_null=True, astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column("owner_team_id", sa.BigInteger(), nullable=False),
        sa.Column("visibility", sa.Text(), server_default="team", nullable=False),
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "visibility IN ('private', 'team', 'org', 'public')",
            name=op.f("ck_match_sequence_transitions_visibility"),
        ),
        sa.CheckConstraint(
            "start_layer >= 0 AND start_layer < stop_layer AND before_state >= 0 AND after_state >= 0",
            name=op.f("ck_match_sequence_transitions_edge"),
        ),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "clip_id", "sequence_run_id", "option_id"],
            [
                "match_sequence_options.owner_team_id",
                "match_sequence_options.clip_id",
                "match_sequence_options.sequence_run_id",
                "match_sequence_options.id",
            ],
            name=op.f(
                "fk_match_sequence_transitions_owner_team_id_clip_id_sequence_run_id_option_id"
            ),
        ),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "match_context_id", "clip_id"],
            ["clips.owner_team_id", "clips.match_context_id", "clips.id"],
            name=op.f(
                "fk_match_sequence_transitions_owner_team_id_match_context_id_clip_id"
            ),
        ),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "match_context_id", "sequence_run_id"],
            [
                "match_sequence_runs.owner_team_id",
                "match_sequence_runs.match_context_id",
                "match_sequence_runs.id",
            ],
            name=op.f(
                "fk_match_sequence_transitions_owner_team_id_match_context_id_sequence_run_id"
            ),
        ),
        sa.ForeignKeyConstraint(
            ["owner_team_id"],
            ["teams.id"],
            name=op.f("fk_match_sequence_transitions_owner_team_id"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_match_sequence_transitions")),
        sa.UniqueConstraint(
            "owner_team_id",
            "sequence_run_id",
            "start_layer",
            "stop_layer",
            "before_state",
            "after_state",
            "option_id",
            name=op.f(
                "uq_match_sequence_transitions_owner_team_id_sequence_run_id_start_layer_stop_layer_before_state_after_state_option_id"
            ),
        ),
    )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.scalar(
        sa.text(
            "SELECT EXISTS (SELECT 1 FROM ingest_runs WHERE summary_json->>'input_mode' = 'annotated_sequence') "
            "OR EXISTS (SELECT 1 FROM match_sequence_runs) "
            "OR EXISTS (SELECT 1 FROM metric_snapshots WHERE filters->>'mode' = 'annotated_sequence')"
        )
    ):
        raise CommandError(
            "Cannot downgrade analytics to 0008 with annotated sequence data"
        )
    _policies(sequence=False)
    op.drop_table("match_sequence_transitions")
    op.drop_table("match_sequence_options")
    op.drop_table("match_sequence_points")
    op.drop_table("match_sequence_runs")
