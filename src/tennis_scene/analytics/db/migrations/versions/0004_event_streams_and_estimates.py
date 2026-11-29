"""Store event streams, isolate automatic ingest inputs and persist rate intervals."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

_INGEST_KEY = (
    "owner_team_id",
    "dataset_id",
    "video_id",
    "v4_manifest_sha256",
    "projects_json_sha256",
    "manual_supplement_sha256",
)
_RELEASE_KEY = ("schema_version", "definition_version")
_AVAILABILITY = (
    "(denominator = 0 AND numerator = 0 AND value IS NULL AND status = 'unavailable') "
    "OR (denominator > 0 AND {}"
    "((unknown_count = 0 AND status = 'complete') OR (unknown_count > 0 AND status = 'partial')))"
)


def upgrade() -> None:
    op.drop_constraint("uq_ingest_runs_inputs", "ingest_runs", type_="unique")
    op.alter_column("ingest_runs", "projects_json_sha256", nullable=True)
    op.add_column("ingest_runs", sa.Column("derived_inputs_sha256", sa.Text()))
    op.create_check_constraint(
        "derived_inputs_sha256",
        "ingest_runs",
        "derived_inputs_sha256 ~ '^[a-f0-9]{64}$'",
    )
    op.create_unique_constraint(
        "uq_ingest_runs_inputs",
        "ingest_runs",
        (*_INGEST_KEY, "derived_inputs_sha256", *_RELEASE_KEY),
        postgresql_nulls_not_distinct=True,
    )
    op.alter_column("clips", "annotation_sha256", nullable=True)
    op.alter_column("clips", "scene_npz_sha256", nullable=True)

    op.create_table(
        "event_streams",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column(
            "owner_team_id", sa.BigInteger(), sa.ForeignKey("teams.id"), nullable=False
        ),
        sa.Column("visibility", sa.Text(), server_default="team", nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("clip_id", sa.BigInteger(), nullable=False),
        sa.Column("source_kind", sa.Text(), nullable=False),
        sa.Column("producer", sa.Text(), nullable=False),
        sa.Column("producer_version", sa.Text(), nullable=False),
        sa.Column("input_sha256", sa.Text(), nullable=False),
        sa.Column("confidence", sa.Double()),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("coverage", JSONB(none_as_null=True), nullable=False),
        sa.Column("provenance_json", JSONB(none_as_null=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["owner_team_id", "clip_id"], ["clips.owner_team_id", "clips.id"]
        ),
        sa.UniqueConstraint("owner_team_id", "clip_id", "source_kind", "id"),
        sa.UniqueConstraint("owner_team_id", "clip_id"),
        sa.CheckConstraint(
            "visibility IN ('private', 'team', 'org', 'public')", name="visibility"
        ),
        sa.CheckConstraint(
            "source_kind IN ('annotation', 'rule', 'model')", name="source_kind"
        ),
        sa.CheckConstraint(
            "status IN ('complete', 'partial', 'unavailable')", name="status"
        ),
        sa.CheckConstraint("input_sha256 ~ '^[a-f0-9]{64}$'", name="input_sha256"),
        sa.CheckConstraint("confidence >= 0 AND confidence <= 1", name="confidence"),
        sa.CheckConstraint(
            "btrim(producer) <> '' AND btrim(producer_version) <> ''", name="producer"
        ),
        sa.CheckConstraint("jsonb_typeof(coverage) = 'array'", name="coverage"),
    )
    op.create_index(
        "ix_event_streams_owner_team_id_clip_id_source_kind",
        "event_streams",
        ["owner_team_id", "clip_id", "source_kind"],
    )
    op.add_column("ball_events", sa.Column("event_stream_id", sa.BigInteger()))
    op.add_column("ball_events", sa.Column("statistical_eligible", sa.Boolean()))
    op.add_column("ball_events", sa.Column("confidence", sa.Double()))
    op.create_foreign_key(
        "fk_ball_events_stream",
        "ball_events",
        "event_streams",
        ["owner_team_id", "clip_id", "event_source", "event_stream_id"],
        ["owner_team_id", "clip_id", "source_kind", "id"],
    )
    op.drop_constraint(
        op.f("ck_ball_events_event_source"), "ball_events", type_="check"
    )
    op.create_check_constraint(
        "event_source",
        "ball_events",
        "event_source IN ('annotation', 'rule', 'refiner', 'model')",
    )
    op.create_check_constraint(
        "stream_eligibility",
        "ball_events",
        "event_stream_id IS NULL OR statistical_eligible IS NOT NULL",
    )
    op.create_check_constraint(
        "confidence", "ball_events", "confidence >= 0 AND confidence <= 1"
    )

    op.add_column(
        "metric_snapshots",
        sa.Column("estimate_kind", sa.Text(), server_default="exact", nullable=False),
    )
    op.add_column("metric_snapshots", sa.Column("lower_bound", sa.Double()))
    op.add_column("metric_snapshots", sa.Column("upper_bound", sa.Double()))
    op.execute(
        "UPDATE metric_snapshots SET estimate_kind = 'unavailable' WHERE value IS NULL"
    )
    op.drop_constraint(
        op.f("ck_metric_snapshots_availability"), "metric_snapshots", type_="check"
    )
    op.create_check_constraint(
        "availability", "metric_snapshots", _AVAILABILITY.format("")
    )
    op.create_check_constraint(
        "estimate_kind",
        "metric_snapshots",
        "estimate_kind IN ('exact', 'reference', 'bounds', 'unavailable')",
    )
    op.create_check_constraint(
        "estimate",
        "metric_snapshots",
        "(estimate_kind = 'bounds' AND value IS NULL AND "
        "lower_bound IS NOT NULL AND upper_bound IS NOT NULL AND "
        "0 <= lower_bound AND lower_bound <= upper_bound AND upper_bound <= 1) "
        "OR (estimate_kind <> 'bounds' AND lower_bound IS NULL AND upper_bound IS NULL "
        "AND ((estimate_kind = 'unavailable' AND denominator = 0 AND value IS NULL) "
        "OR (estimate_kind IN ('exact', 'reference') AND denominator > 0 AND value IS NOT NULL)))",
    )


def downgrade() -> None:
    op.drop_constraint(
        op.f("ck_metric_snapshots_estimate"), "metric_snapshots", type_="check"
    )
    op.drop_constraint(
        op.f("ck_metric_snapshots_estimate_kind"), "metric_snapshots", type_="check"
    )
    op.drop_constraint(
        op.f("ck_metric_snapshots_availability"), "metric_snapshots", type_="check"
    )
    op.create_check_constraint(
        "availability",
        "metric_snapshots",
        _AVAILABILITY.format("value IS NOT NULL AND "),
    )
    op.drop_column("metric_snapshots", "upper_bound")
    op.drop_column("metric_snapshots", "lower_bound")
    op.drop_column("metric_snapshots", "estimate_kind")

    op.drop_constraint(op.f("ck_ball_events_confidence"), "ball_events", type_="check")
    op.drop_constraint(
        op.f("ck_ball_events_stream_eligibility"), "ball_events", type_="check"
    )
    op.drop_constraint(
        op.f("ck_ball_events_event_source"), "ball_events", type_="check"
    )
    op.create_check_constraint(
        "event_source",
        "ball_events",
        "event_source IN ('annotation', 'rule', 'refiner')",
    )
    op.drop_constraint("fk_ball_events_stream", "ball_events", type_="foreignkey")
    op.drop_column("ball_events", "confidence")
    op.drop_column("ball_events", "statistical_eligible")
    op.drop_column("ball_events", "event_stream_id")
    op.drop_table("event_streams")

    op.alter_column("clips", "scene_npz_sha256", nullable=False)
    op.alter_column("clips", "annotation_sha256", nullable=False)
    op.drop_constraint("uq_ingest_runs_inputs", "ingest_runs", type_="unique")
    op.drop_constraint(
        op.f("ck_ingest_runs_derived_inputs_sha256"), "ingest_runs", type_="check"
    )
    op.drop_column("ingest_runs", "derived_inputs_sha256")
    op.alter_column("ingest_runs", "projects_json_sha256", nullable=False)
    op.create_unique_constraint(
        "uq_ingest_runs_inputs",
        "ingest_runs",
        (*_INGEST_KEY, *_RELEASE_KEY),
        postgresql_nulls_not_distinct=True,
    )
