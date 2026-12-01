"""Store event streams, isolate automatic ingest inputs and persist rate intervals."""

import json
import re

import sqlalchemy as sa
from alembic import op
from alembic.util import CommandError
from sqlalchemy.dialects.postgresql import JSONB

revision = "0005"
down_revision = "0004"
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
_INGEST_MODE_INPUTS = (
    "CASE coalesce(summary_json->>'input_mode', 'gt') "
    "WHEN 'auto' THEN projects_json_sha256 IS NULL "
    "AND manual_supplement_sha256 IS NULL AND derived_inputs_sha256 IS NOT NULL "
    "WHEN 'gt' THEN projects_json_sha256 IS NOT NULL AND derived_inputs_sha256 IS NULL "
    "WHEN 'hybrid' THEN projects_json_sha256 IS NOT NULL "
    "ELSE false END"
)
_CLIP_MODE_INPUTS = (
    "CASE coalesce(metadata_json->>'input_mode', 'gt') "
    "WHEN 'auto' THEN annotation_sha256 IS NULL AND scene_npz_sha256 IS NULL "
    "AND coalesce((metadata_json#>>'{scene_assembly,sha256}') ~ '^[a-f0-9]{64}$', false) "
    "WHEN 'gt' THEN annotation_sha256 IS NOT NULL AND scene_npz_sha256 IS NOT NULL "
    "WHEN 'hybrid' THEN annotation_sha256 IS NOT NULL AND scene_npz_sha256 IS NOT NULL "
    "ELSE false END"
)
_RATE_METRICS = (
    "point.win_rate", "serve.point_win_rate", "serve.first_in_rate",
    "serve.first_point_win_rate", "serve.second_point_win_rate", "serve.double_fault_rate",
    "serve.ace_rate", "return.point_win_rate", "return.in_play_rate", "shot.type_share",
    "shot.terminal_error_rate", "conditional.point_win_rate", "game.service_win_rate",
    "game.return_win_rate", "score.break_point_conversion_rate",
    "score.break_point_saved_rate", "score.game_point_conversion_rate",
    "score.match_point_conversion_rate", "conditional.shot_error_rate",
    "conditional.landing_out_rate", "conditional.landing_geometry_out_rate",
    "conditional.landing_point_win_rate",
)
_VERSIONED_IN_0005 = {
    "serve.first_in_rate": "3",
    "serve.first_point_win_rate": "3",
    "serve.second_point_win_rate": "3",
    "serve.double_fault_rate": "2",
    "serve.ace_rate": "2",
    "return.in_play_rate": "2",
    "shot.count": "1",
    "shot.type_share": "1",
    "shot.terminal_error_rate": "2",
    "conditional.shot_error_rate": "3",
    "conditional.landing_out_rate": "3",
}


def _coverage(frames: int, unlabelable: object) -> list[list[int]] | None:
    if not isinstance(unlabelable, list):
        return None
    spans = []
    for interval in unlabelable:
        if not isinstance(interval, dict):
            return None
        start, end = interval.get("start"), interval.get("end")
        if type(start) is not int or type(end) is not int or not 0 <= start <= end < frames:
            return None
        spans.append((start, end + 1))
    coverage = []
    cursor = 0
    for start, end in sorted(spans):
        if cursor < start:
            coverage.append([cursor, start])
        cursor = max(cursor, end)
    if cursor < frames:
        coverage.append([cursor, frames])
    return coverage


def _backfill_annotation_streams(bind: sa.Connection) -> None:
    clips = bind.execute(sa.text("""
        SELECT clip.id, clip.owner_team_id, clip.visibility, clip.num_frames,
               clip.scene_schema_version, clip.annotation_sha256,
               clip.scene_npz_sha256, run.v4_manifest_sha256,
               clip.metadata_json#>>'{event_detection,sha256}' AS component_sha256,
               clip.metadata_json->'unlabelable_intervals' AS unlabelable
        FROM clips AS clip
        JOIN match_contexts AS match ON match.id = clip.match_context_id
        JOIN ingest_runs AS run ON run.id = match.ingest_run_id
        WHERE clip.metadata_json#>>'{annotation_provenance,annotation_sha256}' = clip.annotation_sha256
          AND clip.metadata_json#>>'{scene_npz,sha256}' = clip.scene_npz_sha256
          AND clip.scene_schema_version IN (4, 5)
    """)).mappings().all()
    for clip in clips:
        component = clip["component_sha256"]
        coverage = _coverage(clip["num_frames"], clip["unlabelable"])
        if coverage is None or component is None or not re.fullmatch("[a-f0-9]{64}", component):
            continue
        provenance = {
            "manifest_sha256": clip["v4_manifest_sha256"],
            "annotation_sha256": clip["annotation_sha256"],
        }
        event_pins = {
            "manifest_sha256": provenance["manifest_sha256"],
            "scene_schema_version": clip["scene_schema_version"],
            "scene_npz_sha256": clip["scene_npz_sha256"],
            "event_component_sha256": component,
        }
        status = (
            "complete" if coverage == [[0, clip["num_frames"]]]
            else "partial" if coverage else "unavailable"
        )
        stream_id = bind.execute(sa.text("""
            INSERT INTO event_streams (
                owner_team_id, visibility, clip_id, source_kind, producer, producer_version,
                input_sha256, status, coverage, provenance_json
            ) VALUES (
                :owner, :visibility, :clip, 'annotation', 'v4_detailed_annotation', '2',
                :digest, :status, CAST(:coverage AS jsonb), CAST(:provenance AS jsonb)
            )
            RETURNING id
        """), {
            "owner": clip["owner_team_id"], "visibility": clip["visibility"], "clip": clip["id"],
            "digest": component, "status": status, "coverage": json.dumps(coverage),
            "provenance": json.dumps(provenance),
        }).scalar_one()
        bind.execute(sa.text("""
            UPDATE ball_events
            SET event_stream_id = :stream, statistical_eligible = adopted_in_v4
            WHERE clip_id = :clip AND event_source = 'annotation'
              AND provenance_json @> CAST(:pins AS jsonb)
              AND frame < :frames
        """), {
            "clip": clip["id"], "stream": stream_id, "pins": json.dumps(event_pins),
            "frames": clip["num_frames"],
        })

    bind.execute(sa.text("""
        UPDATE shot_hitter_estimates AS hitter
        SET evidence_json = hitter.evidence_json || '{"source":"rule"}'::jsonb
        FROM ball_events AS event JOIN clips AS clip ON clip.id = event.clip_id
        WHERE hitter.ball_event_id = event.id AND event.event_stream_id IS NOT NULL
          AND hitter.rule_version ~ '^court-hitter-v2[.][a-f0-9]{12}$'
          AND hitter.evidence_json->>'clip_id' = clip.clip_id
          AND hitter.evidence_json->>'source_event_id' = event.source_event_id
          AND hitter.evidence_json->>'v4_manifest_sha256' = event.provenance_json->>'manifest_sha256'
          AND hitter.evidence_json->>'scene_npz_sha256' = clip.scene_npz_sha256
          AND hitter.evidence_json->>'event_component_sha256' = event.provenance_json->>'event_component_sha256'
          AND NOT (hitter.evidence_json ? 'source')
    """))


def upgrade() -> None:
    op.drop_constraint("uq_ingest_runs_inputs", "ingest_runs", type_="unique")
    op.alter_column("ingest_runs", "projects_json_sha256", nullable=True)
    op.add_column("ingest_runs", sa.Column("derived_inputs_sha256", sa.Text()))
    op.create_check_constraint("mode_inputs", "ingest_runs", _INGEST_MODE_INPUTS)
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
    op.create_check_constraint("mode_inputs", "clips", _CLIP_MODE_INPUTS)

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
    _backfill_annotation_streams(op.get_bind())
    # Historical rows without enough evidence remain readable for audit. NOT VALID
    # still enforces these checks on all subsequent inserts and updates.
    op.create_check_constraint(
        "stream_eligibility",
        "ball_events",
        "event_stream_id IS NOT NULL AND statistical_eligible IS NOT NULL",
        postgresql_not_valid=True,
    )
    op.create_check_constraint(
        "source", "shot_hitter_estimates",
        "coalesce(evidence_json->>'source' IN ('rule', 'model'), false)",
        postgresql_not_valid=True,
    )
    op.create_check_constraint(
        "confidence", "ball_events", "confidence >= 0 AND confidence <= 1"
    )

    op.add_column(
        "metric_snapshots",
        sa.Column("estimate_kind", sa.Text()),
    )
    op.add_column(
        "metric_snapshots",
        sa.Column("archived", sa.Boolean(), server_default=sa.false(), nullable=False),
    )
    op.add_column("metric_snapshots", sa.Column("lower_bound", sa.Double()))
    op.add_column("metric_snapshots", sa.Column("upper_bound", sa.Double()))
    op.execute(
        "UPDATE metric_snapshots SET archived = true, estimate_kind = "
        "CASE WHEN value IS NULL THEN 'unavailable' "
        "WHEN metric_id = 'conditional.landing_geometry_out_rate' THEN 'reference' "
        "ELSE 'exact' END"
    )
    op.alter_column("metric_snapshots", "estimate_kind", nullable=False)
    op.create_check_constraint(
        "current_input_policy", "metric_snapshots",
        "archived OR coalesce(jsonb_typeof(filters->'input_policy') = 'object' "
        "AND filters->>'mode' IN ('gt', 'hybrid', 'auto') "
        "AND filters->>'mode' = filters#>>'{input_policy,mode}' "
        "AND jsonb_typeof(filters#>'{input_policy,outcome_gt}') IN ('null', 'object') "
        "AND (filters->>'mode' <> 'auto' OR filters#>'{input_policy,outcome_gt}' = 'null'::jsonb), false)",
    )
    op.create_check_constraint(
        "new_snapshots_active", "metric_snapshots", "NOT archived",
        postgresql_not_valid=True,
    )
    op.create_check_constraint(
        "bounds_rate", "metric_snapshots",
        "estimate_kind <> 'bounds' OR metric_id IN (" + ", ".join(map(repr, _RATE_METRICS)) + ")",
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


def _check_downgrade(bind: sa.Connection) -> None:
    versioned_metrics = " OR ".join(
        f"(metric_id = '{metric}' AND definition_version <> '{version}')"
        for metric, version in _VERSIONED_IN_0005.items()
    )
    # C1 had a single outcome selection shared by terminal, serve and line facts.
    policy_path = "filters#>'{input_policy,outcome_gt}'"
    admitted_sources = f"({policy_path}->'sources')"
    narrowed = " OR ".join(
        f"NOT (filters#>'{{input_policy,sources,{fact}}}' @> "
        f"('{required}'::jsonb || coalesce({admitted_sources}, '[]'::jsonb)))"
        for fact, required in (
            ("terminal_cause", '["derived_v4_score", "manual_confirmed"]'),
            ("serve_attempt", '["derived_v4_score", "manual_confirmed"]'),
            ("line_call", '["geometry", "derived_v4_score", "manual_confirmed"]'),
        )
    )
    guards = (
        ("non-GT ingest runs", "ingest_runs", "coalesce(summary_json->>'input_mode', 'gt') <> 'gt'"),
        ("Auto clips", "clips", "scene_npz_sha256 IS NULL OR annotation_sha256 IS NULL"),
        ("predicted streams", "event_streams", "source_kind <> 'annotation'"),
        ("model or changed-eligibility events", "ball_events",
         "event_source = 'model' OR confidence IS NOT NULL "
         "OR (event_source = 'annotation' AND statistical_eligible IS NOT NULL "
         "AND statistical_eligible <> adopted_in_v4)"),
        ("model hitter estimates", "shot_hitter_estimates", "evidence_json->>'source' = 'model'"),
        ("bounds or reference snapshots", "metric_snapshots",
         "NOT archived AND (estimate_kind = 'bounds' OR "
         "(estimate_kind = 'reference' AND metric_id <> 'conditional.landing_geometry_out_rate'))"),
        ("snapshots using new definitions", "metric_snapshots", f"NOT archived AND ({versioned_metrics})"),
        ("snapshots using fact-specific restrictions", "metric_snapshots", f"NOT archived AND ({narrowed})"),
    )
    blocked = []
    for label, table, condition in guards:
        count = bind.scalar(sa.text(f"SELECT count(*) FROM {table} WHERE {condition}"))
        if count:
            blocked.append(f"{label}: {count}")
    if blocked:
        raise CommandError(
            "Cannot downgrade analytics to 0004 without losing data ("
            + "; ".join(blocked)
            + "). Use a separate database or restore a backup at revision 0004."
        )


def downgrade() -> None:
    _check_downgrade(op.get_bind())
    op.drop_constraint(op.f("ck_metric_snapshots_bounds_rate"), "metric_snapshots", type_="check")
    op.drop_constraint(op.f("ck_metric_snapshots_current_input_policy"), "metric_snapshots", type_="check")
    op.drop_constraint(op.f("ck_metric_snapshots_new_snapshots_active"), "metric_snapshots", type_="check")
    op.execute(
        "UPDATE metric_snapshots SET filters = "
        "(filters - 'mode' - 'input_policy') || jsonb_build_object("
        "'outcome_gt_policy', filters#>'{input_policy,outcome_gt}') WHERE NOT archived"
    )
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
    op.drop_column("metric_snapshots", "archived")

    op.drop_constraint(op.f("ck_ball_events_confidence"), "ball_events", type_="check")
    op.drop_constraint(op.f("ck_shot_hitter_estimates_source"), "shot_hitter_estimates", type_="check")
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

    op.drop_constraint(op.f("ck_clips_mode_inputs"), "clips", type_="check")
    op.alter_column("clips", "scene_npz_sha256", nullable=False)
    op.alter_column("clips", "annotation_sha256", nullable=False)
    op.drop_constraint("uq_ingest_runs_inputs", "ingest_runs", type_="unique")
    op.drop_constraint(
        op.f("ck_ingest_runs_derived_inputs_sha256"), "ingest_runs", type_="check"
    )
    op.drop_constraint(op.f("ck_ingest_runs_mode_inputs"), "ingest_runs", type_="check")
    op.drop_column("ingest_runs", "derived_inputs_sha256")
    op.alter_column("ingest_runs", "projects_json_sha256", nullable=False)
    op.create_unique_constraint(
        "uq_ingest_runs_inputs",
        "ingest_runs",
        (*_INGEST_KEY, *_RELEASE_KEY),
        postgresql_nulls_not_distinct=True,
    )
