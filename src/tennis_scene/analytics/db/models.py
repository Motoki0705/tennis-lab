"""SQLAlchemy models for the versioned analytics store."""

from __future__ import annotations

from datetime import datetime
from typing import Any, get_args

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Connection,
    DateTime,
    Double,
    ForeignKey,
    ForeignKeyConstraint,
    Identity,
    Index,
    LargeBinary,
    MetaData,
    Text,
    UniqueConstraint,
    event,
    false,
    func,
    text,
    true,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, Mapper, mapped_column

from src.tennis_scene.analytics.body_motion import (
    BODY_MOTION_TABLE,
    BODY_MOTION_VERSION,
)
from src.tennis_scene.analytics.events import STREAM_KINDS, STREAM_STATUSES
from src.tennis_scene.analytics.input_policy import snapshot_policy
from src.tennis_scene.analytics.metrics import (
    DEFINITION_VERSION,
    METRIC_DEFINITIONS,
    TERMINAL_CAUSES_BY_SOURCE,
    ErrorAssessment,
    EstimateKind,
    MetricRecord,
    MetricStatus,
    TerminalCause,
    TerminalCauseSource,
)
from src.tennis_scene.analytics.outcome_gt.vocabulary import (
    GT_CONFIDENCES as OUTCOME_GT_CONFIDENCES,
)
from src.tennis_scene.analytics.outcome_gt.vocabulary import (
    GT_SCHEMA,
    GT_VERSIONS,
    ServeEvidenceBasis,
)
from src.tennis_scene.analytics.outcome_gt.vocabulary import (
    GT_SERVE_RESULTS as OUTCOME_GT_SERVE_RESULTS,
)
from src.tennis_scene.analytics.outcome_gt.vocabulary import (
    GT_SOURCE_KINDS as OUTCOME_GT_SOURCE_KINDS,
)
from src.tennis_scene.analytics.outcome_gt.vocabulary import (
    STORED_FAULT_CAUSES as OUTCOME_GT_FAULT_CAUSES,
)
from src.tennis_scene.analytics.point_outcome.auto_score import AUTO_SCORE_SOURCE
from src.tennis_scene.analytics.positioning_contract import (
    POSITION_METRIC,
    POSITION_TABLE,
    PositionOutcome,
    PositionPhase,
    PositionZone,
)
from src.tennis_scene.analytics.shot_pose_contract import (
    SHOT_POSE_TABLE,
    SHOT_POSE_VERSION,
    ShotPoseBasis,
    ShotPoseMissKind,
    ShotPoseOutcome,
)
from src.tennis_scene.ball_event_labels import (
    EVENT_CLASSES_V4,
    EVENT_SOURCES,
    EVENT_STATUS,
    EVENT_SUBTYPES_BY_KIND_V4,
    EVENT_SUBTYPES_V4,
)

SCHEMA_VERSION = 1
OUTCOME_GT_LINEAGES = ("same_release", "base_release")
VISIBILITIES = ("private", "team", "org", "public")
SPORT_TYPES = ("soft_tennis", "tennis")
PROFILE_SOURCES = ("rule_default", "measured", "custom")
GEOMETRY_SOURCES = ("observed", "estimated")
RESOLUTION_STATUSES = ("resolved", "ambiguous", "unresolved")

_JSON = JSONB(none_as_null=True)
_EMPTY_OBJECT = text("'{}'::jsonb")
_EMPTY_ARRAY = text("'[]'::jsonb")


class Base(DeclarativeBase):
    metadata = MetaData(
        naming_convention={
            "pk": "pk_%(table_name)s",
            "uq": "uq_%(table_name)s_%(column_0_N_name)s",
            "ix": "ix_%(table_name)s_%(column_0_N_name)s",
            "fk": "fk_%(table_name)s_%(column_0_N_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
        }
    )


class _Record:
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class _OwnedRecord(_Record):
    owner_team_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("teams.id"))
    visibility: Mapped[str] = mapped_column(Text, server_default="team")


def _choices(column: str, choices: tuple[str | int, ...]) -> CheckConstraint:
    values = ", ".join(repr(value) for value in choices)
    return CheckConstraint(f"{column} IN ({values})", name=column)


def _owned_index(*columns: str) -> Index:
    return Index(None, "owner_team_id", *columns)


def _ref(column: str, target: str, *scope: str) -> ForeignKeyConstraint:
    return ForeignKeyConstraint(
        ["owner_team_id", *scope, column],
        [f"{target}.{key}" for key in ("owner_team_id", *scope, "id")],
    )


def _sha256(column: str) -> CheckConstraint:
    return CheckConstraint(f"{column} ~ '^[a-f0-9]{{64}}$'", name=column)


def _frame_bounds() -> CheckConstraint:
    return CheckConstraint(
        "start_frame >= 0 AND end_frame >= 0 AND start_frame <= end_frame",
        name="frame_bounds",
    )


class Organization(_Record, Base):
    __tablename__ = "organizations"

    slug: Mapped[str] = mapped_column(Text, unique=True)
    name: Mapped[str] = mapped_column(Text)


class Team(_Record, Base):
    __tablename__ = "teams"
    __table_args__ = (UniqueConstraint("organization_id", "slug"),)

    organization_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("organizations.id")
    )
    slug: Mapped[str] = mapped_column(Text)
    name: Mapped[str] = mapped_column(Text)


class User(_Record, Base):
    __tablename__ = "users"

    external_subject: Mapped[str] = mapped_column(Text, unique=True)
    email: Mapped[str | None] = mapped_column(Text)
    display_name: Mapped[str] = mapped_column(Text)
    is_active: Mapped[bool] = mapped_column(server_default=true())


class TeamMembership(_Record, Base):
    __tablename__ = "team_memberships"
    __table_args__ = (UniqueConstraint("team_id", "user_id"), Index(None, "user_id"))

    team_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("teams.id"))
    user_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("users.id"))
    role: Mapped[str] = mapped_column(Text)


class CourtNetProfile(_OwnedRecord, Base):
    __tablename__ = "court_net_profiles"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        UniqueConstraint("owner_team_id", "id"),
        UniqueConstraint("owner_team_id", "source_kind", "id"),
        UniqueConstraint("owner_team_id", "sport_type", "id"),
        UniqueConstraint("owner_team_id", "profile_key"),
        _owned_index("sport_type"),
        _choices("sport_type", SPORT_TYPES),
        _choices(
            "net_profile_kind",
            ("flat", "itf_linear", "itf_parabolic", "measured_curve"),
        ),
        _choices("source_kind", PROFILE_SOURCES),
        CheckConstraint(
            "net_height_center_m > 0 AND net_height_post_m > 0 "
            "AND net_post_offset_x_m > 0 AND ball_radius_m > 0",
            name="positive_dimensions",
        ),
    )

    profile_key: Mapped[str] = mapped_column(Text)
    sport_type: Mapped[str] = mapped_column(Text)
    net_height_center_m: Mapped[float] = mapped_column(Double)
    net_height_post_m: Mapped[float] = mapped_column(Double)
    net_profile_kind: Mapped[str] = mapped_column(Text)
    net_post_offset_x_m: Mapped[float] = mapped_column(Double)
    ball_radius_m: Mapped[float] = mapped_column(Double)
    source_kind: Mapped[str] = mapped_column(Text)
    parameters_json: Mapped[dict[str, Any]] = mapped_column(
        _JSON, server_default=_EMPTY_OBJECT
    )


class IngestRun(_OwnedRecord, Base):
    __tablename__ = "ingest_runs"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        UniqueConstraint("owner_team_id", "dataset_id", "video_id", "id"),
        UniqueConstraint(
            "owner_team_id",
            "dataset_id",
            "video_id",
            "match_manifest_sha256",
            "projects_json_sha256",
            "manual_supplement_sha256",
            "derived_inputs_sha256",
            "schema_version",
            "definition_version",
            name="uq_ingest_runs_inputs",
            postgresql_nulls_not_distinct=True,
        ),
        _owned_index("dataset_id", "video_id"),
        _sha256("match_manifest_sha256"),
        _sha256("projects_json_sha256"),
        _sha256("manual_supplement_sha256"),
        _sha256("derived_inputs_sha256"),
        CheckConstraint(
            "CASE coalesce(summary_json->>'input_mode', 'gt') "
            "WHEN 'auto' THEN projects_json_sha256 IS NULL "
            "AND manual_supplement_sha256 IS NULL AND derived_inputs_sha256 IS NOT NULL "
            "WHEN 'gt' THEN projects_json_sha256 IS NOT NULL AND derived_inputs_sha256 IS NULL "
            "WHEN 'hybrid' THEN projects_json_sha256 IS NOT NULL "
            "WHEN 'annotated_sequence' THEN projects_json_sha256 IS NULL "
            "AND manual_supplement_sha256 IS NULL AND derived_inputs_sha256 IS NOT NULL "
            "ELSE false END",
            name="mode_inputs",
        ),
    )

    dataset_id: Mapped[str] = mapped_column(Text)
    video_id: Mapped[str] = mapped_column(Text)
    match_manifest_sha256: Mapped[str] = mapped_column(Text)
    projects_json_sha256: Mapped[str | None] = mapped_column(Text)
    manual_supplement_sha256: Mapped[str | None] = mapped_column(Text)
    derived_inputs_sha256: Mapped[str | None] = mapped_column(Text)
    schema_version: Mapped[int]
    definition_version: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text)
    summary_json: Mapped[dict[str, Any]] = mapped_column(
        _JSON, server_default=_EMPTY_OBJECT
    )


class MatchContext(_OwnedRecord, Base):
    __tablename__ = "match_contexts"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("ingest_run_id", "ingest_runs", "dataset_id", "video_id"),
        _ref("court_net_profile_id", "court_net_profiles", "sport_type"),
        UniqueConstraint("owner_team_id", "id"),
        UniqueConstraint("owner_team_id", "ingest_run_id", "match_key"),
        _owned_index("dataset_id", "video_id"),
        _choices("sport_type", SPORT_TYPES),
        _choices("first_server", ("A", "B")),
    )

    ingest_run_id: Mapped[int] = mapped_column(BigInteger)
    dataset_id: Mapped[str] = mapped_column(Text)
    video_id: Mapped[str] = mapped_column(Text)
    match_key: Mapped[str] = mapped_column(Text)
    sport_type: Mapped[str] = mapped_column(Text)
    rules_json: Mapped[dict[str, Any]] = mapped_column(_JSON)
    side_a_name: Mapped[str | None] = mapped_column(Text)
    side_b_name: Mapped[str | None] = mapped_column(Text)
    first_server: Mapped[str | None] = mapped_column(Text)
    court_net_profile_id: Mapped[int | None] = mapped_column(BigInteger)
    time_conversion_json: Mapped[dict[str, Any]] = mapped_column(_JSON)


class PublishedMatchSummary(Base):
    __tablename__ = "published_match_summaries"
    __table_args__ = (
        ForeignKeyConstraint(
            ["owner_team_id", "match_context_id"],
            ["match_contexts.owner_team_id", "match_contexts.id"],
            ondelete="CASCADE",
        ),
    )

    match_context_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    owner_team_id: Mapped[int] = mapped_column(BigInteger)
    input_revision: Mapped[dict[str, Any]] = mapped_column(_JSON)
    input_fingerprints: Mapped[dict[str, str]] = mapped_column(_JSON)
    outcome_gt_sha256: Mapped[str | None] = mapped_column(Text)
    summary: Mapped[dict[str, Any]] = mapped_column(_JSON)


class FactTestScoreReceipt(Base):
    __tablename__ = "fact_test_score_receipts"

    benchmark_sha256: Mapped[str] = mapped_column(Text, primary_key=True)
    input_mode: Mapped[str] = mapped_column(Text, primary_key=True)
    receipt: Mapped[dict[str, Any]] = mapped_column(_JSON)


class Clip(_OwnedRecord, Base):
    __tablename__ = "clips"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("match_context_id", "match_contexts"),
        UniqueConstraint("owner_team_id", "id"),
        UniqueConstraint("owner_team_id", "match_context_id", "id"),
        UniqueConstraint("owner_team_id", "match_context_id", "clip_id"),
        _owned_index("match_context_id", "global_start_sec"),
        _choices("split", ("train", "val", "test", "unassigned")),
        CheckConstraint(
            "global_start_sec >= 0 AND global_start_sec < global_end_sec "
            "AND fps > 0 AND num_frames > 0",
            name="timebase",
        ),
        _sha256("scene_npz_sha256"),
        _sha256("annotation_sha256"),
        CheckConstraint(
            "CASE coalesce(metadata_json->>'input_mode', 'gt') "
            "WHEN 'auto' THEN annotation_sha256 IS NULL AND scene_npz_sha256 IS NULL "
            "AND coalesce((metadata_json#>>'{scene_assembly,sha256}') ~ '^[a-f0-9]{64}$', false) "
            "WHEN 'gt' THEN annotation_sha256 IS NOT NULL AND scene_npz_sha256 IS NOT NULL "
            "WHEN 'hybrid' THEN annotation_sha256 IS NOT NULL AND scene_npz_sha256 IS NOT NULL "
            "WHEN 'annotated_sequence' THEN annotation_sha256 IS NOT NULL AND scene_npz_sha256 IS NOT NULL "
            "ELSE false END",
            name="mode_inputs",
        ),
    )

    match_context_id: Mapped[int] = mapped_column(BigInteger)
    clip_id: Mapped[str] = mapped_column(Text)
    clip_name: Mapped[str] = mapped_column(Text)
    split: Mapped[str] = mapped_column(Text, server_default="unassigned")
    global_start_sec: Mapped[float] = mapped_column(Double)
    global_end_sec: Mapped[float] = mapped_column(Double)
    fps: Mapped[float] = mapped_column(Double)
    num_frames: Mapped[int]
    scene_schema_version: Mapped[int]
    scene_npz_sha256: Mapped[str | None] = mapped_column(Text)
    annotation_sha256: Mapped[str | None] = mapped_column(Text)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        _JSON, server_default=_EMPTY_OBJECT
    )


_TERMINAL_CAUSE_SOURCE_PAIRS = ", ".join(
    f"({cause!r}, {source!r})"
    for source, causes in TERMINAL_CAUSES_BY_SOURCE.items()
    for cause in causes
)
# A state-machine point keeps the stored prediction it was derived from. Its
# score is reconstructed separately, and it has no manual review fields.
_RULE_POINT = (
    f"((terminal_cause_source <> 'point_rule' AND score_source IS DISTINCT FROM '{AUTO_SCORE_SOURCE}') "
    "OR outcome_prediction_id IS NOT NULL) "
    "AND (outcome_prediction_id IS NULL OR (terminal_cause_source IN ('point_rule', 'unknown') "
    "AND ((score_status = 'unknown' AND score_source IS NULL "
    "AND score_before_json IS NULL AND score_after_json IS NULL) "
    f"OR (score_status = 'auto' AND score_source IS NOT DISTINCT FROM '{AUTO_SCORE_SOURCE}' "
    "AND score_before_json IS NOT NULL AND score_after_json IS NOT NULL "
    "AND match_point_key IS NOT NULL)) "
    "AND error_assessment = 'undetermined' AND error_assessment_source IS NULL))"
)


class Point(_OwnedRecord, Base):
    __tablename__ = "points"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("clip_id", "clips", "match_context_id"),
        UniqueConstraint("owner_team_id", "clip_id", "id"),
        UniqueConstraint("owner_team_id", "clip_id", "point_key"),
        _owned_index("clip_id", "start_frame"),
        _owned_index("match_context_id", "match_point_key"),
        _frame_bounds(),
        CheckConstraint(
            "match_point_key IS NULL OR btrim(match_point_key) <> ''",
            name="match_point_key",
        ),
        _choices(
            "completeness",
            (
                "complete",
                "truncated_start",
                "truncated_end",
                "truncated_both",
                "unknown",
            ),
        ),
        _choices(
            "score_status",
            ("confirmed", "auto", "unknown", "not_point", "multiple_points"),
        ),
        _choices("server_team", ("A", "B")),
        _choices("winner_team", ("A", "B")),
        _choices("error_assessment", get_args(ErrorAssessment)),
        CheckConstraint(
            f"(terminal_cause, terminal_cause_source) IN ({_TERMINAL_CAUSE_SOURCE_PAIRS})",
            name="terminal_cause_provenance",
        ),
        _ref("outcome_prediction_id", "point_outcome_predictions", "clip_id"),
        UniqueConstraint("owner_team_id", "outcome_prediction_id"),
        CheckConstraint(_RULE_POINT, name="rule_point"),
    )

    clip_id: Mapped[int] = mapped_column(BigInteger)
    match_context_id: Mapped[int] = mapped_column(BigInteger)
    outcome_prediction_id: Mapped[int | None] = mapped_column(BigInteger)
    point_key: Mapped[str] = mapped_column(Text)
    match_point_key: Mapped[str | None] = mapped_column(Text)
    start_frame: Mapped[int | None]
    end_frame: Mapped[int | None]
    completeness: Mapped[str] = mapped_column(Text, server_default="unknown")
    score_status: Mapped[str] = mapped_column(Text, server_default="unknown")
    score_before_json: Mapped[dict[str, Any] | None] = mapped_column(_JSON)
    score_after_json: Mapped[dict[str, Any] | None] = mapped_column(_JSON)
    server_team: Mapped[str | None] = mapped_column(Text)
    winner_team: Mapped[str | None] = mapped_column(Text)
    score_source: Mapped[str | None] = mapped_column(Text)
    terminal_cause: Mapped[TerminalCause] = mapped_column(
        Text, server_default="unknown"
    )
    terminal_cause_source: Mapped[TerminalCauseSource] = mapped_column(
        Text, server_default="unknown"
    )
    error_assessment: Mapped[ErrorAssessment] = mapped_column(
        Text, server_default="undetermined"
    )
    error_assessment_source: Mapped[str | None] = mapped_column(Text)
    note: Mapped[str | None] = mapped_column(Text)
    evidence_json: Mapped[dict[str, Any]] = mapped_column(
        _JSON, server_default=_EMPTY_OBJECT
    )


class PointOutcomePrediction(_OwnedRecord, Base):
    __tablename__ = "point_outcome_predictions"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("clip_id", "clips"),
        UniqueConstraint("owner_team_id", "clip_id", "id"),
        UniqueConstraint(
            "owner_team_id",
            "clip_id",
            "point_key",
            "estimator_version",
            "input_mode",
            "input_sha256",
            name="uq_point_outcome_predictions_inputs",
        ),
        _owned_index("match_point_key"),
        _choices("input_mode", ("annotation_oracle", "auto_events")),
        _choices("terminal_cause", get_args(TerminalCause)),
        _choices("winner_side", (-1, 1)),
        _sha256("input_sha256"),
        CheckConstraint(
            "terminal_frame >= 0 AND terminal_time_s >= 0", name="terminal_time"
        ),
        ForeignKeyConstraint(
            ["owner_team_id", "clip_id", "event_stream_id"],
            [f"event_streams.{key}" for key in ("owner_team_id", "clip_id", "id")],
            name="fk_point_outcome_predictions_stream",
        ),
        CheckConstraint(
            "event_stream_id IS NULL OR input_mode = 'auto_events'",
            name="stream_input",
        ),
    )

    clip_id: Mapped[int] = mapped_column(BigInteger)
    event_stream_id: Mapped[int | None] = mapped_column(BigInteger)
    point_key: Mapped[str] = mapped_column(Text)
    match_point_key: Mapped[str | None] = mapped_column(Text)
    estimator_version: Mapped[str] = mapped_column(Text)
    input_mode: Mapped[str] = mapped_column(Text)
    input_sha256: Mapped[str] = mapped_column(Text)
    provenance_json: Mapped[dict[str, Any]] = mapped_column(_JSON)
    terminal_cause: Mapped[TerminalCause] = mapped_column(Text)
    winner_side: Mapped[int | None]
    terminal_frame: Mapped[int | None]
    terminal_time_s: Mapped[float | None] = mapped_column(Double)
    evidence_json: Mapped[dict[str, Any]] = mapped_column(_JSON)


class PointScorePrediction(_OwnedRecord, Base):
    __tablename__ = "point_score_predictions"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("prediction_id", "point_outcome_predictions", "clip_id"),
        UniqueConstraint(
            "owner_team_id",
            "clip_id",
            "prediction_id",
            "anchor_policy",
            "estimator_version",
            "input_sha256",
            name="uq_point_score_predictions_inputs",
        ),
        _owned_index("clip_id"),
        _choices("anchor_policy", ("P0", "P1", "P2")),
        _choices("server_team", ("A", "B")),
        _choices("winner_team", ("A", "B")),
        _sha256("input_sha256"),
    )

    clip_id: Mapped[int] = mapped_column(BigInteger)
    prediction_id: Mapped[int] = mapped_column(BigInteger)
    anchor_policy: Mapped[str] = mapped_column(Text)
    estimator_version: Mapped[str] = mapped_column(Text)
    input_sha256: Mapped[str] = mapped_column(Text)
    provenance_json: Mapped[dict[str, Any]] = mapped_column(_JSON)
    server_team: Mapped[str | None] = mapped_column(Text)
    winner_team: Mapped[str | None] = mapped_column(Text)
    score_before_json: Mapped[dict[str, Any] | None] = mapped_column(_JSON)
    score_after_json: Mapped[dict[str, Any] | None] = mapped_column(_JSON)
    evidence_json: Mapped[dict[str, Any]] = mapped_column(_JSON)


_V4_KIND_SUBTYPE_PAIRS = ", ".join(
    f"({kind!r}, {EVENT_SUBTYPES_V4[subtype]!r})"
    for kind, subtypes in zip(EVENT_CLASSES_V4, EVENT_SUBTYPES_BY_KIND_V4, strict=True)
    for subtype in subtypes
)


class EventStream(_OwnedRecord, Base):
    __tablename__ = "event_streams"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("clip_id", "clips"),
        UniqueConstraint("owner_team_id", "clip_id", "source_kind", "id"),
        UniqueConstraint("owner_team_id", "clip_id", "id"),
        UniqueConstraint("owner_team_id", "clip_id"),
        _owned_index("clip_id", "source_kind"),
        _choices("source_kind", STREAM_KINDS),
        _choices("status", STREAM_STATUSES),
        _sha256("input_sha256"),
        CheckConstraint(
            "confidence >= 0 AND confidence <= 1", name="confidence"
        ),
        CheckConstraint(
            "btrim(producer) <> '' AND btrim(producer_version) <> ''",
            name="producer",
        ),
        CheckConstraint("jsonb_typeof(coverage) = 'array'", name="coverage"),
    )

    clip_id: Mapped[int] = mapped_column(BigInteger)
    source_kind: Mapped[str] = mapped_column(Text)
    producer: Mapped[str] = mapped_column(Text)
    producer_version: Mapped[str] = mapped_column(Text)
    input_sha256: Mapped[str] = mapped_column(Text)
    confidence: Mapped[float | None] = mapped_column(Double)
    status: Mapped[str] = mapped_column(Text)
    coverage: Mapped[list[list[int]]] = mapped_column(_JSON)
    provenance_json: Mapped[dict[str, Any]] = mapped_column(_JSON)


class BallEvent(_OwnedRecord, Base):
    __tablename__ = "ball_events"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("clip_id", "clips"),
        _ref("point_id", "points", "clip_id"),
        UniqueConstraint("owner_team_id", "id"),
        UniqueConstraint("owner_team_id", "clip_id", "id"),
        UniqueConstraint("owner_team_id", "clip_id", "point_id", "id"),
        UniqueConstraint("owner_team_id", "clip_id", "source_event_id"),
        _owned_index("clip_id", "frame"),
        _choices("kind", EVENT_CLASSES_V4),
        _choices("status", EVENT_STATUS),
        _choices("court_side", (-1, 0, 1)),
        _choices("event_source", (*EVENT_SOURCES, "model")),
        ForeignKeyConstraint(
            ["owner_team_id", "clip_id", "event_source", "event_stream_id"],
            ["event_streams.owner_team_id", "event_streams.clip_id",
             "event_streams.source_kind", "event_streams.id"],
            name="fk_ball_events_stream",
        ),
        CheckConstraint(
            "event_stream_id IS NOT NULL AND statistical_eligible IS NOT NULL",
            name="stream_eligibility",
        ),
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="confidence"),
        CheckConstraint(
            f"subtype IS NULL OR (kind, subtype) IN ({_V4_KIND_SUBTYPE_PAIRS})",
            name="kind_subtype",
        ),
        CheckConstraint(
            "(event_source = 'annotation') = (adopted IS NOT NULL)",
            name="adoption_source",
        ),
        CheckConstraint(
            "adopted IS NOT TRUE OR "
            "(subtype IS NOT NULL AND status IS NOT NULL AND court_side IS NOT NULL "
            "AND frame_uncertainty IS NOT NULL)",
            name="annotation_resolution",
        ),
        CheckConstraint(
            "(adopted IS FALSE AND NOT in_point AND nullif(btrim(excluded_reason), '') IS NOT NULL) "
            "OR (adopted IS TRUE AND excluded_reason IS NULL) "
            "OR (adopted IS NULL AND (NOT in_point OR excluded_reason IS NULL))",
            name="exclusion",
        ),
        CheckConstraint(
            "frame >= 0 AND time_s >= 0 AND frame_uncertainty >= 0",
            name="event_time",
        ),
    )

    clip_id: Mapped[int] = mapped_column(BigInteger)
    point_id: Mapped[int | None] = mapped_column(BigInteger)
    source_event_id: Mapped[str] = mapped_column(Text)
    frame: Mapped[int]
    time_s: Mapped[float] = mapped_column(Double)
    frame_uncertainty: Mapped[int | None]
    kind: Mapped[str] = mapped_column(Text)
    subtype: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str | None] = mapped_column(Text)
    court_side: Mapped[int | None]
    event_source: Mapped[str] = mapped_column(Text)
    adopted: Mapped[bool | None]
    event_stream_id: Mapped[int | None] = mapped_column(BigInteger)
    statistical_eligible: Mapped[bool | None]
    confidence: Mapped[float | None] = mapped_column(Double)
    in_point: Mapped[bool]
    excluded_reason: Mapped[str | None] = mapped_column(Text)
    provenance_json: Mapped[dict[str, Any]] = mapped_column(
        _JSON, server_default=_EMPTY_OBJECT
    )


class MatchSequenceRun(_OwnedRecord, Base):
    __tablename__ = "match_sequence_runs"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("match_context_id", "match_contexts"),
        UniqueConstraint("owner_team_id", "match_context_id"),
        UniqueConstraint("owner_team_id", "match_context_id", "id"),
        _sha256("input_sha256"),
        _sha256("result_sha256"),
        CheckConstraint("rejected_groups >= 0 AND layer_count > 0", name="graph"),
    )

    match_context_id: Mapped[int] = mapped_column(BigInteger)
    result_version: Mapped[str] = mapped_column(Text)
    estimator: Mapped[str] = mapped_column(Text)
    rule_version: Mapped[str] = mapped_column(Text)
    source_head: Mapped[str] = mapped_column(Text)
    input_sha256: Mapped[str] = mapped_column(Text)
    result_sha256: Mapped[str] = mapped_column(Text)
    rejected_groups: Mapped[int]
    layer_count: Mapped[int]
    settings: Mapped[dict[str, Any]] = mapped_column(_JSON)
    input_pins: Mapped[dict[str, Any]] = mapped_column(_JSON)


class MatchSequencePoint(_OwnedRecord, Base):
    __tablename__ = "match_sequence_points"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("sequence_run_id", "match_sequence_runs", "match_context_id"),
        _ref("clip_id", "clips", "match_context_id"),
        _ref("point_id", "points", "clip_id"),
        _ref("anchor_event_id", "ball_events", "clip_id"),
        UniqueConstraint("owner_team_id", "sequence_run_id", "clip_id", "projection_key"),
        UniqueConstraint("owner_team_id", "point_id"),
        CheckConstraint("anchor_frame >= 0", name="anchor_frame"),
        CheckConstraint(
            "point_id IS NULL OR (anchor_event_id IS NOT NULL AND anchor_frame IS NOT NULL)",
            name="projected_anchor",
        ),
    )

    sequence_run_id: Mapped[int] = mapped_column(BigInteger)
    match_context_id: Mapped[int] = mapped_column(BigInteger)
    clip_id: Mapped[int] = mapped_column(BigInteger)
    projection_key: Mapped[str] = mapped_column(Text)
    anchor_event_id: Mapped[int | None] = mapped_column(BigInteger)
    anchor_frame: Mapped[int | None]
    point_id: Mapped[int | None] = mapped_column(BigInteger)
    facts: Mapped[dict[str, Any]] = mapped_column(_JSON)
    attempts: Mapped[dict[str, Any]] = mapped_column(_JSON)
    evidence: Mapped[dict[str, Any]] = mapped_column(_JSON)


class MatchSequenceOption(_OwnedRecord, Base):
    __tablename__ = "match_sequence_options"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("sequence_run_id", "match_sequence_runs", "match_context_id"),
        _ref("clip_id", "clips", "match_context_id"),
        UniqueConstraint("owner_team_id", "sequence_run_id", "option_index"),
        UniqueConstraint("owner_team_id", "clip_id", "sequence_run_id", "id"),
        _choices("status", ("supported", "no_legal_transition", "no_complete_minimum_path")),
        CheckConstraint("option_index >= 0 AND start_frame >= 0 AND start_frame < stop_frame", name="window"),
    )

    sequence_run_id: Mapped[int] = mapped_column(BigInteger)
    match_context_id: Mapped[int] = mapped_column(BigInteger)
    clip_id: Mapped[int] = mapped_column(BigInteger)
    option_index: Mapped[int]
    start_frame: Mapped[int]
    stop_frame: Mapped[int]
    status: Mapped[str] = mapped_column(Text)
    evidence: Mapped[dict[str, Any]] = mapped_column(_JSON)


class MatchSequenceTransition(_OwnedRecord, Base):
    __tablename__ = "match_sequence_transitions"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("sequence_run_id", "match_sequence_runs", "match_context_id"),
        _ref("clip_id", "clips", "match_context_id"),
        _ref("option_id", "match_sequence_options", "clip_id", "sequence_run_id"),
        UniqueConstraint(
            "owner_team_id", "sequence_run_id", "start_layer", "stop_layer",
            "before_state", "after_state", "option_id",
        ),
        CheckConstraint(
            "start_layer >= 0 AND start_layer < stop_layer AND before_state >= 0 AND after_state >= 0",
            name="edge",
        ),
    )

    sequence_run_id: Mapped[int] = mapped_column(BigInteger)
    match_context_id: Mapped[int] = mapped_column(BigInteger)
    clip_id: Mapped[int] = mapped_column(BigInteger)
    option_id: Mapped[int] = mapped_column(BigInteger)
    start_layer: Mapped[int]
    stop_layer: Mapped[int]
    before_state: Mapped[int]
    after_state: Mapped[int]
    before: Mapped[dict[str, Any]] = mapped_column(_JSON)
    after: Mapped[dict[str, Any]] = mapped_column(_JSON)
    facts: Mapped[dict[str, Any]] = mapped_column(_JSON)
    evidence: Mapped[dict[str, Any]] = mapped_column(_JSON)


class ShotHitterEstimate(_OwnedRecord, Base):
    __tablename__ = "shot_hitter_estimates"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("ball_event_id", "ball_events"),
        UniqueConstraint("owner_team_id", "ball_event_id", "rule_version"),
        _owned_index("resolution_status", "rule_version"),
        _choices("resolution_status", RESOLUTION_STATUSES),
        _choices("selected_landmark", ("left_wrist", "right_wrist", "root")),
        CheckConstraint(
            "coalesce(evidence_json->>'source' IN ('rule', 'model'), false)",
            name="source",
        ),
    )

    ball_event_id: Mapped[int] = mapped_column(BigInteger)
    rule_version: Mapped[str] = mapped_column(Text)
    resolution_status: Mapped[str] = mapped_column(Text)
    local_player_index: Mapped[int | None]
    local_player_id: Mapped[int | None]
    selected_landmark: Mapped[str | None] = mapped_column(Text)
    best_score: Mapped[float | None] = mapped_column(Double)
    margin_to_second: Mapped[float | None] = mapped_column(Double)
    rejection_reason: Mapped[str | None] = mapped_column(Text)
    candidates_json: Mapped[list[dict[str, Any]]] = mapped_column(
        _JSON, server_default=_EMPTY_ARRAY
    )
    evidence_json: Mapped[dict[str, Any]] = mapped_column(
        _JSON, server_default=_EMPTY_OBJECT
    )


class FlightArc(_OwnedRecord, Base):
    __tablename__ = "flight_arcs"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("clip_id", "clips"),
        _ref("point_id", "points", "clip_id"),
        _ref("shot_event_id", "ball_events", "clip_id"),
        _ref("start_event_id", "ball_events", "clip_id"),
        _ref("end_event_id", "ball_events", "clip_id"),
        UniqueConstraint("owner_team_id", "clip_id", "id"),
        UniqueConstraint("owner_team_id", "clip_id", "arc_index"),
        _owned_index("clip_id", "start_frame"),
        _frame_bounds(),
        _choices("source_kind", GEOMETRY_SOURCES),
        CheckConstraint(
            "arc_index >= 0 AND valid_frame_count >= 0 "
            "AND valid_frame_count <= total_frame_count",
            name="frame_counts",
        ),
    )

    clip_id: Mapped[int] = mapped_column(BigInteger)
    point_id: Mapped[int | None] = mapped_column(BigInteger)
    shot_event_id: Mapped[int | None] = mapped_column(BigInteger)
    arc_index: Mapped[int]
    start_event_id: Mapped[int | None] = mapped_column(BigInteger)
    end_event_id: Mapped[int | None] = mapped_column(BigInteger)
    start_frame: Mapped[int]
    end_frame: Mapped[int]
    valid_frame_count: Mapped[int]
    total_frame_count: Mapped[int]
    source_kind: Mapped[str] = mapped_column(Text)
    quality_json: Mapped[dict[str, Any]] = mapped_column(
        _JSON, server_default=_EMPTY_OBJECT
    )


class ShotGeometryFeature(_OwnedRecord, Base):
    __tablename__ = "shot_geometry_features"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("ball_event_id", "ball_events", "clip_id"),
        _ref("flight_arc_id", "flight_arcs", "clip_id"),
        _ref("profile_id", "court_net_profiles"),
        UniqueConstraint(
            "owner_team_id",
            "ball_event_id",
            "profile_id",
            "definition_version",
            "bin_version",
            postgresql_nulls_not_distinct=True,
        ),
        _owned_index("profile_id", "definition_version"),
        _choices("landing_source_kind", GEOMETRY_SOURCES),
        _choices(
            "landing_result",
            ("in", "out_long", "out_wide", "out_both", "uncertain", "not_applicable"),
        ),
        CheckConstraint(
            "(landing_source_kind IS NOT NULL AND landing_missing_reason IS NULL "
            "AND first_bounce_frame IS NOT NULL) "
            "OR (landing_source_kind IS NULL AND nullif(btrim(landing_missing_reason), '') IS NOT NULL "
            "AND first_bounce_frame IS NULL AND first_bounce_time_s IS NULL "
            "AND first_bounce_x_m IS NULL AND first_bounce_y_m IS NULL AND first_bounce_z_m IS NULL "
            "AND landing_depth_m IS NULL AND landing_lane IS NULL AND landing_course IS NULL "
            "AND line_margin_m IS NULL AND (landing_result IS NULL OR landing_result = 'not_applicable'))",
            name="landing_presence",
        ),
    )

    clip_id: Mapped[int] = mapped_column(BigInteger)
    ball_event_id: Mapped[int] = mapped_column(BigInteger)
    flight_arc_id: Mapped[int | None] = mapped_column(BigInteger)
    profile_id: Mapped[int] = mapped_column(BigInteger)
    definition_version: Mapped[str] = mapped_column(Text)
    contact_frame: Mapped[int]
    contact_time_s: Mapped[float] = mapped_column(Double)
    contact_frame_uncertainty: Mapped[float | None] = mapped_column(Double)
    contact_x_m: Mapped[float | None] = mapped_column(Double)
    contact_y_m: Mapped[float | None] = mapped_column(Double)
    contact_z_m: Mapped[float | None] = mapped_column(Double)
    contact_height_m: Mapped[float | None] = mapped_column(Double)
    outgoing_speed_mps: Mapped[float | None] = mapped_column(Double)
    incoming_speed_mps: Mapped[float | None] = mapped_column(Double)
    speed_window_frames: Mapped[dict[str, Any] | None] = mapped_column(_JSON)
    speed_method: Mapped[str | None] = mapped_column(Text)
    outgoing_heading_rad: Mapped[float | None] = mapped_column(Double)
    first_bounce_frame: Mapped[int | None]
    first_bounce_time_s: Mapped[float | None] = mapped_column(Double)
    first_bounce_x_m: Mapped[float | None] = mapped_column(Double)
    first_bounce_y_m: Mapped[float | None] = mapped_column(Double)
    first_bounce_z_m: Mapped[float | None] = mapped_column(Double)
    landing_depth_m: Mapped[float | None] = mapped_column(Double)
    landing_lane: Mapped[str | None] = mapped_column(Text)
    landing_course: Mapped[str | None] = mapped_column(Text)
    line_margin_m: Mapped[float | None] = mapped_column(Double)
    landing_result: Mapped[str | None] = mapped_column(Text)
    landing_source_kind: Mapped[str | None] = mapped_column(Text)
    landing_missing_reason: Mapped[str | None] = mapped_column(Text)
    bin_version: Mapped[str | None] = mapped_column(Text)
    bins_json: Mapped[dict[str, Any]] = mapped_column(
        _JSON, server_default=_EMPTY_OBJECT
    )
    quality_json: Mapped[dict[str, Any]] = mapped_column(
        _JSON, server_default=_EMPTY_OBJECT
    )


class NetPlaneCrossing(_OwnedRecord, Base):
    __tablename__ = "net_plane_crossings"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("flight_arc_id", "flight_arcs", "clip_id"),
        _ref("ball_event_id", "ball_events", "clip_id"),
        ForeignKeyConstraint(
            ["owner_team_id", "profile_source_kind", "court_net_profile_id"],
            [
                "court_net_profiles.owner_team_id",
                "court_net_profiles.source_kind",
                "court_net_profiles.id",
            ],
        ),
        UniqueConstraint("owner_team_id", "flight_arc_id", "crossing_index"),
        _owned_index("ball_event_id", "is_primary"),
        _choices(
            "status",
            ("crossed", "no_crossing_confirmed", "unknown_gap", "not_applicable"),
        ),
        _choices("direction_y", (-1, 1)),
        _choices("source_kind", GEOMETRY_SOURCES),
        _choices("profile_source_kind", PROFILE_SOURCES),
        CheckConstraint(
            "status = 'crossed' OR (NOT is_primary AND crossing_in_net_span IS NULL "
            "AND fractional_frame IS NULL AND time_s IS NULL AND time_to_net_s IS NULL "
            "AND x_m IS NULL AND y_m IS NULL AND z_center_m IS NULL AND direction_y IS NULL "
            "AND net_height_m IS NULL AND net_clearance_center_m IS NULL "
            "AND net_clearance_bottom_m IS NULL)",
            name="non_crossing",
        ),
        CheckConstraint(
            "status <> 'crossed' OR (fractional_frame IS NOT NULL AND time_s IS NOT NULL "
            "AND x_m IS NOT NULL AND y_m IS NOT NULL AND z_center_m IS NOT NULL "
            "AND court_net_profile_id IS NOT NULL)",
            name="crossing_observation",
        ),
        CheckConstraint(
            "(court_net_profile_id IS NULL) = (profile_source_kind IS NULL)",
            name="profile_provenance",
        ),
    )

    clip_id: Mapped[int] = mapped_column(BigInteger)
    flight_arc_id: Mapped[int] = mapped_column(BigInteger)
    ball_event_id: Mapped[int | None] = mapped_column(BigInteger)
    crossing_index: Mapped[int]
    is_primary: Mapped[bool] = mapped_column(server_default=false())
    status: Mapped[str] = mapped_column(Text)
    crossing_in_net_span: Mapped[bool | None]
    fractional_frame: Mapped[float | None] = mapped_column(Double)
    time_s: Mapped[float | None] = mapped_column(Double)
    time_to_net_s: Mapped[float | None] = mapped_column(Double)
    x_m: Mapped[float | None] = mapped_column(Double)
    y_m: Mapped[float | None] = mapped_column(Double)
    z_center_m: Mapped[float | None] = mapped_column(Double)
    direction_y: Mapped[int | None]
    net_height_m: Mapped[float | None] = mapped_column(Double)
    net_clearance_center_m: Mapped[float | None] = mapped_column(Double)
    net_clearance_bottom_m: Mapped[float | None] = mapped_column(Double)
    court_net_profile_id: Mapped[int | None] = mapped_column(BigInteger)
    profile_source_kind: Mapped[str | None] = mapped_column(Text)
    source_kind: Mapped[str] = mapped_column(Text)
    used_frames_json: Mapped[list[int]] = mapped_column(
        _JSON, server_default=_EMPTY_ARRAY
    )
    fit_error_m: Mapped[float | None] = mapped_column(Double)


class PlayerIdentityMap(_OwnedRecord, Base):
    __tablename__ = "player_identity_maps"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("clip_id", "clips"),
        UniqueConstraint("owner_team_id", "clip_id", "id"),
        UniqueConstraint(
            "owner_team_id",
            "clip_id",
            "local_player_id",
            "start_frame",
            "mapping_version",
        ),
        _owned_index("clip_id", "local_player_id"),
        _choices("resolution_status", RESOLUTION_STATUSES),
        _sha256("source_sha256"),
        _frame_bounds(),
    )

    clip_id: Mapped[int] = mapped_column(BigInteger)
    local_player_id: Mapped[int]
    global_player_id: Mapped[str | None] = mapped_column(Text)
    start_frame: Mapped[int]
    end_frame: Mapped[int]
    mapping_version: Mapped[str] = mapped_column(Text)
    resolution_status: Mapped[str] = mapped_column(Text)
    source_sha256: Mapped[str | None] = mapped_column(Text)
    evidence_json: Mapped[dict[str, Any]] = mapped_column(
        _JSON, server_default=_EMPTY_OBJECT
    )


class TeamPairAssignment(_OwnedRecord, Base):
    __tablename__ = "team_pair_assignments"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("clip_id", "clips"),
        _ref("first_identity_map_id", "player_identity_maps", "clip_id"),
        _ref("second_identity_map_id", "player_identity_maps", "clip_id"),
        _owned_index("clip_id", "start_frame"),
        _choices("scoring_team", ("A", "B")),
        _choices("court_side", (-1, 1)),
        _choices("resolution_status", RESOLUTION_STATUSES),
        _frame_bounds(),
        CheckConstraint(
            "second_identity_map_id IS NULL OR "
            "(first_identity_map_id IS NOT NULL AND first_identity_map_id <> second_identity_map_id)",
            name="pair_members",
        ),
    )

    clip_id: Mapped[int] = mapped_column(BigInteger)
    pair_key: Mapped[str | None] = mapped_column(Text)
    scoring_team: Mapped[str | None] = mapped_column(Text)
    court_side: Mapped[int | None]
    start_frame: Mapped[int]
    end_frame: Mapped[int]
    first_identity_map_id: Mapped[int | None] = mapped_column(BigInteger)
    second_identity_map_id: Mapped[int | None] = mapped_column(BigInteger)
    assignment_version: Mapped[str] = mapped_column(Text)
    resolution_status: Mapped[str] = mapped_column(Text)
    evidence_json: Mapped[dict[str, Any]] = mapped_column(
        _JSON, server_default=_EMPTY_OBJECT
    )


class PlayerPositionSample(_OwnedRecord, Base):
    __tablename__ = POSITION_TABLE
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("clip_id", "clips", "match_context_id"),
        _ref("point_id", "points", "clip_id"),
        _ref("event_id", "ball_events", "clip_id"),
        _owned_index("match_context_id", "input_sha256"),
        UniqueConstraint(
            "owner_team_id", "clip_id", "input_sha256", "phase", "event_id", "slot",
            name="uq_player_position_samples_moment_slot", postgresql_nulls_not_distinct=True,
        ),
        _sha256("input_sha256"),
        _choices("phase", get_args(PositionPhase)),
        _choices("side", ("A", "B")),
        _choices("winner_side", ("A", "B")),
        _choices("outcome", get_args(PositionOutcome)),
        _choices("zone", get_args(PositionZone)),
        CheckConstraint("slot BETWEEN 0 AND 3", name="slot"),
        CheckConstraint(
            "(event_id IS NULL AND frame IS NULL) OR (event_id IS NOT NULL AND frame IS NOT NULL AND frame >= 0)",
            name="event_frame",
        ),
        CheckConstraint(
            "(x IS NULL AND y IS NULL AND missing_reason IS NOT NULL) OR "
            "(x IS NOT NULL AND y IS NOT NULL AND x > '-Infinity'::float8 AND x < 'Infinity'::float8 AND "
            "y > '-Infinity'::float8 AND y < 'Infinity'::float8 AND "
            "frame IS NOT NULL AND side IS NOT NULL AND player_id IS NOT NULL AND missing_reason IS NULL)",
            name="coordinates",
        ),
        CheckConstraint("(zone IS NULL) <> (zone_missing_reason IS NULL) AND (zone IS NULL OR x IS NOT NULL)", name="zone_availability"),
        CheckConstraint(
            "(outcome IS NULL AND outcome_missing_reason IS NOT NULL AND (side IS NULL OR winner_side IS NULL)) OR "
            "(side IS NOT NULL AND winner_side IS NOT NULL AND outcome IS NOT NULL AND outcome_missing_reason IS NULL "
            "AND outcome = CASE WHEN side = winner_side THEN 'won' ELSE 'lost' END)",
            name="outcome_availability",
        ),
    )

    match_context_id: Mapped[int] = mapped_column(BigInteger)
    clip_id: Mapped[int] = mapped_column(BigInteger)
    point_id: Mapped[int | None] = mapped_column(BigInteger)
    event_id: Mapped[int | None] = mapped_column(BigInteger)
    input_sha256: Mapped[str] = mapped_column(Text)
    phase: Mapped[PositionPhase] = mapped_column(Text)
    frame: Mapped[int | None]
    slot: Mapped[int]
    local_track_id: Mapped[int | None]
    player_id: Mapped[str | None] = mapped_column(Text)
    side: Mapped[str | None] = mapped_column(Text)
    winner_side: Mapped[str | None] = mapped_column(Text)
    outcome: Mapped[PositionOutcome | None] = mapped_column(Text)
    outcome_missing_reason: Mapped[str | None] = mapped_column(Text)
    x: Mapped[float | None] = mapped_column(Double)
    y: Mapped[float | None] = mapped_column(Double)
    missing_reason: Mapped[str | None] = mapped_column(Text)
    zone: Mapped[PositionZone | None] = mapped_column(Text)
    zone_missing_reason: Mapped[str | None] = mapped_column(Text)
    quality_json: Mapped[dict[str, Any]] = mapped_column(_JSON)
    evidence_json: Mapped[dict[str, Any]] = mapped_column(_JSON)
    estimation_support: Mapped[dict[str, Any] | None] = mapped_column(_JSON)


def _feature_value(column: str) -> CheckConstraint:
    return CheckConstraint(
        f"({column}_deg IS NULL) <> ({column}_missing_reason IS NULL) AND "
        f"({column}_deg IS NULL OR {column}_deg BETWEEN 0 AND 180)",
        name=column,
    )


class ShotPoseSample(_OwnedRecord, Base):
    __tablename__ = SHOT_POSE_TABLE
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("clip_id", "clips", "match_context_id"),
        _ref("point_id", "points", "clip_id"),
        _ref("ball_event_id", "ball_events", "clip_id"),
        _owned_index("match_context_id", "input_sha256"),
        UniqueConstraint("owner_team_id", "input_sha256", "ball_event_id"),
        _sha256("input_sha256"),
        _choices("pose_version", (SHOT_POSE_VERSION,)),
        _choices("side", ("A", "B")),
        _choices("outcome", get_args(ShotPoseOutcome)),
        _choices("outcome_basis", get_args(ShotPoseBasis)),
        _choices("miss_kind", get_args(ShotPoseMissKind)),
        CheckConstraint("frame >= 0 AND (frame_uncertainty IS NULL OR frame_uncertainty >= 0)", name="frame"),
        CheckConstraint(
            "(hitter_slot IS NULL) = (local_track_id IS NULL) AND (hitter_slot IS NULL OR hitter_slot BETWEEN 0 AND 3)",
            name="hitter_slot",
        ),
        CheckConstraint(
            "(skeleton_json IS NULL) = (pose_missing_reason IS NOT NULL) AND "
            "(pose_missing_reason IS NOT NULL OR hitter_slot IS NOT NULL)",
            name="skeleton",
        ),
        CheckConstraint(
            "(outcome = 'success' AND outcome_basis IN ('continued_play', 'reviewed_unreturned', 'reviewed_serve_in') "
            "AND miss_kind IS NULL AND outcome_held_reason IS NULL) OR "
            "(outcome = 'miss' AND outcome_basis IN ('reviewed_terminal_error', 'reviewed_serve_fault') "
            "AND miss_kind IS NOT NULL AND outcome_held_reason IS NULL) OR "
            "(outcome = 'held' AND outcome_basis IS NULL AND miss_kind IS NULL AND outcome_held_reason IS NOT NULL)",
            name="outcome_label",
        ),
        _feature_value("trunk_lean"),
        _feature_value("knee_flexion"),
    )

    match_context_id: Mapped[int] = mapped_column(BigInteger)
    clip_id: Mapped[int] = mapped_column(BigInteger)
    point_id: Mapped[int | None] = mapped_column(BigInteger)
    ball_event_id: Mapped[int] = mapped_column(BigInteger)
    input_sha256: Mapped[str] = mapped_column(Text)
    pose_version: Mapped[str] = mapped_column(Text)
    frame: Mapped[int]
    frame_uncertainty: Mapped[int | None]
    subtype: Mapped[str | None] = mapped_column(Text)
    stroke: Mapped[str | None] = mapped_column(Text)
    hitter_slot: Mapped[int | None]
    local_track_id: Mapped[int | None]
    player_id: Mapped[str | None] = mapped_column(Text)
    side: Mapped[str | None] = mapped_column(Text)
    pose_missing_reason: Mapped[str | None] = mapped_column(Text)
    outcome: Mapped[ShotPoseOutcome] = mapped_column(Text)
    outcome_basis: Mapped[str | None] = mapped_column(Text)
    miss_kind: Mapped[str | None] = mapped_column(Text)
    outcome_held_reason: Mapped[str | None] = mapped_column(Text)
    trunk_lean_deg: Mapped[float | None] = mapped_column(Double)
    trunk_lean_missing_reason: Mapped[str | None] = mapped_column(Text)
    knee_flexion_deg: Mapped[float | None] = mapped_column(Double)
    knee_flexion_missing_reason: Mapped[str | None] = mapped_column(Text)
    quality_json: Mapped[dict[str, Any]] = mapped_column(_JSON)
    skeleton_json: Mapped[dict[str, Any] | None] = mapped_column(_JSON)
    evidence_json: Mapped[dict[str, Any]] = mapped_column(_JSON)


class ClipBodyMotion(_OwnedRecord, Base):
    __tablename__ = BODY_MOTION_TABLE
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("clip_id", "clips", "match_context_id"),
        UniqueConstraint("owner_team_id", "clip_id", "motion_version"),
        _choices("motion_version", (BODY_MOTION_VERSION,)),
        _sha256("motion_sha256"),
        CheckConstraint("frames > 0 AND players BETWEEN 1 AND 4 AND octet_length(payload) > 0", name="size"),
    )

    match_context_id: Mapped[int] = mapped_column(BigInteger)
    clip_id: Mapped[int] = mapped_column(BigInteger)
    motion_version: Mapped[str] = mapped_column(Text)
    frames: Mapped[int]
    players: Mapped[int]
    tracks_json: Mapped[list[dict[str, Any]]] = mapped_column(_JSON)
    evidence_json: Mapped[dict[str, Any]] = mapped_column(_JSON)
    motion_sha256: Mapped[str] = mapped_column(Text)
    payload: Mapped[bytes] = mapped_column(LargeBinary)


class ServeAttempt(_OwnedRecord, Base):
    __tablename__ = "serve_attempts"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("point_id", "points", "clip_id"),
        _ref("ball_event_id", "ball_events", "clip_id", "point_id"),
        UniqueConstraint("owner_team_id", "point_id", "attempt_index"),
        _owned_index("ball_event_id", "serve_number"),
        _choices("serve_number", (1, 2)),
        _choices("result", ("in", "fault", "let", "unknown")),
        CheckConstraint("attempt_index >= 0 AND replay_index >= 0", name="order"),
        CheckConstraint("result = 'fault' OR fault_cause IS NULL", name="fault_cause"),
    )

    clip_id: Mapped[int] = mapped_column(BigInteger)
    point_id: Mapped[int] = mapped_column(BigInteger)
    ball_event_id: Mapped[int | None] = mapped_column(BigInteger)
    attempt_index: Mapped[int]
    serve_number: Mapped[int | None]
    replay_index: Mapped[int | None]
    result: Mapped[str] = mapped_column(Text, server_default="unknown")
    fault_cause: Mapped[str | None] = mapped_column(Text)
    source_kind: Mapped[str] = mapped_column(Text)
    evidence_json: Mapped[dict[str, Any]] = mapped_column(
        _JSON, server_default=_EMPTY_OBJECT
    )


class PointOutcomeGtRelease(_OwnedRecord, Base):
    """One frozen point outcome GT file checked against one ingest run."""

    __tablename__ = "point_outcome_gt_releases"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("ingest_run_id", "ingest_runs", "dataset_id", "video_id"),
        UniqueConstraint("owner_team_id", "id"),
        UniqueConstraint(
            "owner_team_id",
            "ingest_run_id",
            "gt_sha256",
            name="uq_point_outcome_gt_releases_digest",
        ),
        _owned_index("ingest_run_id"),
        _choices("gt_schema", (GT_SCHEMA,)),
        _choices("gt_version", GT_VERSIONS),
        _choices("release_lineage", OUTCOME_GT_LINEAGES),
        _sha256("gt_sha256"),
        _sha256("annotation_manifest_sha256"),
        _sha256("projects_json_sha256"),
        _sha256("serve_observations_sha256"),
        _sha256("release_manifest_sha256"),
    )

    ingest_run_id: Mapped[int] = mapped_column(BigInteger)
    dataset_id: Mapped[str] = mapped_column(Text)
    video_id: Mapped[str] = mapped_column(Text)
    gt_schema: Mapped[str] = mapped_column(Text)
    gt_version: Mapped[int]
    gt_sha256: Mapped[str] = mapped_column(Text)
    protocol: Mapped[str] = mapped_column(Text)
    annotation_manifest_sha256: Mapped[str] = mapped_column(Text)
    projects_json_sha256: Mapped[str] = mapped_column(Text)
    serve_observations_sha256: Mapped[str | None] = mapped_column(Text)
    release_manifest_sha256: Mapped[str] = mapped_column(Text)
    release_lineage: Mapped[str] = mapped_column(Text)
    adapter_version: Mapped[str] = mapped_column(Text)
    summary_json: Mapped[dict[str, Any]] = mapped_column(_JSON)


class PointOutcomeGtLabel(_OwnedRecord, Base):
    """A reviewed terminal outcome for one ingested point, with its source kind."""

    __tablename__ = "point_outcome_gt_labels"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("release_id", "point_outcome_gt_releases"),
        _ref("point_id", "points", "clip_id"),
        _ref("deciding_contact_event_id", "ball_events", "clip_id"),
        _ref("terminal_event_id", "ball_events", "clip_id"),
        UniqueConstraint("owner_team_id", "id"),
        UniqueConstraint("owner_team_id", "clip_id", "id"),
        UniqueConstraint("owner_team_id", "release_id", "point_id"),
        UniqueConstraint("owner_team_id", "release_id", "clip_id"),
        _owned_index("clip_id"),
        _choices("terminal_cause", get_args(TerminalCause)),
        _choices("confidence", OUTCOME_GT_CONFIDENCES),
        _choices("label_source_kind", OUTCOME_GT_SOURCE_KINDS),
        _choices("winner_team", ("A", "B")),
        _choices("winner_side", (-1, 1)),
        _choices("deciding_contact_side", (-1, 1)),
        _choices("winner_consistency", ("consistent", "conflict")),
        CheckConstraint(
            "(terminal_cause = 'unknown') = (undetermined_reason IS NOT NULL)",
            name="undetermined_reason",
        ),
        CheckConstraint(
            "point_id IS NOT NULL OR coalesce("
            "jsonb_typeof(evidence_json->'sequence_binding') = 'object' "
            "AND jsonb_typeof(evidence_json#>'{sequence_binding,hold_reason}') = 'string', false)",
            name="unlinked_sequence_hold",
        ),
        CheckConstraint(
            "(terminal_cause IN ('unreturned', 'other')) = (cause_detail IS NOT NULL)",
            name="cause_detail",
        ),
        CheckConstraint(
            "(label_source_kind = 'ai_draft' AND reviewer LIKE 'ai:_%') "
            "OR (label_source_kind <> 'ai_draft' AND reviewer LIKE 'human:_%')",
            name="reviewer",
        ),
        CheckConstraint(
            "(terminal_frame IS NULL) = (terminal_time_s IS NULL) "
            "AND (terminal_frame IS NULL OR (terminal_frame >= 0 AND terminal_time_s >= 0))",
            name="terminal_time",
        ),
    )

    release_id: Mapped[int] = mapped_column(BigInteger)
    clip_id: Mapped[int] = mapped_column(BigInteger)
    point_id: Mapped[int | None] = mapped_column(BigInteger)
    point_key: Mapped[str] = mapped_column(Text)
    match_point_key: Mapped[str | None] = mapped_column(Text)
    terminal_cause: Mapped[TerminalCause] = mapped_column(Text)
    cause_detail: Mapped[str | None] = mapped_column(Text)
    undetermined_reason: Mapped[str | None] = mapped_column(Text)
    deciding_contact_event_id: Mapped[int | None] = mapped_column(BigInteger)
    deciding_contact_side: Mapped[int | None]
    terminal_event_id: Mapped[int | None] = mapped_column(BigInteger)
    terminal_frame: Mapped[int | None]
    terminal_time_s: Mapped[float | None] = mapped_column(Double)
    winner_team: Mapped[str | None] = mapped_column(Text)
    winner_side: Mapped[int | None]
    winner_consistency: Mapped[str] = mapped_column(Text)
    confidence: Mapped[str] = mapped_column(Text)
    label_source_kind: Mapped[str] = mapped_column(Text)
    reviewer: Mapped[str] = mapped_column(Text)
    rationale: Mapped[str] = mapped_column(Text)
    evidence_json: Mapped[dict[str, Any]] = mapped_column(_JSON)


class PointOutcomeGtServeAttempt(_OwnedRecord, Base):
    """A reviewed serve attempt of one GT label, in the store's fault vocabulary."""

    __tablename__ = "point_outcome_gt_serve_attempts"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("label_id", "point_outcome_gt_labels", "clip_id"),
        _ref("ball_event_id", "ball_events", "clip_id"),
        UniqueConstraint("owner_team_id", "label_id", "attempt_index"),
        _owned_index("ball_event_id"),
        _choices("serve_number", (1, 2)),
        _choices("result", OUTCOME_GT_SERVE_RESULTS),
        _choices("fault_cause", OUTCOME_GT_FAULT_CAUSES),
        _choices("result_basis", tuple(basis.value for basis in ServeEvidenceBasis)),
        CheckConstraint(
            "jsonb_typeof(result_evidence_json) = 'object' AND "
            "(result_basis <> 'unknown' OR "
            "coalesce(jsonb_typeof(result_evidence_json->'reason') = 'string', false))",
            name="result_evidence",
        ),
        CheckConstraint(
            "result = 'fault' OR fault_cause IS NULL", name="fault_cause_result"
        ),
        CheckConstraint(
            "attempt_index >= 0 AND (serve_number IS NULL) = (replay_index IS NULL) "
            "AND (replay_index IS NULL OR replay_index >= 0)",
            name="order",
        ),
    )

    label_id: Mapped[int] = mapped_column(BigInteger)
    clip_id: Mapped[int] = mapped_column(BigInteger)
    ball_event_id: Mapped[int | None] = mapped_column(BigInteger)
    attempt_index: Mapped[int]
    serve_number: Mapped[int | None]
    replay_index: Mapped[int | None]
    result: Mapped[str] = mapped_column(Text)
    fault_cause: Mapped[str | None] = mapped_column(Text)
    result_basis: Mapped[str] = mapped_column(Text)
    result_evidence_json: Mapped[dict[str, Any]] = mapped_column(_JSON)


def _metric_count_relation() -> CheckConstraint:
    exact_counts = ", ".join(
        repr(metric.metric_id)
        for metric in METRIC_DEFINITIONS.values()
        if metric.count_relation == "exact_count"
    )
    multi_per_unit = ", ".join(
        repr(metric.metric_id)
        for metric in METRIC_DEFINITIONS.values()
        if metric.count_relation == "multi_per_unit"
    )
    return CheckConstraint(
        f"definition_version <> {DEFINITION_VERSION!r} OR "
        f"((metric_id IN ({multi_per_unit}) OR numerator <= denominator) "
        f"AND (metric_id NOT IN ({exact_counts}) OR numerator = denominator))",
        name="count_relation",
    )


class MetricSnapshot(_OwnedRecord, Base):
    __tablename__ = "metric_snapshots"
    __table_args__ = (
        _choices("visibility", VISIBILITIES),
        _ref("match_context_id", "match_contexts"),
        _owned_index("match_context_id", "metric_id"),
        _choices("status", get_args(MetricStatus)),
        _choices("estimate_kind", get_args(EstimateKind)),
        CheckConstraint(
            "estimate_kind <> 'bounds' OR metric_id IN ("
            + ", ".join(
                repr(metric.metric_id)
                for metric in METRIC_DEFINITIONS.values()
                if metric.value_kind == "rate" and metric.metric_id != POSITION_METRIC
            )
            + ")",
            name="bounds_rate",
        ),
        CheckConstraint(
            "archived OR coalesce(jsonb_typeof(filters->'input_policy') = 'object' "
            "AND filters->>'mode' IN ('gt', 'hybrid', 'auto', 'annotated_sequence', 'reviewed_sequence') "
            "AND filters->>'mode' = filters#>>'{input_policy,mode}' "
            "AND jsonb_typeof(filters#>'{input_policy,outcome_gt}') IN ('null', 'object') "
            "AND (filters->>'mode' NOT IN ('auto', 'annotated_sequence') "
            "OR filters#>'{input_policy,outcome_gt}' = 'null'::jsonb) "
            "AND (filters->>'mode' <> 'reviewed_sequence' "
            "OR jsonb_typeof(filters#>'{input_policy,outcome_gt}') = 'object'), false)",
            name="current_input_policy",
        ),
        CheckConstraint("NOT archived", name="new_snapshots_active"),
        CheckConstraint(
            "(estimate_kind = 'bounds' AND value IS NULL AND "
            "lower_bound IS NOT NULL AND upper_bound IS NOT NULL AND "
            "0 <= lower_bound AND lower_bound <= upper_bound AND upper_bound <= 1) "
            "OR (estimate_kind <> 'bounds' AND lower_bound IS NULL AND upper_bound IS NULL "
            "AND ((estimate_kind = 'unavailable' AND denominator = 0 AND value IS NULL) "
            "OR (estimate_kind IN ('exact', 'reference') AND denominator > 0 AND value IS NOT NULL)))",
            name="estimate",
        ),
        _metric_count_relation(),
        CheckConstraint(
            "jsonb_typeof(source_ids) = 'object' AND "
            "(denominator = 0 OR source_ids <> '{}'::jsonb)",
            name="source_ids",
        ),
        CheckConstraint(
            "numerator >= 0 AND denominator >= 0 AND unknown_count >= 0 "
            "AND resolved_count = denominator "
            "AND candidate_count >= resolved_count + unknown_count",
            name="counts",
        ),
        CheckConstraint(
            "(denominator = 0 AND numerator = 0 AND value IS NULL AND status = 'unavailable') "
            "OR (denominator > 0 AND "
            "((unknown_count = 0 AND status = 'complete') "
            "OR (unknown_count > 0 AND status = 'partial')))",
            name="availability",
        ),
    )

    match_context_id: Mapped[int] = mapped_column(BigInteger)
    metric_id: Mapped[str] = mapped_column(Text)
    definition_version: Mapped[str] = mapped_column(Text)
    subject_type: Mapped[str] = mapped_column(Text)
    subject_id: Mapped[str] = mapped_column(Text)
    filters: Mapped[dict[str, Any]] = mapped_column(_JSON)
    bin_version: Mapped[str | None] = mapped_column(Text)
    numerator: Mapped[int]
    denominator: Mapped[int]
    value: Mapped[float | None] = mapped_column(Double)
    estimate_kind: Mapped[EstimateKind] = mapped_column(Text)
    archived: Mapped[bool] = mapped_column(server_default=false())
    lower_bound: Mapped[float | None] = mapped_column(Double)
    upper_bound: Mapped[float | None] = mapped_column(Double)
    candidate_count: Mapped[int]
    resolved_count: Mapped[int]
    unknown_count: Mapped[int]
    excluded_by_reason: Mapped[dict[str, int]] = mapped_column(_JSON)
    status: Mapped[MetricStatus] = mapped_column(Text)
    source_ids: Mapped[dict[str, list[int | str]]] = mapped_column(_JSON)


def _validate_metric_snapshot(
    _mapper: Mapper[MetricSnapshot], _connection: Connection, snapshot: MetricSnapshot
) -> None:
    if snapshot.archived:
        raise ValueError("Only schema migrations may archive metric snapshots")
    snapshot_policy(snapshot.filters)
    MetricRecord.from_record(
        {name: getattr(snapshot, name) for name in MetricRecord.__dataclass_fields__}
    )


event.listen(MetricSnapshot, "before_insert", _validate_metric_snapshot)
event.listen(MetricSnapshot, "before_update", _validate_metric_snapshot)
