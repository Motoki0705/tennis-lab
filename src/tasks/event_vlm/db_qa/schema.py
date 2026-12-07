"""Pydantic contracts for analytics-DB derived video QA datasets."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from src.tasks.event_vlm.camera_layout import VideoLayout, video_item_count
from src.tennis_scene.analytics.facts.contracts import FactKind, FactSource
from src.tennis_scene.analytics.facts.readings import AdoptionBasis

DbQaQuestionType = Literal[
    "contact_classification",
    "same_player_pair_comparison",
    "net_zone_player_count",
    "shot_course",
    "landing_line_call",
    "shot_to_bounce_duration",
    "net_split_time_comparison",
    "bounce_within_fixed_window",
    "interval_shot_count",
    "serve_result",
    "point_terminal_cause",
    "point_winner_side",
]

ALL_QUESTION_TYPES: tuple[DbQaQuestionType, ...] = (
    "contact_classification",
    "same_player_pair_comparison",
    "net_zone_player_count",
    "shot_course",
    "landing_line_call",
    "shot_to_bounce_duration",
    "net_split_time_comparison",
    "bounce_within_fixed_window",
    "interval_shot_count",
    "serve_result",
    "point_terminal_cause",
    "point_winner_side",
)

AnswerType = Literal["contact_a1", "enum", "integer", "seconds"]
SamplingMode = Literal["uniform", "nonuniform"]
SplitName = Literal["train", "val"]

RULE_VERSION: Literal["db_qa.v3"] = "db_qa.v3"
TeacherBasis = Literal[AdoptionBasis.CONFIRMED, AdoptionBasis.POLICY_RELAX]


class StrictRecord(BaseModel):
    """Base model forbidding undeclared fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class CameraOriginSpec(StrictRecord):
    """Per-camera physical frame origin and time offset from DB clip metadata."""

    camera_id: str = Field(min_length=1)
    offset_sec: float
    source_fps: float = Field(gt=0.0)
    source_frame_start: int = Field(ge=0)
    source_frame_end: int = Field(ge=0)

    @model_validator(mode="after")  # type: ignore[untyped-decorator]
    def _validate_bounds(self) -> CameraOriginSpec:
        if self.source_frame_end < self.source_frame_start:
            raise ValueError(
                f"Invalid camera origin frame bounds for {self.camera_id}: "
                f"{self.source_frame_start}..{self.source_frame_end}"
            )
        return self


class EvidenceRef(StrictRecord):
    """Saved v2 DB row reference."""

    table: str = Field(min_length=1)
    row_id: int = Field(ge=1)
    role: str = Field(min_length=1)
    provenance: str = Field(min_length=1)


class AnswerSpec(StrictRecord):
    """Typed answer contract reusable across SFT supervision and RL rewards."""

    answer_type: AnswerType
    value: Any
    answer_bucket: str = Field(min_length=1)
    unit: str | None = None
    tolerance: float | None = Field(default=None, gt=0.0)
    allowed_values: tuple[str, ...] | None = None

    @model_validator(mode="after")  # type: ignore[untyped-decorator]
    def _validate_value(self) -> AnswerSpec:
        if self.answer_type == "contact_a1":
            if not isinstance(self.value, dict):
                raise ValueError("contact_a1 answer must be a JSON object")
            for key in ("status", "kind", "subtype"):
                if key not in self.value:
                    raise ValueError(f"contact_a1 answer missing key: {key}")
        elif self.answer_type == "enum":
            if not isinstance(self.value, str) or not self.value:
                raise ValueError("enum answer must be a non-empty string")
            if (
                self.allowed_values is not None
                and self.value not in self.allowed_values
            ):
                raise ValueError(
                    f"enum value {self.value!r} not in allowed_values {self.allowed_values}"
                )
        elif self.answer_type == "integer":
            if isinstance(self.value, bool) or not isinstance(self.value, int):
                raise ValueError("integer answer must be an int")
        elif self.answer_type == "seconds":
            if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
                raise ValueError("seconds answer must be numeric")
            if self.unit != "s":
                raise ValueError("seconds answer must set unit='s'")
            if self.tolerance is None:
                raise ValueError("seconds answer must set positive tolerance")
        return self


class VideoWindowSpec(StrictRecord):
    """Per-QA video input specification with per-camera physical frame sync & guards."""

    clip_id: str = Field(min_length=1)
    start_frame: int = Field(ge=0)
    stop_frame: int = Field(ge=1)
    start_global_sec: float
    stop_global_sec: float
    extends_beyond_clip_end: bool
    next_clip_guard_sec: float | None = None
    fps: float = Field(gt=0.0)
    sampling_mode: SamplingMode
    sample_frames: tuple[int, ...] = Field(min_length=1)
    sample_relative_sec: tuple[float, ...] = Field(min_length=1)
    camera_ids: tuple[str, ...] = Field(min_length=1)
    camera_origins: dict[str, CameraOriginSpec] = Field(default_factory=dict)
    camera_physical_frame_spans: dict[str, tuple[int, int]] = Field(
        default_factory=dict
    )
    layout: VideoLayout
    cell_size: tuple[int, int]
    composed_size: tuple[int, int]
    estimated_video_tokens: int = Field(ge=1)

    @model_validator(mode="after")  # type: ignore[untyped-decorator]
    def _validate_window(self) -> VideoWindowSpec:
        if self.stop_frame <= self.start_frame:
            raise ValueError("stop_frame must be greater than start_frame")
        if self.stop_global_sec <= self.start_global_sec:
            raise ValueError("stop_global_sec must be greater than start_global_sec")
        if len(self.sample_frames) != len(self.sample_relative_sec):
            raise ValueError("sample_frames and sample_relative_sec length mismatch")
        if list(self.sample_frames) != sorted(self.sample_frames):
            raise ValueError("sample_frames must be sorted in ascending order")
        if (
            self.sample_frames[0] < self.start_frame
            or self.sample_frames[-1] >= self.stop_frame
        ):
            raise ValueError("sample_frames must lie within [start_frame, stop_frame)")
        if (
            self.extends_beyond_clip_end
            and self.next_clip_guard_sec is not None
            and (self.stop_global_sec > self.next_clip_guard_sec + 1e-6)
        ):
            raise ValueError(
                f"Extended window stop {self.stop_global_sec:.3f}s exceeds next-clip guard "
                f"{self.next_clip_guard_sec:.3f}s"
            )
        for cam in self.camera_ids:
            if cam not in self.camera_origins:
                raise ValueError(f"Missing camera_origins entry for {cam}")
            if cam not in self.camera_physical_frame_spans:
                raise ValueError(f"Missing camera_physical_frame_spans entry for {cam}")
        video_item_count(len(self.camera_ids), self.layout)
        return self


class _QuestionRecord(StrictRecord):
    question_id: str = Field(min_length=1)
    variant_id: str = Field(min_length=1)
    question_type: DbQaQuestionType
    split: SplitName
    dataset_id: str = Field(min_length=1)
    video_id: str = Field(min_length=1)
    clip_id: str = Field(min_length=1)
    match_point_key: str = Field(min_length=1)
    target_frames: tuple[int, ...]
    question: str = Field(min_length=1)
    answer: AnswerSpec
    window: VideoWindowSpec
    snapshot_sha256: str = Field(min_length=64, max_length=64)
    v4_manifest_sha256: str = Field(min_length=64, max_length=64)
    gt_release_sha256: str | None = None
    media_sha256: dict[str, str] = Field(default_factory=dict)


class DbQaRecord(_QuestionRecord):
    """Read the saved v2 records used by the mixed SFT pipeline."""

    schema_version: Literal["event_vlm.db_qa_record.v2"] = "event_vlm.db_qa_record.v2"
    evidence: tuple[EvidenceRef, ...] = Field(min_length=1)
    provenance_tier: Literal["tier1_direct", "tier2_derived", "tier3_uncertain"]
    provenance_tags: tuple[str, ...] = Field(min_length=1)
    rule_version: str = "db_qa.v2"


class FactEvidence(StrictRecord):
    """Ledger ID, admission and source of the value used to answer a question."""

    record_id: str = Field(min_length=1)
    kind: FactKind
    adoption_basis: TeacherBasis
    source: FactSource


class LedgerQaRecord(_QuestionRecord):
    schema_version: Literal["event_vlm.db_qa_record.v3"] = "event_vlm.db_qa_record.v3"
    rule_version: Literal["db_qa.v3"] = RULE_VERSION
    anchor_events: tuple[str, ...]
    evidence: tuple[FactEvidence, ...] = Field(min_length=1)

    @property
    def adoption_basis(self) -> TeacherBasis:
        if any(
            ref.adoption_basis == AdoptionBasis.POLICY_RELAX for ref in self.evidence
        ):
            return AdoptionBasis.POLICY_RELAX
        return AdoptionBasis.CONFIRMED


QaRecord = DbQaRecord | LedgerQaRecord
QA_RECORD_ADAPTER: TypeAdapter[QaRecord] = TypeAdapter(
    Annotated[QaRecord, Field(discriminator="schema_version")]
)


class DbQaManifest(StrictRecord):
    """Manifest pinning inputs, split isolation, and audit statistics."""

    schema_version: Literal["event_vlm.db_qa_manifest.v3"] = (
        "event_vlm.db_qa_manifest.v3"
    )
    rule_version: str = RULE_VERSION
    dataset_id: str
    video_id: str
    ingest_run_id: int
    owner_team_id: int
    match_context_id: int
    snapshot_sha256: str
    ledger_sha256: str
    teacher_sha256: str
    policy_sha256: str
    v4_manifest_sha256: str
    gt_release_sha256: str | None
    camera_seed: int
    min_cameras: int
    max_cameras: int
    total_records: int
    split_counts: dict[str, int]
    question_type_counts: dict[str, dict[str, int]]
    adoption_basis_counts: dict[str, dict[str, int]]
    camera_count_distribution: dict[str, int]
    layout_distribution: dict[str, int]
    token_budget_max: int
    max_estimated_video_tokens: int
    split_isolation_verified: bool
    physical_frame_isolation_verified: bool
    test_split_excluded: bool
    files_sha256: dict[str, str]
