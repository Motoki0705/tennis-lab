"""Tennis Web v0 response models and their JSON field names."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue
from pydantic.alias_generators import to_camel

from src.tennis_scene.analytics.body_motion import BODY_MOTION_VERSION
from src.tennis_scene.analytics.contact_form import CONTACT_FORM_VERSION
from src.tennis_scene.analytics.facts.metric_evidence import (
    PracticalSource,
    PracticalVersion,
)
from src.tennis_scene.analytics.metrics import EstimateKind, MetricStatus, SubjectType
from src.tennis_scene.analytics.outcome_gt.vocabulary import (
    GroundTruthConfidence,
    GroundTruthSource,
)
from src.tennis_scene.analytics.positioning_contract import (
    COORDINATE_SYSTEM,
    PositionOutcome,
    PositionPhase,
    PositionZone,
)
from src.tennis_scene.analytics.serve_analysis import (
    ServeNumber,
    ServeResult,
)
from src.tennis_scene.analytics.serve_conditions import (
    ServeCourse,
    ServePointOutcome,
    ServeSide,
    ServeType,
)
from src.tennis_scene.analytics.shot_analysis import (
    AnalysisStroke,
    ContactZone,
    ContactZoneVersion,
    StrokeType,
    TrajectoryPoint,
)
from src.tennis_scene.analytics.shot_outcomes import ShotOutcomeKind, ShotOutcomeResult
from src.tennis_scene.analytics.shot_pose_contract import (
    SHOT_POSE_VERSION,
    ShotPoseBasis,
    ShotPoseMissKind,
    ShotPoseOutcome,
)
from src.utils.tennis_scoring import CourtEnd, Side

CONTRACT_VERSION = "tennis-web.v0"
ResolutionStatus = Literal["confirmed", "estimated"]
ShotRole = Literal["serve", "return", "rally"]
CourtEndSource = Literal["match_sequence", "pair_assignment", "c16_player_observations"]
MetricScope = Literal["side", "player", "match"]
TerminalCause = Literal[
    "winner",
    "unreturned",
    "net_error",
    "out_long",
    "out_wide",
    "out_both",
    "double_fault",
    "other",
    "unknown",
]


class ResponseModel(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel,
        validate_by_name=True,
        extra="forbid",
        allow_inf_nan=False,
        json_schema_serialization_defaults_required=True,
    )


class ApiError(ResponseModel):
    detail: str


class Health(ResponseModel):
    status: Literal["ok"]


class SideCounts(ResponseModel):
    A: int = Field(alias="A")
    B: int = Field(alias="B")


class LostCounts(ResponseModel):
    A: int | None = Field(alias="A")
    B: int | None = Field(alias="B")


class PlayerRef(ResponseModel):
    id: str
    display_name: str
    name_is_placeholder: bool
    role: Literal["front", "back"] | None


class MatchPair(ResponseModel):
    id: str
    label: str
    label_is_placeholder: bool
    side: Side | None
    player_ids: list[str]


class MatchSide(ResponseModel):
    id: Side
    label: str
    label_is_placeholder: bool
    players: list[PlayerRef]


class MatchFormat(ResponseModel):
    kind: Literal["doubles"]
    games_to_play: int | None


class MatchResult(ResponseModel):
    games: SideCounts | None
    winner: Side | None
    status: ResolutionStatus | Literal["unknown"]


class MatchCoverage(ResponseModel):
    points_total: int
    points_with_winner: int
    points_with_confirmed_winner: int
    unresolved_point_candidates: int
    shots_total: int
    shots_with_landing: int


class EstimationMode(StrEnum):
    BEST_ESTIMATE = "best_estimate"
    STRICT = "strict"


class EstimationSource(ResponseModel):
    estimation_mode: EstimationMode
    fallback_reason: Literal["best_estimate_unavailable"] | None = Field(
        default=None, description="Set only when the requested best estimate was absent and strict was served.",
    )


class MatchSource(EstimationSource):
    # List summaries published before the mode was recorded were always strict.
    estimation_mode: EstimationMode = EstimationMode.STRICT
    input_policy: Literal["auto", "hybrid", "gt", "annotated_sequence", "reviewed_sequence"]
    release: str
    manifest_sha256: str | None
    generation: str | None
    definition_version: str | None
    generated_at: AwareDatetime


class MatchSummary(ResponseModel):
    id: str
    title: str
    played_on: date | None
    imported_at: AwareDatetime = Field(
        description="When the match was imported into the analytics database."
    )
    venue: str | None
    sport: Literal["soft_tennis"]
    format: MatchFormat
    sides: tuple[MatchSide, MatchSide]
    players: list[PlayerRef]
    pairs: list[MatchPair]
    result: MatchResult
    coverage: MatchCoverage
    source: MatchSource
    metrics_status: Literal["current", "stale"] = Field(
        description="Whether the saved metrics describe the current analytics inputs."
    )
    is_demo: bool


class ConfirmedValue(ResponseModel):
    kind: Literal["confirmed"] = "confirmed"
    value: float
    numerator: int | None
    denominator: int | None


class ReferenceValue(ResponseModel):
    kind: Literal["reference"] = "reference"
    value: float
    numerator: int | None
    denominator: int
    unresolved: int


class IntervalValue(ResponseModel):
    kind: Literal["interval"] = "interval"
    low: float
    high: float
    reference: float | None
    denominator: int
    unresolved: int


class UnavailableValue(ResponseModel):
    kind: Literal["unavailable"] = "unavailable"
    reason: str


StrictMetricValue = Annotated[
    ConfirmedValue | ReferenceValue | IntervalValue | UnavailableValue,
    Field(discriminator="kind"),
]
MetricValue = Annotated[
    ConfirmedValue | ReferenceValue | UnavailableValue,
    Field(discriminator="kind"),
]


class MetricDefinition(ResponseModel):
    id: str
    scope: MetricScope = Field(
        description="Side scope uses scoring sides A and B. Match scope covers subjects without a scoring-side key."
    )
    label: str
    description: str
    group: Literal["scoring", "serve", "return", "rally"]
    unit: Literal["ratio", "count", "shots", "kmh", "m"]
    higher_is_better: bool | None
    definition_version: str


class PracticalMetricEvidence(ResponseModel):
    version: PracticalVersion
    value: float | None
    numerator: int
    denominator: int
    candidate_count: int
    unknown_count: int
    estimated_count: int
    by_source: dict[PracticalSource, int]
    measurement_sum: float | None
    lower_bound: float | None = Field(default=None, exclude_if=lambda value: value is None)
    upper_bound: float | None = Field(default=None, exclude_if=lambda value: value is None)
    unresolved_point_count: int | None = Field(default=None, exclude_if=lambda value: value is None)


class EstimatedInputGroup(ResponseModel):
    """Distinct substituted fields sharing the same rule, original hold and source table."""

    rule: str
    reason: str
    table: str
    count: int = Field(gt=0, strict=True)


class MetricEvidence(ResponseModel):
    snapshot_id: str
    subject_type: SubjectType
    subject_id: str
    filters: dict[str, JsonValue]
    bin_version: str | None
    status: MetricStatus
    estimate_kind: EstimateKind
    numerator: int
    denominator: int
    candidate_count: int
    unknown_count: int
    unknown_by_reason: dict[str, int]
    excluded_by_reason: dict[str, int]
    estimated_input_count: int = Field(ge=0, strict=True)
    estimated_input_breakdown: list[EstimatedInputGroup] | None = Field(
        default=None, exclude_if=lambda value: value is None, description="Omitted for strict statistics."
    )
    winner_source: Literal["projects_json", "match_sequence"] | None = None
    strict_value: StrictMetricValue
    practical: PracticalMetricEvidence | None


class MetricCell(ResponseModel):
    metric_id: str
    side: Side | None = Field(
        description="Scoring side for a team cell."
    )
    player_id: str | None = Field(default=None, description="Global player ID for an individual cell.")
    condition: str | None = Field(
        description="Stable key, or null for an unconditioned cell. Stroke and zone cells use stroke=forehand, zone=baseline or stroke=forehand&zone=baseline."
    )
    value: MetricValue
    evidence: MetricEvidence | None


class CourtPoint(ResponseModel):
    x: float
    y: float


class PositionQuery(ResponseModel):
    estimation_mode: EstimationMode = EstimationMode.BEST_ESTIMATE
    phase: PositionPhase | None = None
    outcome: PositionOutcome | None = None
    side: Side | None = None
    point_id: str | None = None
    player_id: str | None = None
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=100, ge=1, le=500)


class PositionInput(ResponseModel):
    manifest_sha256: str
    scene_schema_version: int
    scene_sha256: str
    scene_index_sha256: str
    position_version: Literal["player_position.v1"]
    zone_version: Literal["player_position_zone.v1"]


class PositionSupport(ResponseModel):
    id: str
    version: str
    links_sha256: str
    start_frame: int
    end_frame: int = Field(description="Exclusive end of the evidence interval in clip frames.")
    reason: str | None


class PositionEvidence(ResponseModel):
    source_event_id: str | None
    event_status: str | None
    identity: PositionSupport | None
    pair: PositionSupport | None
    pair_key: str | None
    team_assignment_ids: list[str]
    source_court_end_of_a: Literal[-1, 1] | None
    winner_source: Literal["projects_json"] | None
    projects_sha256: str | None
    outcome_label_id: str | None
    sequence_point_id: str | None


class PositionQuality(ResponseModel):
    observed: bool | None
    position_valid: bool | None
    rejection_code: int | None
    frame_uncertainty: int | None
    timing_spread_m: float | None = Field(
        description="Largest horizontal displacement from the selected frame within the annotated time window in metres."
    )
    timing_spread_missing_reason: str | None


class PositionZonePopulation(ResponseModel):
    """Attribution and bin used for zone shares, independent of drawable coordinates."""

    player_id: str | None
    side: Side | None
    outcome: PositionOutcome | None
    outcome_missing_reason: str | None
    zone: PositionZone | None
    zone_missing_reason: str | None


ZonePopulation = PositionZonePopulation | Literal["outside_play"]


class PlayerPosition(ResponseModel):
    id: str
    phase: PositionPhase
    point_id: str
    shot_id: str | None
    clip_id: str
    frame: int | None
    time_sec: float | None
    slot: int = Field(description="Zero-based player index on the SceneResult P axis.")
    local_track_id: int | None
    player_id: str | None
    display_name: str | None
    side: Side | None
    winner_side: Side | None
    outcome: PositionOutcome | None
    outcome_missing_reason: str | None
    position: CourtPoint | None
    missing_reason: str | None
    zone: PositionZone | None
    zone_missing_reason: str | None
    zone_population: ZonePopulation | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Only present when best-estimate zone statistics use a different slot or omit the moment.",
    )
    quality: PositionQuality
    input: PositionInput
    input_sha256: str
    evidence: PositionEvidence


class PositionCoverage(ResponseModel):
    rows: int
    with_position: int
    with_outcome: int
    unassigned_by_reason: dict[str, int]
    missing_by_reason: dict[str, int]
    outcome_missing_by_reason: dict[str, int]
    zone_missing_by_reason: dict[str, int]


class PositionPage(ResponseModel):
    source: EstimationSource
    generation: str
    coordinate_system: Literal["court_pair_a_negative_y"] = COORDINATE_SYSTEM
    unavailable_reason: Literal["reviewed_sequence_required", "positioning_requires_extraction"] | None
    positions: list[PlayerPosition]
    coverage: PositionCoverage
    total: int
    offset: int
    limit: int


class ShotPoseQuery(ResponseModel):
    estimation_mode: EstimationMode = EstimationMode.BEST_ESTIMATE
    player_id: str | None = None
    stroke: StrokeType | None = None
    outcome: ShotPoseOutcome | None = None
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=100, ge=1, le=500)


class ShotPoseTimingGates(ResponseModel):
    trunk_lean_deg: float
    knee_flexion_deg: float


class ShotPoseDefinition(ResponseModel):
    """Measurement windows and gates of the served pose version."""

    feature_window_sec: tuple[float, float] = Field(description="Window of the feature median around the contact.")
    skeleton_window_sec: tuple[float, float] = Field(description="Requested window of the stored skeleton.")
    timing_gates_deg: ShotPoseTimingGates = Field(
        description="Largest change allowed over every candidate contact frame of the annotation width.",
    )
    min_distribution_shots: int
    min_distribution_points: int


class ShotPoseFeatureValue(ResponseModel):
    value_deg: float | None
    missing_reason: str | None
    window_coverage: float | None = Field(description="Share of feature-window frames with supported joints.")
    timing_spread_deg: float | None = Field(
        description="Largest difference from the annotated frame's value over the candidate contact frames.",
    )


class ShotPoseOutcomeLabel(ResponseModel):
    group: ShotPoseOutcome
    basis: ShotPoseBasis | None
    miss_kind: ShotPoseMissKind | None
    held_reason: str | None
    routes: list[str]
    sources: list[str]
    outcome_gt_label_ids: list[str]


ShotPoseUnavailableReason = Literal["reviewed_sequence_required", "shot_pose_requires_extraction"]


class ShotPoseInput(ResponseModel):
    manifest_sha256: str
    scene_schema_version: int
    scene_sha256: str
    scene_index_sha256: str
    scene_metadata_sha256: str
    pose_version: Literal["shot_pose.v1"]


class ShotPoseEvidence(ResponseModel):
    source_event_id: str
    event_status: str
    hitter_estimate_id: str | None
    hitter_missing_reason: str | None
    scene_player_id: str | None = Field(description="SceneResult identity of the hitter slot at the contact frame.")


class ContactForm(ResponseModel):
    """Where and how fast the hitter met the ball, at the fitted contact time."""

    offset_sec: float = Field(description="Fitted contact time minus the annotated frame's time.")
    ball: tuple[float, float, float] = Field(description="Ball at the contact in the court frame.")
    hip: tuple[float, float, float] = Field(description="Midpoint of the hitter's hips at the contact in the court frame.")
    height_m: float
    front_m: float = Field(description="Ball ahead of the hips, towards the net; negative behind them.")
    side_m: float = Field(description="Distance of the ball beside the hips, along the net.")
    velocity: tuple[float, float] | None = Field(
        description="Horizontal hip velocity in the court frame, in metres per second.",
    )
    speed_mps: float | None
    forward_speed_mps: float | None = Field(description="Hip speed towards the net; negative when moving back.")
    speed_missing_reason: str | None = Field(
        description="Why the hip velocity and both speeds are null; null when they have values.",
    )


class ShotPoseRow(ResponseModel):
    shot_id: str = Field(description="The shot list's ID of this contact.")
    point_id: str
    clip_id: str
    frame: int
    time_sec: float
    frame_uncertainty: int | None
    stroke: StrokeType | None
    player_id: str | None
    display_name: str | None
    side: Side | None
    hitter_slot: int | None = Field(description="Zero-based player index on the SceneResult P axis.")
    pose_missing_reason: str | None
    outcome: ShotPoseOutcomeLabel
    trunk_lean: ShotPoseFeatureValue
    knee_flexion: ShotPoseFeatureValue
    contact_form: ContactForm | None = Field(description="Null exactly when the shot names a missing reason for it.")
    contact_form_missing_reason: str | None
    sequence_missing_reason: str | None = Field(
        description="Why the shot's skeleton window cannot be drawn in the court frame; null when it can.",
    )
    input: ShotPoseInput
    input_sha256: str
    evidence: ShotPoseEvidence


class ShotPoseDistribution(ResponseModel):
    q1: float
    median: float
    q3: float


class ShotPoseFeatureSummary(ResponseModel):
    count: int = Field(description="Shots of the group with a feature value.")
    point_count: int
    distribution: ShotPoseDistribution | None
    distribution_hold_reason: Literal["fewer_than_min_shots", "fewer_than_min_points"] | None
    missing_by_reason: dict[str, int]
    example_shot_id: str | None = Field(description="Shot with a stored skeleton nearest the group median.")


class ShotPoseGroup(ResponseModel):
    player_id: str
    stroke: StrokeType
    outcome: Literal["success", "miss"]
    miss_kind: ShotPoseMissKind | None = Field(description="Null for all misses or successes; set for one miss kind.")
    shot_count: int
    point_count: int
    trunk_lean: ShotPoseFeatureSummary
    knee_flexion: ShotPoseFeatureSummary


class ShotPoseFeatureCoverage(ResponseModel):
    with_value: int
    missing_by_reason: dict[str, int]


class ShotPoseCoverage(ResponseModel):
    shots: int
    by_outcome: dict[str, int]
    outcome_held_by_reason: dict[str, int]
    pose_missing_by_reason: dict[str, int]
    trunk_lean: ShotPoseFeatureCoverage
    knee_flexion: ShotPoseFeatureCoverage


class ShotPosePage(ResponseModel):
    source: EstimationSource
    generation: str
    pose_version: Literal["shot_pose.v1"] = SHOT_POSE_VERSION
    contact_form_version: Literal["contact_form.v1"] = CONTACT_FORM_VERSION
    unavailable_reason: ShotPoseUnavailableReason | None
    definition: ShotPoseDefinition
    rows: list[ShotPoseRow]
    total: int
    offset: int
    limit: int
    coverage: ShotPoseCoverage = Field(description="Whole-match counts before filters and paging.")
    groups: list[ShotPoseGroup] = Field(description="Whole-match summaries before filters and paging.")


class ShotPoseContactWindow(ResponseModel):
    start: float
    end: float


class ShotPoseFrame(ResponseModel):
    t: float = Field(description="Seconds from the annotated contact frame.")
    joints: list[tuple[float, float, float] | None] = Field(
        description="COCO17 joints in court metres; null where the joint is not supported by the measurement gates.",
    )


class ShotPoseSequence(ResponseModel):
    coordinate_system: Literal["court_pair_a_negative_y"] = COORDINATE_SYSTEM
    skeleton: Literal["coco17"] = "coco17"
    fps: float
    contact_frame: int
    start_frame: int
    contact_window: ShotPoseContactWindow | None
    frames: list[ShotPoseFrame]
    ball: list[tuple[float, float, float] | None]
    court_end_source: CourtEndSource


class ShotPoseDetail(ResponseModel):
    source: EstimationSource
    generation: str
    pose_version: Literal["shot_pose.v1"] = SHOT_POSE_VERSION
    shot: ShotPoseRow
    sequence: ShotPoseSequence | None = Field(description="Null exactly when the shot names a sequence missing reason.")


class BodyShape(ResponseModel):
    """How to size the generic body for one track of a motion block."""

    scale: float = Field(description="Size of the generic body relative to its neutral rest shape.")
    joint_offsets: list[tuple[float, float, float]] = Field(
        description="Scaled rest offset of each of the 22 SMPL body joints from its parent, in metres.",
    )


class MotionPerson(ResponseModel):
    """Who a track shows on the frames from `startFrame` up to but not including `endFrame`."""

    start_frame: int
    end_frame: int
    player_id: str | None
    display_name: str | None
    side: Side | None


class PointBodyTrack(ResponseModel):
    slot: int = Field(description="Zero-based player index on the SceneResult P axis, and in the motion block.")
    body: BodyShape | None = Field(description="Null when no frame of the clip has a placed body for this track.")
    people: list[MotionPerson]


class PointMotionSequence(ResponseModel):
    fps: float
    frames: int
    half_turn: bool = Field(
        description="Turn the motion by 180 degrees about +Z to reach the court_pair_a_negative_y frame.",
    )
    court_end_source: CourtEndSource
    tracks: list[PointBodyTrack]
    payload: str = Field(description="Base64 of a zlib stream holding one body_motion.v1 block of the whole clip.")


class PointMotion(ResponseModel):
    """Every player's body and the ball on each frame of a point's clip."""

    source: EstimationSource
    generation: str
    motion_version: Literal["body_motion.v1"] = BODY_MOTION_VERSION
    point_id: str
    clip_id: str
    start_frame: int | None = Field(description="First annotated frame of the point in the clip.")
    end_frame: int | None = Field(description="Last annotated frame of the point in the clip.")
    missing_reason: str | None
    sequence: PointMotionSequence | None = Field(description="Null exactly when the point names a missing reason.")


class ShotMotionQuery(ResponseModel):
    estimation_mode: EstimationMode = EstimationMode.BEST_ESTIMATE
    player_id: str
    stroke: StrokeType


class ShotMotion(ResponseModel):
    """The hitter's body and the ball around one contact."""

    shot_id: str
    fps: float
    frames: int
    start_frame: int = Field(description="Clip frame of the window's first frame.")
    contact_index: float = Field(description="Contact on the window's frame axis; whole numbers are frames.")
    contact_time_source: Literal["fit", "annotation"]
    half_turn: bool = Field(
        description="Turn the motion by 180 degrees about +Z to reach the court_pair_a_negative_y frame.",
    )
    slot: int = Field(description="Zero-based player index of the hitter on the SceneResult P axis.")
    body: BodyShape


class ShotMotionSet(ResponseModel):
    source: EstimationSource
    generation: str
    motion_version: Literal["body_motion.v1"] = BODY_MOTION_VERSION
    unavailable_reason: ShotPoseUnavailableReason | None = Field(
        description="Why the match has no shots to cut at all; null when an empty list means no such stroke.",
    )
    player_id: str
    stroke: StrokeType
    window_sec: tuple[float, float] = Field(description="Requested window around the contact.")
    shots: list[ShotMotion]
    missing_reason_by_shot: dict[str, str]
    payload: str = Field(description="Base64 of a zlib stream holding the shots' body_motion.v1 blocks in list order.")


class ContactPosition(CourtPoint):
    height_m: float | None


class LandingPosition(CourtPoint):
    source: Literal["observed", "estimated"]
    call: Literal["in", "out", "unknown"]
    practical_call: Literal["in", "out", "unknown"] = "unknown"
    practical_sources: list[PracticalSource] = Field(default_factory=list)


class ShotHitter(ResponseModel):
    side: Side | None
    player_id: str | None
    display_name: str | None
    status: ResolutionStatus | Literal["unknown"]


class Shot(ResponseModel):
    id: str
    index: int
    time_sec: float
    clip_id: str
    hitter: ShotHitter
    stroke: StrokeType | None
    role: ShotRole | None
    court_end_source: CourtEndSource | None
    contact: ContactPosition | None
    contact_missing_reason: str | None
    landing: LandingPosition | None
    landing_missing_reason: str | None
    net_fault: bool | None
    speed_kmh: float | None
    net_clearance_m: float | None


class ShotTrajectoryInput(ResponseModel):
    scene_schema_version: int
    scene_sha256: str
    geometry_version: str
    observation_sha256: str | None


class ShotTrajectory(ResponseModel):
    version: Literal["shot_trajectory.v1"]
    coordinate_system: Literal["court_pair_a_negative_y"]
    input: ShotTrajectoryInput
    source_kind: Literal["observed", "estimated"]
    segments: list[list[TrajectoryPoint]] = Field(
        description="Continuous sample runs. Each point is [seconds since contact, x, y, z], with position in metres. Draw each run independently."
    )


class ShotAnalysisOutcome(ResponseModel):
    result: ShotOutcomeResult | None = Field(
        description="Immediate outcome evaluated by the shot miss metrics."
    )
    kind: ShotOutcomeKind
    source: str | None = Field(description="Confirmation route from analytics.")
    hold_reason: str | None = Field(
        description="Reason the result is unknown or its confirmation is outcome-dependent."
    )


class PracticalShotResult(ResponseModel):
    result: ShotOutcomeResult
    sources: list[PracticalSource]


class PracticalShotPopulation(ResponseModel):
    side: Side | None
    player_id: str | None
    stroke: StrokeType | None


class ShotAnalysisRow(Shot):
    point_id: str | None
    zone: ContactZone | None
    zone_missing_reason: str | None
    practical_zone: ContactZone | None
    outcome: ShotAnalysisOutcome
    practical_outcome: PracticalShotResult | None
    trajectory: ShotTrajectory | None
    trajectory_missing_reason: str | None
    strict_candidate: Literal[False] | None = Field(default=None, exclude_if=lambda value: value is None)
    practical_population: PracticalShotPopulation | None = Field(default=None, exclude_if=lambda value: value is None)
    practical_zone_sources: list[PracticalSource] | None = Field(default=None, exclude_if=lambda value: value is None)


class ShotAnalysisCoverage(ResponseModel):
    analyzed_shots: int
    by_stroke: dict[AnalysisStroke, int]
    by_zone: dict[ContactZone, int]
    zone_missing_by_reason: dict[str, int]
    unknown_stroke: int
    unknown_stroke_by_reason: dict[str, int]
    volley_center: int
    excluded_by_reason: dict[str, int]


class ShotQuery(ResponseModel):
    estimation_mode: EstimationMode = EstimationMode.BEST_ESTIMATE
    stroke: AnalysisStroke | None = None
    zone: ContactZone | None = None
    side: Side | None = None
    player_id: str | None = None
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=100, ge=1, le=500)


class ShotPage(ResponseModel):
    source: EstimationSource
    generation: str
    zone_version: ContactZoneVersion
    shots: list[ShotAnalysisRow]
    total: int
    offset: int
    limit: int
    coverage: ShotAnalysisCoverage


class PointScore(ResponseModel):
    games: SideCounts
    points: SideCounts


class ServeEvidence(ResponseModel):
    serve_attempt_ids: list[int]
    ball_event_ids: list[int]
    result_event_ids: list[int]
    point_ids: list[int]
    sequence_point_ids: list[int]
    geometry_id: int | None
    geometry_version: str | None
    court_profile_id: int | None
    score_source: Literal["projects_json", "match_sequence"] | None
    score_before: PointScore | None
    projects_sha256: str | None
    score_label_ids: list[int]
    attempt_source: str | None
    number_basis: str | None
    number_restriction: str | None
    result_basis: str | None
    outcome_gt_label_id: int | None
    outcome_gt_serve_attempt_id: int | None
    conflicting_attempt_fields: list[str]
    attempt_hold_reasons: list[str]
    score_side: ServeSide | None
    contact_side: ServeSide | None
    contact_x_m: float | None
    server_end: CourtEnd | None


class ServeAnalysisOutcome(ResponseModel):
    result: ServeResult | None
    kind: ShotOutcomeKind
    source: str | None
    hold_reason: str | None


class CountedFirstServe(ResponseModel):
    player_id: str
    result: Literal["in", "fault"]


class PracticalServePopulation(ResponseModel):
    server_team: Side | None
    player_id: str | None
    serve_side: ServeSide | None
    point_outcome: ServePointOutcome | None
    serve_type: ServeType | None
    result: ServeResult | None
    speed_kmh: float | None
    speed_sources: list[PracticalSource]
    result_sources: list[PracticalSource]
    first_serve: CountedFirstServe | None = Field(
        description="Set when this serve counts in the practical `serve.first_in_rate` of the player, "
        "at most once per point. `serveNumber` alone does not decide it."
    )


class ServeAnalysisRow(ResponseModel):
    id: str
    point_id: str | None
    shot_id: str | None
    server_team: Side | None
    player_id: str | None
    display_name: str | None
    player_missing_reason: str | None
    point_winner_team: Side | None
    point_outcome: ServePointOutcome | None
    point_outcome_missing_reason: str | None
    serve_side: ServeSide | None
    serve_side_missing_reason: str | None
    serve_number: ServeNumber | None
    serve_number_missing_reason: str | None
    serve_type: ServeType | None
    serve_type_missing_reason: str | None
    result: ServeResult | None
    result_missing_reason: str | None
    outcome: ServeAnalysisOutcome
    fault_cause: str | None
    course: ServeCourse | None
    course_missing_reason: str | None
    practical_course: ServeCourse | None
    practical_course_sources: list[PracticalSource]
    speed_kmh: float | None
    speed_missing_reason: str | None
    landing: LandingPosition | None
    landing_missing_reason: str | None
    trajectory: ShotTrajectory | None
    trajectory_missing_reason: str | None
    strict_candidate: Literal[False] | None = Field(default=None, exclude_if=lambda value: value is None)
    practical_population: PracticalServePopulation | None = Field(default=None, exclude_if=lambda value: value is None)
    evidence: ServeEvidence


class ServeAnalysis(ResponseModel):
    source: EstimationSource
    match_id: str
    generation: str
    serves: list[ServeAnalysisRow]
    metrics: list[MetricCell]


class PointServer(ResponseModel):
    side: Side
    player_id: str | None
    display_name: str | None
    player_hold_reason: str | None = None


class PointWinner(ResponseModel):
    side: Side
    status: ResolutionStatus
    source: Literal["projects_json", "inferred", "demo"]


class TerminalCauseEvidence(ResponseModel):
    source: str
    gt_version: int | None
    review_kind: GroundTruthSource | None
    confidence: GroundTruthConfidence | None


class PointMedia(ResponseModel):
    video_available: bool
    clip_id: str | None


class PointPlayback(PointMedia):
    source: EstimationSource
    url: str | None
    expires_at: AwareDatetime | None


class Point(ResponseModel):
    id: str
    index: int
    game_index: int | None
    score_before: PointScore | None
    score_after: PointScore | None
    server: PointServer | None
    winner: PointWinner | None
    winner_hold_reason: str | None
    terminal_cause: TerminalCause
    terminal_cause_evidence: TerminalCauseEvidence | None
    terminal_cause_hold_reason: str | None
    rally_length: int | None
    duration_sec: float | None
    media: PointMedia
    shots: list[Shot]


class PointDetail(Point):
    source: EstimationSource


class Game(ResponseModel):
    index: int
    server: Side | None
    winner: Side | None
    games_after: SideCounts | None
    is_final_game: bool


class SidePracticalMetricEvidence(ResponseModel):
    A: PracticalMetricEvidence = Field(alias="A")
    B: PracticalMetricEvidence = Field(alias="B")


class SideEstimatedInputBreakdown(ResponseModel):
    A: list[EstimatedInputGroup] = Field(alias="A")
    B: list[EstimatedInputGroup] = Field(alias="B")


class PointEnding(ResponseModel):
    cause: TerminalCause
    lost: LostCounts
    estimated_input_count: SideCounts
    estimated_input_breakdown: SideEstimatedInputBreakdown | None = Field(
        default=None, exclude_if=lambda value: value is None, description="Omitted for strict statistics."
    )
    confirmed_lost: LostCounts
    practical: SidePracticalMetricEvidence


class PointEndings(ResponseModel):
    causes: list[PointEnding]
    excluded_points: int


class MatchDetail(MatchSummary):
    best_estimate_available: bool
    metric_definitions: list[MetricDefinition]
    metrics: list[MetricCell] = Field(
        description="Unique by (metricId, side, playerId, condition). The side comparison uses unconditioned cells."
    )
    games: list[Game]
    point_endings: PointEndings
    points: list[Point]


class MatchDetailView(StrEnum):
    FULL = "full"
    OVERVIEW = "overview"
    COURT = "court"
    SHOTS = "shots"
    SERVES = "serves"
    POSITIONS = "positions"
    POINTS = "points"
