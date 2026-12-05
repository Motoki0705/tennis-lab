"""Tennis Web v0 response models and their JSON field names."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue
from pydantic.alias_generators import to_camel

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
from src.utils.tennis_scoring import Side

CONTRACT_VERSION = "tennis-web.v0"
ResolutionStatus = Literal["confirmed", "estimated"]
StrokeType = Literal[
    "serve_overhead",
    "serve_underhand",
    "forehand",
    "backhand",
    "volley_forehand",
    "volley_backhand",
    "volley_center",
    "smash",
]
ShotRole = Literal["serve", "return", "rally"]
CourtEndSource = Literal["match_sequence", "pair_assignment", "c16_player_observations"]
MetricScope = Literal["side", "match"]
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


class MatchSource(ResponseModel):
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


MetricValue = Annotated[
    ConfirmedValue | ReferenceValue | IntervalValue | UnavailableValue,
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
    winner_source: Literal["projects_json"] | None = None


class MetricCell(ResponseModel):
    metric_id: str
    side: Side | None = Field(
        description="Scoring side, or null for a match-scoped definition."
    )
    condition: str | None = Field(
        description="Stable condition key, or null for an unconditioned cell."
    )
    value: MetricValue
    evidence: MetricEvidence | None


class CourtPoint(ResponseModel):
    x: float
    y: float


class PositionQuery(ResponseModel):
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
    side: Side | None
    winner_side: Side | None
    outcome: PositionOutcome | None
    outcome_missing_reason: str | None
    position: CourtPoint | None
    missing_reason: str | None
    zone: PositionZone | None
    zone_missing_reason: str | None
    quality: PositionQuality
    input: PositionInput
    input_sha256: str
    evidence: PositionEvidence


class PositionCoverage(ResponseModel):
    rows: int
    with_position: int
    with_outcome: int
    missing_by_reason: dict[str, int]
    outcome_missing_by_reason: dict[str, int]
    zone_missing_by_reason: dict[str, int]


class PositionPage(ResponseModel):
    coordinate_system: Literal["court_pair_a_negative_y"] = COORDINATE_SYSTEM
    unavailable_reason: Literal["reviewed_sequence_required", "positioning_requires_extraction"] | None
    positions: list[PlayerPosition]
    coverage: PositionCoverage
    total: int
    offset: int
    limit: int


class ContactPosition(CourtPoint):
    height_m: float | None


class LandingPosition(CourtPoint):
    source: Literal["observed", "estimated"]
    call: Literal["in", "out", "unknown"]


class ShotHitter(ResponseModel):
    side: Side | None
    player_id: str | None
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


class PointScore(ResponseModel):
    games: SideCounts
    points: SideCounts


class PointServer(ResponseModel):
    side: Side
    player_id: str | None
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


class Game(ResponseModel):
    index: int
    server: Side | None
    winner: Side | None
    games_after: SideCounts | None
    is_final_game: bool


class PointEnding(ResponseModel):
    cause: TerminalCause
    lost: LostCounts


class PointEndings(ResponseModel):
    causes: list[PointEnding]
    excluded_points: int


class InsightLink(ResponseModel):
    view: Literal["court", "points"]
    query: dict[str, str]


class InsightEvidence(ResponseModel):
    metric_ids: list[str]
    link: InsightLink | None


class Insight(ResponseModel):
    id: str
    side: Side
    tone: Literal["strength", "issue", "practice"]
    title: str
    body: str
    support: Literal["strong", "moderate", "weak"]
    evidence: InsightEvidence


class MatchDetail(MatchSummary):
    metric_definitions: list[MetricDefinition]
    metrics: list[MetricCell] = Field(
        description="Unique by (metricId, side, condition). The side comparison uses unconditioned cells."
    )
    insights: list[Insight]
    games: list[Game]
    point_endings: PointEndings
    points: list[Point]
