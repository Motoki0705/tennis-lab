/**
 * Tennis Web data contract, version 0. See backend/openapi.json.
 *
 * These types describe what the backend API returns to the frontend. The
 * backend derives every value from the analytics store; the frontend never
 * recomputes a statistic. Fields that the pipeline cannot resolve stay `null`
 * or carry an explicit status instead of a placeholder value.
 *
 * Court coordinates are metres in a match-normalised frame: the net is y = 0,
 * side A always occupies y < 0 and side B y > 0, and x runs across the court
 * (positive to side A's right when facing the net). The backend applies the
 * end changes, so the frontend can draw every shot without knowing them.
 */

export const CONTRACT_VERSION = "tennis-web.v0" as const;

export type SideId = "A" | "B";

/** Where a value came from. */
export type InputPolicy = "auto" | "hybrid" | "gt" | "annotated_sequence" | "reviewed_sequence";

export type PlayerRole = "front" | "back";

export interface PlayerRef {
  id: string;
  displayName: string;
  nameIsPlaceholder: boolean;
  /** Usual doubles position. `null` when unknown. */
  role: PlayerRole | null;
}

export interface MatchSide {
  id: SideId;
  label: string;
  labelIsPlaceholder: boolean;
  players: PlayerRef[];
}

/** A known roster may exist before it can be assigned to scoring side A or B. */
export interface MatchPair {
  id: string;
  label: string;
  labelIsPlaceholder: boolean;
  side: SideId | null;
  playerIds: string[];
}

/** How certain a resolved value is. */
export type ResolutionStatus = "confirmed" | "estimated";

export type WinnerSource = "projects_json" | "inferred" | "demo";

export interface MatchResult {
  games: Record<SideId, number> | null;
  winner: SideId | null;
  status: ResolutionStatus | "unknown";
}

export interface MatchCoverage {
  pointsTotal: number;
  /** Points whose winner is known (confirmed or estimated). */
  pointsWithWinner: number;
  /** Points whose winner is confirmed. */
  pointsWithConfirmedWinner: number;
  unresolvedPointCandidates: number;
  shotsTotal: number;
  shotsWithLanding: number;
}

export interface MatchSource {
  inputPolicy: InputPolicy;
  release: string;
  manifestSha256: string | null;
  generation: string | null;
  /** Shared definition version if the stored definitions use one version. */
  definitionVersion: string | null;
  generatedAt: string;
}

export interface MatchSummary {
  id: string;
  title: string;
  playedOn: string | null;
  /** ISO 8601 date-time with offset when the match was imported into the analytics database. */
  importedAt: string;
  venue: string | null;
  sport: "soft_tennis";
  format: { kind: "doubles"; gamesToPlay: number | null };
  sides: [MatchSide, MatchSide];
  players: PlayerRef[];
  pairs: MatchPair[];
  result: MatchResult;
  coverage: MatchCoverage;
  source: MatchSource;
  /** `stale` means saved metrics need to be regenerated before requesting details. */
  metricsStatus: "current" | "stale";
  /** True for synthetic demo data that contains no real player. */
  isDemo: boolean;
}

/**
 * A statistic as the analytics store reports it.
 *
 * - `confirmed`: the store provides an exact value with complete coverage.
 * - `reference`: the store provides a value with partial coverage or an
 *   estimate derived from reference inputs.
 * - `unavailable`: the store cannot compute it; `reason` says why.
 */
export type MetricValue =
  | {
      kind: "confirmed";
      value: number;
      numerator: number | null;
      denominator: number | null;
    }
  | {
      kind: "reference";
      value: number;
      numerator: number | null;
      denominator: number;
      unresolved: number;
    }
  | { kind: "unavailable"; reason: string };

export type StrictMetricValue =
  | MetricValue
  | {
      kind: "interval";
      low: number;
      high: number;
      reference: number | null;
      denominator: number;
      unresolved: number;
    };

export type MetricUnit = "ratio" | "count" | "shots" | "kmh" | "m";

export type MetricGroup = "scoring" | "serve" | "return" | "rally";

export interface MetricDefinition {
  id: string;
  scope: "side" | "match";
  label: string;
  /** One plain-language sentence for players. */
  description: string;
  group: MetricGroup;
  unit: MetricUnit;
  /** Whether a larger value is better for the subject. `null` if neutral. */
  higherIsBetter: boolean | null;
  definitionVersion: string;
}

type JsonValue = null | boolean | number | string | JsonValue[] | { [key: string]: JsonValue };

export type PracticalSource =
  | "outcome_dependent"
  | "inferred_winner"
  | "most_likely_path"
  | "observed_landing"
  | "estimated_landing"
  | "nominal_line_call"
  | "nearest_bin"
  | "estimated_measurement";

export interface PracticalMetricEvidence {
  version: "practical.v1";
  value: number | null;
  numerator: number;
  denominator: number;
  candidateCount: number;
  unknownCount: number;
  estimatedCount: number;
  bySource: Partial<Record<PracticalSource, number>>;
  measurementSum: number | null;
}

export interface MetricEvidence {
  snapshotId: string;
  subjectType: "team" | "pair" | "player" | "point";
  subjectId: string;
  filters: Record<string, JsonValue>;
  binVersion: string | null;
  status: "complete" | "partial" | "unavailable";
  estimateKind: "exact" | "reference" | "bounds" | "unavailable";
  numerator: number;
  denominator: number;
  candidateCount: number;
  unknownCount: number;
  unknownByReason: Record<string, number>;
  excludedByReason: Record<string, number>;
  winnerSource: "projects_json" | null;
  strictValue: StrictMetricValue;
  practical: PracticalMetricEvidence | null;
}

export interface MetricCell {
  metricId: string;
  /** Required for side scope and null for match scope. */
  side: SideId | null;
  /** Stable condition key. Null for unconditioned cells. */
  condition: string | null;
  value: MetricValue;
  evidence: MetricEvidence | null;
}

export type StrokeType =
  | "serve_overhead"
  | "serve_underhand"
  | "forehand"
  | "backhand"
  | "volley_forehand"
  | "volley_backhand"
  | "volley_center"
  | "smash";

export type ShotRole = "serve" | "return" | "rally";

export type CourtEndSource = "match_sequence" | "pair_assignment" | "c16_player_observations";

export type LandingCall = "in" | "out" | "unknown";

export interface CourtPoint {
  x: number;
  y: number;
}

export type PositionPhase = "serve_contact" | "shot_contact" | "point_end";
export type PositionOutcome = "won" | "lost";
export type PositionZone = "net_to_service_line" | "service_line_to_baseline" | "behind_baseline";

export interface PositionQuery {
  phase?: PositionPhase;
  outcome?: PositionOutcome;
  side?: SideId;
  pointId?: string;
  playerId?: string;
  offset?: number;
  limit?: number;
}

export interface PositionInput {
  manifestSha256: string;
  sceneSchemaVersion: number;
  sceneSha256: string;
  sceneIndexSha256: string;
  positionVersion: "player_position.v1";
  zoneVersion: "player_position_zone.v1";
}

export interface PositionSupport {
  id: string;
  version: string;
  linksSha256: string;
  startFrame: number;
  /** Exclusive end of the evidence interval in clip frames. */
  endFrame: number;
  reason: string | null;
}

export interface PlayerPosition {
  id: string;
  phase: PositionPhase;
  pointId: string;
  shotId: string | null;
  clipId: string;
  frame: number | null;
  timeSec: number | null;
  /** Zero-based SceneResult P axis. */
  slot: number;
  localTrackId: number | null;
  playerId: string | null;
  side: SideId | null;
  winnerSide: SideId | null;
  outcome: PositionOutcome | null;
  outcomeMissingReason: string | null;
  position: CourtPoint | null;
  missingReason: string | null;
  zone: PositionZone | null;
  zoneMissingReason: string | null;
  quality: {
    observed: boolean | null;
    positionValid: boolean | null;
    rejectionCode: number | null;
    frameUncertainty: number | null;
    timingSpreadM: number | null;
    timingSpreadMissingReason: string | null;
  };
  input: PositionInput;
  inputSha256: string;
  evidence: {
    sourceEventId: string | null;
    eventStatus: string | null;
    identity: PositionSupport | null;
    pair: PositionSupport | null;
    pairKey: string | null;
    teamAssignmentIds: string[];
    sourceCourtEndOfA: -1 | 1 | null;
    winnerSource: "projects_json" | null;
    projectsSha256: string | null;
    outcomeLabelId: string | null;
    sequencePointId: string | null;
  };
}

export interface PositionPage {
  generation: string;
  coordinateSystem: "court_pair_a_negative_y";
  unavailableReason: "reviewed_sequence_required" | "positioning_requires_extraction" | null;
  positions: PlayerPosition[];
  coverage: {
    rows: number;
    withPosition: number;
    withOutcome: number;
    unassignedByReason: Record<string, number>;
    missingByReason: Record<string, number>;
    outcomeMissingByReason: Record<string, number>;
    zoneMissingByReason: Record<string, number>;
  };
  total: number;
  offset: number;
  limit: number;
}

export interface Shot {
  id: string;
  index: number;
  /** Time in the source clip identified by `clipId`. */
  timeSec: number;
  clipId: string;
  hitter: {
    side: SideId | null;
    playerId: string | null;
    status: ResolutionStatus | "unknown";
  };
  stroke: StrokeType | null;
  role: ShotRole | null;
  /** Evidence that fixes the orientation, when available. */
  courtEndSource: CourtEndSource | null;
  /** Ground projection of the contact point. */
  contact: (CourtPoint & { heightM: number | null }) | null;
  contactMissingReason: string | null;
  landing:
    | (CourtPoint & {
        source: "observed" | "estimated";
        call: LandingCall;
        practicalCall: LandingCall;
        practicalSources: PracticalSource[];
      })
    | null;
  landingMissingReason: string | null;
  /** The shot ended in the net. */
  netFault: boolean | null;
  speedKmh: number | null;
  netClearanceM: number | null;
}

export type AnalysisStroke = Exclude<StrokeType, "serve_overhead" | "serve_underhand" | "volley_center">;

export type ContactZone = "net_front" | "service_line" | "midcourt" | "baseline" | "behind_baseline";
export type ShotCondition =
  | `stroke=${AnalysisStroke}`
  | `zone=${ContactZone}`
  | `stroke=${AnalysisStroke}&zone=${ContactZone}`;

export type ShotAnalysisMetricId =
  | "shot.miss_rate"
  | "shot.net_error_rate"
  | "shot.out_long_rate"
  | "shot.out_wide_rate"
  | "shot.out_both_rate"
  | "shot.mean_speed"
  | "shot.mean_contact_height";

export type TrajectoryPoint = [t: number, x: number, y: number, z: number];

export interface ShotTrajectory {
  version: "shot_trajectory.v1";
  coordinateSystem: "court_pair_a_negative_y";
  input: {
    sceneSchemaVersion: number;
    sceneSha256: string;
    geometryVersion: string;
    observationSha256: string | null;
  };
  sourceKind: "observed" | "estimated";
  /** Each run is continuous. Time is in seconds since contact, position in metres. */
  segments: TrajectoryPoint[][];
}

export interface ShotAnalysisOutcome {
  result: "legal" | "net_error" | "out_long" | "out_wide" | "out_both" | null;
  kind: "confirmed" | "reference" | "unavailable";
  /** Analytics confirmation route. */
  source: string | null;
  /** Why the result is unknown or its confirmation is outcome-dependent. */
  holdReason: string | null;
}

export type ServeSide = "deuce" | "ad";
export type ServeType = "serve_overhead" | "serve_underhand";
export type ServeCourse = "t" | "body" | "wide";
export type ServePointOutcome = "won" | "lost";

export type ServeAnalysisMetricId = "serve.type_share" | "serve.course_share" | "serve.mean_speed";

type ServeOutcomeCondition = `serve_side=${ServeSide}&point_outcome=${ServePointOutcome}`;
export type ServeAnalysisCondition =
  | ServeOutcomeCondition
  | `${ServeOutcomeCondition}&serve_type=${ServeType}`
  | `${ServeOutcomeCondition}&serve_course=${ServeCourse}`;

export interface ServeEvidence {
  serveAttemptIds: number[];
  ballEventIds: number[];
  resultEventIds: number[];
  pointIds: number[];
  sequencePointIds: number[];
  geometryId: number | null;
  geometryVersion: string | null;
  courtProfileId: number | null;
  scoreSource: "projects_json" | null;
  scoreBefore: PointScore | null;
  projectsSha256: string | null;
  scoreLabelIds: number[];
  attemptSource: string | null;
  numberBasis: string | null;
  numberRestriction: string | null;
  resultBasis: string | null;
  outcomeGtLabelId: number | null;
  outcomeGtServeAttemptId: number | null;
  conflictingAttemptFields: string[];
  attemptHoldReasons: string[];
  scoreSide: ServeSide | null;
  contactSide: ServeSide | null;
  /** The ball X and server end in the source scene's court frame. */
  contactXM: number | null;
  serverEnd: -1 | 1 | null;
}

export interface ServeAnalysisOutcome extends Omit<ShotAnalysisOutcome, "result"> {
  result: "in" | "fault" | "let" | null;
}

export interface ServeAnalysisRow {
  id: string;
  pointId: string | null;
  shotId: string | null;
  serverTeam: SideId | null;
  pointWinnerTeam: SideId | null;
  /** The human-confirmed point result from the server's perspective. */
  pointOutcome: ServePointOutcome | null;
  pointOutcomeMissingReason: string | null;
  serveSide: ServeSide | null;
  serveSideMissingReason: string | null;
  serveNumber: 1 | 2 | null;
  serveNumberMissingReason: string | null;
  serveType: ServeType | null;
  serveTypeMissingReason: string | null;
  result: "in" | "fault" | "let" | null;
  resultMissingReason: string | null;
  outcome: ServeAnalysisOutcome;
  faultCause: string | null;
  course: ServeCourse | null;
  courseMissingReason: string | null;
  practicalCourse: ServeCourse | null;
  practicalCourseSources: PracticalSource[];
  speedKmh: number | null;
  speedMissingReason: string | null;
  landing: Shot["landing"];
  landingMissingReason: string | null;
  trajectory: ShotTrajectory | null;
  trajectoryMissingReason: string | null;
  evidence: ServeEvidence;
}

export interface ServeAnalysis {
  matchId: string;
  generation: string;
  /** `/serves` returns the whole match in one response. */
  serves: ServeAnalysisRow[];
  metrics: MetricCell[];
}

export interface ShotAnalysisRow extends Shot {
  pointId: string | null;
  zone: ContactZone | null;
  zoneMissingReason: string | null;
  practicalZone: ContactZone | null;
  outcome: ShotAnalysisOutcome;
  practicalOutcome: { result: NonNullable<ShotAnalysisOutcome["result"]>; sources: PracticalSource[] } | null;
  trajectory: ShotTrajectory | null;
  trajectoryMissingReason: string | null;
}

export interface ShotAnalysisCoverage {
  analyzedShots: number;
  byStroke: Record<AnalysisStroke, number>;
  byZone: Record<ContactZone, number>;
  zoneMissingByReason: Record<string, number>;
  unknownStroke: number;
  unknownStrokeByReason: Record<string, number>;
  volleyCenter: number;
  excludedByReason: Record<string, number>;
}

export interface ShotQuery {
  stroke?: AnalysisStroke;
  zone?: ContactZone;
  side?: SideId;
  offset?: number;
  limit?: number;
}

export interface ShotPage {
  generation: string;
  zoneVersion: "contact_zone.v1";
  shots: ShotAnalysisRow[];
  total: number;
  offset: number;
  limit: number;
  coverage: ShotAnalysisCoverage;
}

export type TerminalCause =
  | "winner"
  | "unreturned"
  | "net_error"
  | "out_long"
  | "out_wide"
  | "out_both"
  | "double_fault"
  | "other"
  | "unknown";

export interface PointScore {
  games: Record<SideId, number>;
  points: Record<SideId, number>;
}

export interface Point {
  id: string;
  index: number;
  gameIndex: number | null;
  scoreBefore: PointScore | null;
  scoreAfter: PointScore | null;
  server: { side: SideId; playerId: string | null; playerHoldReason: string | null } | null;
  winner: { side: SideId; status: ResolutionStatus; source: WinnerSource } | null;
  winnerHoldReason: string | null;
  terminalCause: TerminalCause;
  terminalCauseEvidence: {
    source: string;
    gtVersion: number | null;
    reviewKind: "ai_draft" | "human_reviewed" | "human_corrected" | null;
    confidence: "high" | "medium" | "low" | null;
  } | null;
  terminalCauseHoldReason: string | null;
  rallyLength: number | null;
  durationSec: number | null;
  media: { videoAvailable: boolean; clipId: string | null };
  shots: Shot[];
}

export interface Game {
  index: number;
  server: SideId | null;
  /** `null` when the game result is not resolved. */
  winner: SideId | null;
  /** Games won by each side after this game. */
  gamesAfter: Record<SideId, number> | null;
  /** The final game is played to seven points. */
  isFinalGame: boolean;
}

/** Practical losses by cause, with the confirmed subset and sample counts. */
export interface PointEndings {
  causes: {
    cause: TerminalCause;
    lost: Record<SideId, number | null>;
    confirmedLost: Record<SideId, number | null>;
    practical: Record<SideId, PracticalMetricEvidence>;
  }[];
  /** Materialised points without both a confirmed winner and a confirmed cause. */
  excludedPoints: number;
}

export type InsightTone = "strength" | "issue" | "practice";

export interface Insight {
  id: string;
  side: SideId;
  tone: InsightTone;
  title: string;
  body: string;
  /** How much the data supports the statement. */
  support: "strong" | "moderate" | "weak";
  evidence: {
    metricIds: string[];
    /** Deep link into the court map or point list. */
    link: { view: "court" | "points"; query: Record<string, string> } | null;
  };
}

export interface MatchDetail extends MatchSummary {
  metricDefinitions: MetricDefinition[];
  /** Unique by (metricId, side, condition). Side comparisons use condition: null. */
  metrics: MetricCell[];
  insights: Insight[];
  games: Game[];
  pointEndings: PointEndings;
  points: Point[];
}
