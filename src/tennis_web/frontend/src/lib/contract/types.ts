/**
 * Tennis Web data contract, version 0 (prototype).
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
export type InputPolicy = "auto" | "hybrid" | "gt";

export type PlayerRole = "front" | "back";

export interface PlayerRef {
  id: string;
  displayName: string;
  /** Usual doubles position. `null` when unknown. */
  role: PlayerRole | null;
}

export interface MatchSide {
  id: SideId;
  label: string;
  players: PlayerRef[];
}

/** How certain a resolved value is. */
export type ResolutionStatus = "confirmed" | "estimated";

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
  shotsTotal: number;
  shotsWithLanding: number;
}

export interface MatchSource {
  inputPolicy: InputPolicy;
  release: string;
  definitionVersion: string;
  generatedAt: string;
}

export interface MatchSummary {
  id: string;
  title: string;
  playedOn: string;
  venue: string;
  sport: "soft_tennis";
  format: { kind: "doubles"; gamesToPlay: number };
  sides: [MatchSide, MatchSide];
  result: MatchResult;
  coverage: MatchCoverage;
  source: MatchSource;
  /** True for synthetic demo data that contains no real player. */
  isDemo: boolean;
}

/**
 * A statistic as the analytics store reports it.
 *
 * - `confirmed`: every case in the population is resolved.
 * - `reference`: computed from resolved cases only, while some cases remain
 *   unresolved. Show it as a guide, not as a fact.
 * - `interval`: the value lies between `low` and `high` once the unresolved
 *   cases are allowed to take any consistent outcome.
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
  | {
      kind: "interval";
      low: number;
      high: number;
      reference: number | null;
      denominator: number;
      unresolved: number;
    }
  | { kind: "unavailable"; reason: string };

export type MetricUnit = "ratio" | "count" | "shots" | "kmh" | "m";

export type MetricGroup = "scoring" | "serve" | "return" | "rally";

export interface MetricDefinition {
  id: string;
  label: string;
  /** One plain-language sentence for players. */
  description: string;
  group: MetricGroup;
  unit: MetricUnit;
  /** Whether a larger value is better for the subject. `null` if neutral. */
  higherIsBetter: boolean | null;
}

export interface MetricCell {
  metricId: string;
  side: SideId;
  value: MetricValue;
}

export type StrokeType =
  | "serve_overhead"
  | "serve_underhand"
  | "forehand"
  | "backhand"
  | "volley_forehand"
  | "volley_backhand"
  | "smash";

export type ShotRole = "serve" | "return" | "rally";

export type LandingCall = "in" | "out" | "unknown";

export interface CourtPoint {
  x: number;
  y: number;
}

export interface Shot {
  id: string;
  index: number;
  timeSec: number;
  hitter: {
    side: SideId | null;
    playerId: string | null;
    status: ResolutionStatus | "unknown";
  };
  stroke: StrokeType | null;
  role: ShotRole;
  /** Ground projection of the contact point. */
  contact: (CourtPoint & { heightM: number | null }) | null;
  landing:
    | (CourtPoint & {
        source: "observed" | "estimated";
        call: LandingCall;
      })
    | null;
  /** The shot ended in the net. */
  netFault: boolean;
  speedKmh: number | null;
  netClearanceM: number | null;
}

export type TerminalCause =
  | "winner"
  | "unreturned"
  | "net_error"
  | "out_long"
  | "out_wide"
  | "double_fault"
  | "unknown";

export interface PointScore {
  games: Record<SideId, number>;
  points: Record<SideId, number>;
}

export interface Point {
  id: string;
  index: number;
  gameIndex: number;
  scoreBefore: PointScore | null;
  server: { side: SideId; playerId: string | null } | null;
  winner: { side: SideId; status: ResolutionStatus } | null;
  terminalCause: TerminalCause;
  rallyLength: number | null;
  durationSec: number;
  media: { videoAvailable: boolean; clipId: string };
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

/** Points each side lost, by cause. Counted by the backend, not the frontend. */
export interface PointEndings {
  causes: { cause: TerminalCause; lost: Record<SideId, number> }[];
  /** Points left out because the winner is not confirmed or the cause is unknown. */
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
  metrics: MetricCell[];
  insights: Insight[];
  games: Game[];
  pointEndings: PointEndings;
  points: Point[];
}
