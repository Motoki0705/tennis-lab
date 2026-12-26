import { isDeepStrictEqual } from "node:util";
import { metricCellKey, playerSubject, subjectPlayer, type MetricSubject } from "./metric-subject";

import type {
  MatchDetail, MetricCell, MetricEvidence, MetricUnit, PracticalMetricEvidence, PracticalSource, ServeAnalysis, ServeAnalysisCondition,
  ServeAnalysisMetricId, ServeAnalysisRow, ServeCourse, ServePointOutcome, ServeSide, ServeType,
} from "./types";

export const SERVE_ANALYSIS_VERSION = "serve_analysis.v1";
export const SERVE_SIDES = ["deuce", "ad"] as const;
export const SERVE_OUTCOMES = ["won", "lost"] as const;
export const SERVE_TYPES = ["serve_overhead", "serve_underhand"] as const;
export const SERVE_COURSES = ["t", "body", "wide"] as const;
export const SERVE_METRIC_UNITS = {
  "serve.mean_speed": "kmh",
  "serve.type_share": "ratio",
  "serve.course_share": "ratio",
} as const satisfies Record<ServeAnalysisMetricId, MetricUnit>;

type Condition = { serve_side: ServeSide; point_outcome: ServePointOutcome };
export type ServeMetricSpec =
  | { id: "serve.mean_speed"; bins: Condition }
  | { id: "serve.type_share"; bins: Condition & { serve_type: ServeType } }
  | { id: "serve.course_share"; bins: Condition & { serve_course: ServeCourse } };

export function serveMetricSpecs(serveSide: ServeSide, outcome: ServePointOutcome): [ServeMetricSpec, ...ServeMetricSpec[]] {
  const bins = { serve_side: serveSide, point_outcome: outcome };
  return [
    { id: "serve.mean_speed", bins },
    ...SERVE_COURSES.map((serve_course) => ({ id: "serve.course_share" as const, bins: { ...bins, serve_course } })),
    ...SERVE_TYPES.map((serve_type) => ({ id: "serve.type_share" as const, bins: { ...bins, serve_type } })),
  ];
}

export function serveConditionKey({ serve_side, point_outcome, ...extra }: ServeMetricSpec["bins"]): ServeAnalysisCondition {
  const base = `serve_side=${serve_side}&point_outcome=${point_outcome}` as const;
  if ("serve_type" in extra) return `${base}&serve_type=${extra.serve_type}`;
  if ("serve_course" in extra) return `${base}&serve_course=${extra.serve_course}`;
  return base;
}

export type ServeMetric = { value: MetricCell["value"]; evidence: MetricEvidence & { practical: PracticalMetricEvidence } };
type ServeMetricBreakdown = { metric: ServeMetric } & (
  | { course: ServeCourse; type?: never }
  | { type: ServeType; course?: never }
);
export type ServeMetricGroup = {
  serveSide: ServeSide;
  outcome: ServePointOutcome;
  speed: ServeMetric;
  breakdown: ServeMetricBreakdown[];
};
export type ServeMetricTable = Record<MetricSubject, ServeMetricGroup[]>;

const METRIC_IDS = Object.keys(SERVE_METRIC_UNITS);
const TEAM_IDS = ["A", "B"] as const;
const RESULTS = ["in", "fault", "let"] as const;
const nonempty = (value: unknown): value is string => typeof value === "string" && value.trim().length > 0;

function checkPracticalPopulation(
  rows: ServeAnalysisRow[], subject: MetricSubject, spec: ServeMetricSpec, evidence: PracticalMetricEvidence,
) {
  const player = subjectPlayer(subject);
  let candidates = 0, denominator = 0, numerator = 0, measurement = 0, estimated = 0;
  const sources: Partial<Record<PracticalSource, number>> = {};
  for (const row of rows) {
    const population = row.practicalPopulation;
    if (!population) continue;
    candidates++;
    if (population.result === "let" || population.serveSide !== spec.bins.serve_side
      || population.pointOutcome !== spec.bins.point_outcome
      || (player === null ? population.serverTeam !== subject : population.playerId !== player)) continue;
    const used = new Set(population.resultSources);
    if (spec.id === "serve.course_share") {
      if (row.practicalCourse === null) continue;
      row.practicalCourseSources.forEach((source) => used.add(source));
      numerator += Number(row.practicalCourse === spec.bins.serve_course);
    } else {
      if (population.result === null) continue;
      if (spec.id === "serve.type_share") {
        if (population.serveType === null) continue;
        numerator += Number(population.serveType === spec.bins.serve_type);
      } else {
        if (population.speedKmh === null) continue;
        population.speedSources.forEach((source) => used.add(source));
        numerator++;
        measurement += population.speedKmh;
      }
    }
    denominator++;
    estimated += Number(used.size > 0);
    for (const source of used) sources[source] = (sources[source] ?? 0) + 1;
  }
  if (evidence.candidateCount !== candidates || evidence.denominator !== denominator || evidence.numerator !== numerator
    || evidence.estimatedCount !== estimated || !isDeepStrictEqual(evidence.bySource, sources)
    || (spec.id === "serve.mean_speed" && denominator > 0
      && Math.abs((evidence.measurementSum ?? -1) - measurement) > 1e-9 * Math.max(1, measurement))) {
    throw new Error(`Serve rows disagree with the practical ${spec.id} of ${subject} under ${serveConditionKey(spec.bins)}.`);
  }
}

/** The page splits the first-serve rate by court side: the rows must mark exactly the serves the saved cell counts. */
function checkFirstServes(rows: ServeAnalysisRow[], cells: MetricCell[]) {
  for (const { metricId, playerId, evidence } of cells) {
    const practical = evidence?.practical;
    if (metricId !== "serve.first_in_rate" || playerId === null || practical?.version !== "ledger_practical.v2") continue;
    const counted = rows.flatMap((row) => row.practicalPopulation?.firstServe ?? []).filter((serve) => serve.playerId === playerId);
    if (counted.length !== practical.denominator || counted.filter(({ result }) => result === "in").length !== practical.numerator) {
      throw new Error(`Serve rows disagree with the practical serve.first_in_rate of ${playerId}.`);
    }
  }
}

function checkFact(row: ServeAnalysisRow, field: string, value: unknown, reason: unknown, present: boolean) {
  if (value === null ? !nonempty(reason) : !present || reason !== null) {
    throw new Error(`Serve ${row.id} has an invalid ${field} or missing reason.`);
  }
}

function validOutcome(row: ServeAnalysisRow): boolean {
  const { kind, result, source, holdReason } = row.outcome;
  if (result !== row.result) return false;
  if (result === null) return kind === "unavailable" && source === null && holdReason === row.resultMissingReason;
  if (!nonempty(source)) return false;
  if (kind === "confirmed") return holdReason === null;
  return kind === "reference" && (holdReason === null || nonempty(holdReason));
}

function checkRows(analysis: ServeAnalysis, points: MatchDetail["points"]) {
  const pointIds = new Set(points.map((point) => point.id));
  const ids = new Set<string>();
  for (const row of analysis.serves) {
    if (!nonempty(row.id) || ids.has(row.id)) throw new Error(`Invalid or duplicate serve ID ${row.id}.`);
    ids.add(row.id);
    if (row.pointId !== null && !pointIds.has(row.pointId)) {
      throw new Error(`Serve ${row.id} refers to point ${row.pointId}, which the match does not list.`);
    }
    if ([row.serverTeam, row.pointWinnerTeam].some((side) => side !== null && !TEAM_IDS.includes(side))) {
      throw new Error(`Serve ${row.id} has an invalid team.`);
    }
    checkFact(row, "playerId", row.playerId, row.playerMissingReason, nonempty(row.playerId));
    checkFact(row, "serveSide", row.serveSide, row.serveSideMissingReason, SERVE_SIDES.some((side) => side === row.serveSide));
    checkFact(row, "pointOutcome", row.pointOutcome, row.pointOutcomeMissingReason, SERVE_OUTCOMES.some((outcome) => outcome === row.pointOutcome));
    if (row.pointOutcome !== null && (row.serverTeam === null || row.pointWinnerTeam === null ||
        row.pointOutcome !== (row.serverTeam === row.pointWinnerTeam ? "won" : "lost"))) {
      throw new Error(`Serve ${row.id} has an inconsistent point outcome.`);
    }
    checkFact(row, "serveNumber", row.serveNumber, row.serveNumberMissingReason, row.serveNumber === 1 || row.serveNumber === 2);
    checkFact(row, "serveType", row.serveType, row.serveTypeMissingReason, SERVE_TYPES.some((type) => type === row.serveType));
    checkFact(row, "result", row.result, row.resultMissingReason, RESULTS.some((result) => result === row.result));
    if (!validOutcome(row)) throw new Error(`Serve ${row.id} has an invalid result confirmation.`);
    checkFact(row, "course", row.course, row.courseMissingReason, SERVE_COURSES.some((course) => course === row.course));
    if ((row.practicalCourse !== null && !SERVE_COURSES.includes(row.practicalCourse)) ||
        !Array.isArray(row.practicalCourseSources) || (row.practicalCourse === null && row.practicalCourseSources.length > 0)) {
      throw new Error(`Serve ${row.id} has an invalid practical course.`);
    }
    checkFact(row, "speedKmh", row.speedKmh, row.speedMissingReason, row.speedKmh !== null && Number.isFinite(row.speedKmh) && row.speedKmh >= 0);
    checkFact(row, "landing", row.landing, row.landingMissingReason, Number.isFinite(row.landing?.x) && Number.isFinite(row.landing?.y));
    checkFact(row, "trajectory", row.trajectory, row.trajectoryMissingReason, Array.isArray(row.trajectory?.segments));
  }
}

/** Checks the unpaginated endpoint against the match detail before exposing any cells or point links. */
export function checkServeAnalysis(match: MatchDetail, analysis: ServeAnalysis): ServeMetricTable | null {
  if (analysis.matchId !== match.id || !nonempty(analysis.generation) || analysis.generation !== match.source.generation) {
    throw new Error(`Serve analysis for ${analysis.matchId} (${analysis.generation}) does not match ${match.id} (${match.source.generation}).`);
  }
  if (!Array.isArray(analysis.serves) || !Array.isArray(analysis.metrics) || "offset" in analysis || "limit" in analysis || "total" in analysis) {
    throw new Error("Expected the complete, unpaginated serve analysis.");
  }
  checkRows(analysis, match.points);
  checkFirstServes(analysis.serves, match.metrics);

  const definitions = match.metricDefinitions.filter((def) => METRIC_IDS.includes(def.id));
  const matchCells = match.metrics.filter((cell) => METRIC_IDS.includes(cell.metricId));
  if (!definitions.length && !matchCells.length && !analysis.metrics.length) return null;
  const scopes = match.players.length ? ["side", "player"] : ["side"];
  for (const [id, unit] of Object.entries(SERVE_METRIC_UNITS)) {
    const found = definitions.filter((def) => def.id === id);
    if (found.length !== scopes.length || scopes.some((scope) => !found.some((def) => def.scope === scope && def.unit === unit))) {
      throw new Error(`Invalid or missing serve metric definition ${id}.`);
    }
  }
  const saved = new Map(matchCells.map((cell) => [metricCellKey(cell), cell]));
  const cells = new Map<string, MetricCell>();
  for (const cell of analysis.metrics) {
    const key = metricCellKey(cell);
    if (cells.has(key) || !isDeepStrictEqual(cell, saved.get(key))) {
      throw new Error(`Serve metric ${key} is duplicated or differs from match detail.`);
    }
    cells.set(key, cell);
  }

  function read(subject: MetricSubject, spec: ServeMetricSpec): ServeMetric {
    const player = subjectPlayer(subject);
    const key = JSON.stringify([spec.id, player === null ? subject : null, player, serveConditionKey(spec.bins)]);
    const cell = cells.get(key);
    if (!cell) throw new Error(`Missing serve metric ${key}.`);
    const { value, evidence } = cell;
    if (evidence?.binVersion !== SERVE_ANALYSIS_VERSION || !evidence.practical ||
        evidence.subjectType !== (player === null ? "team" : "player") || evidence.subjectId !== (player ?? subject) ||
        !isDeepStrictEqual(evidence.filters.bins, spec.bins)) {
      throw new Error(`Invalid evidence for serve metric ${key}.`);
    }
    // The backend's candidate count includes every serve, even those outside this condition and lets.
    const strictCount = analysis.serves.filter((row) => row.strictCandidate !== false).length;
    if (evidence.candidateCount !== strictCount) {
      throw new Error(`Serve metric ${key} counts ${evidence.candidateCount} candidates but the API returned ${strictCount} strict rows.`);
    }
    if (evidence.practical.version === "ledger_practical.v2") {
      checkPracticalPopulation(analysis.serves, subject, spec, evidence.practical);
    }
    cells.delete(key);
    return { value, evidence: { ...evidence, practical: evidence.practical } };
  }

  const groups = (subject: MetricSubject): ServeMetricGroup[] => SERVE_SIDES.flatMap((serveSide) => SERVE_OUTCOMES.map((outcome) => {
    const [speed, ...breakdown] = serveMetricSpecs(serveSide, outcome);
    return {
      serveSide, outcome, speed: read(subject, speed),
      breakdown: breakdown.map((spec) => {
        const metric = read(subject, spec);
        if (spec.id === "serve.course_share") return { course: spec.bins.serve_course, metric };
        if (spec.id === "serve.type_share") return { type: spec.bins.serve_type, metric };
        throw new Error("An average speed cell cannot be used as a serve breakdown.");
      }),
    };
  }));
  const subjects = [...TEAM_IDS, ...match.players.map(({ id }) => playerSubject(id))];
  const table = Object.fromEntries(subjects.map((subject) => [subject, groups(subject)])) as ServeMetricTable;
  if (cells.size || saved.size !== analysis.metrics.length || saved.size !== matchCells.length) {
    throw new Error("Unexpected serve metric cells.");
  }
  return table;
}
