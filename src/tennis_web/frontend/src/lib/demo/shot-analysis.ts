/**
 * Synthetic stroke and contact-zone analysis for the demo matches. Like the
 * rest of the demo generator it plays the backend (#3590): it assigns zones and
 * trajectories to the invented shots and produces the `shot.*` metric cells in
 * the contract's shape, with their evidence. The screens only display what
 * this returns.
 *
 * The cells follow the analytics' own rules: each shot becomes a sample
 * (counted, unknown or excluded) as `statistics._shot_population` and the miss
 * samples decide, the counts become a snapshot as `statistics._cell` does, and
 * the snapshot becomes a value as `backend.snapshots.metric_value` maps it.
 */
import {
  ANALYSIS_STROKES,
  checkOutcome,
  CONTACT_ZONE_VERSION,
  CONTACT_ZONES,
  isAnalysisStroke,
  OUTCOME_DEPENDENT_CONFIRMATION,
  OUTCOME_DEPENDENT_EXCLUSIONS,
  SHOT_ERRORS,
  SHOT_METRIC_UNITS,
  shotConditionKey,
  shotConditions,
  ZONE_RANGE,
  type ShotConditionParts,
  type ShotError,
} from "@/lib/contract/shot-analysis";
import { COURT } from "@/lib/court/geometry";
import type {
  AnalysisStroke,
  ContactZone,
  MetricCell,
  MetricDefinition,
  MetricEvidence,
  MetricValue,
  Point,
  ShotAnalysisCoverage,
  ShotAnalysisMetricId,
  ShotAnalysisOutcome,
  ShotAnalysisRow,
  ShotPage,
  ShotTrajectory,
  SideId,
  TrajectoryPoint,
} from "@/lib/contract/types";
import { createRng, type Rng } from "./random";

const SAMPLE_HZ = 15;
const GRAVITY = 9.81;
/** Share of rally shots whose hitting pair stays unresolved. */
const UNATTRIBUTED_SHARE = 0.03;
/** Share of rally shots whose contact is not certain: they keep their measurements but no statistic adopts them. */
const UNCERTAIN_CONTACT_SHARE = 0.04;
const CONTACT_NOT_CERTAIN = "contact_not_certain";

const LABELS: Record<ShotAnalysisMetricId, [string, string]> = {
  "shot.miss_rate": ["ミス率", "結果がわかった打球のうち、ネットかアウトになった割合。"],
  "shot.net_error_rate": ["ネットミス率", "結果がわかった打球のうち、ネットにかかった割合。"],
  "shot.out_long_rate": ["バックアウト率", "結果がわかった打球のうち、ベースラインを越えた割合。"],
  "shot.out_wide_rate": ["サイドアウト率", "結果がわかった打球のうち、サイドラインの外に出た割合。"],
  "shot.out_both_rate": ["バック・サイドアウト率", "結果がわかった打球のうち、ベースラインとサイドラインの両方を越えた割合。"],
  "shot.mean_speed": ["平均球速", "速さを測れた打球の平均。"],
  "shot.mean_contact_height": ["平均打点高", "打点の高さを測れた打球の平均。"],
};

export const SHOT_METRIC_DEFINITIONS: MetricDefinition[] = (Object.entries(SHOT_METRIC_UNITS) as [ShotAnalysisMetricId, MetricDefinition["unit"]][]).map(([id, unit]) => ({
  id,
  scope: "side",
  label: LABELS[id][0],
  description: LABELS[id][1],
  group: "rally",
  unit,
  higherIsBetter: null,
  definitionVersion: "demo.v0",
}));

/** Contact zone of a demo contact; the contract's boundary rule holds shots near an edge. */
function zoneOf(rng: Rng, row: ShotAnalysisRow): Pick<ShotAnalysisRow, "zone" | "zoneMissingReason"> {
  if (!row.contact) return { zone: null, zoneMissingReason: "contact_coordinates_missing" };
  const yAbs = Math.abs(row.contact.y);
  const nearEdge = CONTACT_ZONES.some((z) => Math.abs(ZONE_RANGE[z].from - yAbs) < 0.12);
  if (nearEdge && yAbs > 0.12) return { zone: null, zoneMissingReason: "contact_zone_boundary_spanned" };
  if (rng.chance(0.03)) return { zone: null, zoneMissingReason: "contact_zone_window_incomplete" };
  const zone = CONTACT_ZONES.find((z) => ZONE_RANGE[z].from <= yAbs && yAbs < ZONE_RANGE[z].to);
  if (!zone) throw new Error(`no zone for |y| = ${yAbs}`);
  return { zone, zoneMissingReason: null };
}

/** A ballistic path from the contact to `end`, sampled at about 15 Hz. */
function flight(
  start: { x: number; y: number; z: number },
  end: { x: number; y: number; z: number },
  speedKmh: number,
): TrajectoryPoint[] {
  const distance = Math.hypot(end.x - start.x, end.y - start.y);
  const duration = Math.max(distance / ((speedKmh / 3.6) * 0.82), 0.25);
  const vz = (end.z - start.z + 0.5 * GRAVITY * duration * duration) / duration;
  const steps = Math.max(2, Math.round(duration * SAMPLE_HZ));
  const points: TrajectoryPoint[] = [];
  for (let i = 0; i <= steps; i += 1) {
    const t = (duration * i) / steps;
    const f = i / steps;
    points.push([
      Number(t.toFixed(3)),
      Number((start.x + (end.x - start.x) * f).toFixed(3)),
      Number((start.y + (end.y - start.y) * f).toFixed(3)),
      Number(Math.max(start.z + vz * t - 0.5 * GRAVITY * t * t, 0).toFixed(3)),
    ]);
  }
  return points;
}

function trajectoryOf(rng: Rng, row: ShotAnalysisRow, side: SideId): Pick<ShotAnalysisRow, "trajectory" | "trajectoryMissingReason"> {
  if (!row.contact) return { trajectory: null, trajectoryMissingReason: "contact_coordinates_missing" };
  if (rng.chance(0.06)) return { trajectory: null, trajectoryMissingReason: "trajectory_not_generated" };
  const start = { x: row.contact.x, y: row.contact.y, z: row.contact.heightM ?? 1.0 };
  const speed = row.speedKmh ?? rng.range(60, 100);
  const towards = side === "A" ? 1 : -1;
  let points: TrajectoryPoint[];
  let estimated = row.landing?.source === "estimated";
  if (row.netFault) {
    points = flight(start, { x: start.x * 0.7 + rng.range(-1, 1), y: 0, z: rng.range(0.3, 0.9) }, speed);
  } else if (row.landing) {
    points = flight(start, { x: row.landing.x, y: row.landing.y, z: 0 }, speed);
  } else {
    // The landing was not seen: keep only the tracked part of the flight.
    if (rng.chance(0.5)) return { trajectory: null, trajectoryMissingReason: "ball_track_missing" };
    const target = { x: rng.range(-4, 4), y: towards * rng.range(6, 11), z: 0 };
    const full = flight(start, target, speed);
    points = full.slice(0, Math.max(3, Math.round(full.length * 0.6)));
    estimated = true;
  }
  // Some tracks lose the ball for a moment; the runs are never joined across the gap.
  const segments =
    points.length > 8 && rng.chance(0.12)
      ? [points.slice(0, Math.floor(points.length * 0.4)), points.slice(Math.floor(points.length * 0.4) + 2)]
      : [points];
  const trajectory: ShotTrajectory = {
    version: "shot_trajectory.v1",
    coordinateSystem: "court_pair_a_negative_y",
    input: { sceneSchemaVersion: 0, sceneSha256: "demo", geometryVersion: "demo.v0", observationSha256: null },
    sourceKind: estimated ? "estimated" : "observed",
    segments,
  };
  return { trajectory, trajectoryMissingReason: null };
}

type Result = NonNullable<ShotAnalysisOutcome["result"]>;

/** The line call of an observed landing, as the geometry would make it; null when it does not decide. */
function lineCall(row: ShotAnalysisRow): Result | null {
  if (!row.landing || row.landing.call === "unknown") return null;
  if (row.landing.call === "in") return "legal";
  const wide = Math.abs(row.landing.x) > COURT.doublesHalfWidth;
  const long = Math.abs(row.landing.y) > COURT.halfLength;
  if (wide && long) return "out_both";
  if (long) return "out_long";
  if (wide) return "out_wide";
  return null;
}

/**
 * The adopted outcome of a demo shot, by the backend's precedence: a reviewed
 * ending first, then the line call of the landing, then evidence that can only
 * confirm one result, which the miss rates hold as unresolved.
 */
function outcomeOf(rng: Rng, row: ShotAnalysisRow, point: Point, last: boolean): ShotAnalysisOutcome {
  const cause = point.terminalCause;
  if (last && cause !== "unknown" && point.winner?.status === "confirmed" && rng.chance(0.5)) {
    const result: Result = (SHOT_ERRORS as readonly string[]).includes(cause) ? (cause as ShotError) : "legal";
    return { result, kind: "confirmed", source: "reviewed_terminal_cause", holdReason: null };
  }
  const call = lineCall(row);
  if (call !== null) return { result: call, kind: "reference", source: "geometry_line_call_candidate", holdReason: null };
  if (row.netFault) return { result: "net_error", kind: "reference", source: "annotated_net_stop", holdReason: OUTCOME_DEPENDENT_CONFIRMATION };
  if (!last) return { result: "legal", kind: "reference", source: "continued_play", holdReason: OUTCOME_DEPENDENT_CONFIRMATION };
  const holdReason = row.landing ? "geometry_line_call_uncertain" : "geometry_landing_outcome_dependent_missing";
  return { result: null, kind: "unavailable", source: null, holdReason };
}

/** One shot as a statistic sees it: counted (with its error or measurement), unknown, or outside the population. */
type Sample =
  | { kind: "counted"; hit: boolean; measurement: number | null; reference: boolean }
  | { kind: "unknown"; reason: string }
  | { kind: "excluded"; reason: string };

const unknown = (reason: string): Sample => ({ kind: "unknown", reason });
const excluded = (reason: string): Sample => ({ kind: "excluded", reason });

/**
 * Whether a shot belongs to a side and condition, in the order the analytics
 * checks it: other strokes, bins and pairs are outside; a shot that might
 * belong (its contact is not certain, or its zone or pair is unresolved) is
 * unknown. Returns null for a shot that belongs.
 */
function population(row: ShotAnalysisRow, side: SideId, { stroke, zone }: ShotConditionParts): Sample | null {
  if (stroke !== undefined && !isAnalysisStroke(row.stroke)) return excluded(row.stroke === "volley_center" ? "volley_center" : "shot_subtype_unknown");
  if ((stroke !== undefined && row.stroke !== stroke) || (zone !== undefined && row.zone !== null && row.zone !== zone)) return excluded("other_bin");
  if (row.hitter.side !== null && row.hitter.side !== side) return excluded("other_shot_subject");
  if (row.outcome.holdReason === CONTACT_NOT_CERTAIN) return unknown(CONTACT_NOT_CERTAIN);
  if (zone !== undefined && row.zone === null) return unknown(row.zoneMissingReason ?? "contact_zone_missing");
  if (row.hitter.side === null) return unknown("shot_team_unknown");
  return null;
}

/** A miss sample: a result confirmed only by an outcome-dependent route, or a landing that hides it, is excluded. */
function rateSample(row: ShotAnalysisRow, errors: readonly ShotError[]): Sample {
  const { result, kind, holdReason } = row.outcome;
  if (holdReason !== null) return OUTCOME_DEPENDENT_EXCLUSIONS.has(holdReason) ? excluded(holdReason) : unknown(holdReason);
  if (result === null) throw new Error(`Shot ${row.id} has neither a result nor a hold reason.`);
  return { kind: "counted", hit: (errors as readonly string[]).includes(result), measurement: null, reference: kind !== "confirmed" };
}

/** A mean sample; a measurement from an estimated path makes the mean a reference. */
function meanSample(value: number | null, missing: string, estimated: boolean): Sample {
  return value === null ? unknown(missing) : { kind: "counted", hit: true, measurement: value, reference: estimated };
}

function tally(samples: Sample[], kind: "unknown" | "excluded"): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const sample of samples) if (sample.kind === kind) counts[sample.reason] = (counts[sample.reason] ?? 0) + 1;
  return Object.fromEntries(Object.entries(counts).sort(([a], [b]) => a.localeCompare(b)));
}

/**
 * The snapshot of one cell and the value the API makes of it. A rate with an
 * outcome-dependent exclusion is a range even when nothing was counted;
 * otherwise any counted reference makes a reference value, and only an exact,
 * complete count with nothing unresolved is confirmed.
 */
function cellOf(samples: Sample[], rate: boolean, base: Omit<MetricEvidence, "status" | "estimateKind" | "numerator" | "denominator" | "unknownCount" | "unknownByReason" | "excludedByReason">): { value: MetricValue; evidence: MetricEvidence } {
  const counted = samples.flatMap((s) => (s.kind === "counted" ? [s] : []));
  const unknownByReason = tally(samples, "unknown");
  const excludedByReason = tally(samples, "excluded");
  const unknownCount = Object.values(unknownByReason).reduce((a, b) => a + b, 0);
  const dependent = Object.entries(excludedByReason).reduce((a, [reason, n]) => a + (OUTCOME_DEPENDENT_EXCLUSIONS.has(reason) ? n : 0), 0);
  const d = counted.length;
  const n = counted.filter((s) => s.hit).length;
  const status = d === 0 ? "unavailable" : unknownCount > 0 ? "partial" : "complete";
  const unresolved = unknownCount + dependent;
  let value: MetricValue;
  let estimateKind: MetricEvidence["estimateKind"];
  if (rate && dependent > 0) {
    estimateKind = "bounds";
    value = { kind: "interval", low: n / (d + dependent), high: (n + dependent) / (d + dependent), reference: null, denominator: d, unresolved };
  } else if (d > 0) {
    estimateKind = counted.some((s) => s.reference) ? "reference" : "exact";
    const v = rate ? n / d : counted.reduce((a, s) => a + (s.measurement ?? 0), 0) / d;
    value =
      estimateKind === "exact" && status === "complete" && unresolved === 0
        ? { kind: "confirmed", value: v, numerator: n, denominator: d }
        : { kind: "reference", value: v, numerator: n, denominator: d, unresolved };
  } else {
    estimateKind = "unavailable";
    const reasons = [...new Set([...Object.keys(unknownByReason), ...Object.keys(excludedByReason)])].sort();
    value = { kind: "unavailable", reason: reasons.length > 0 ? reasons.join(", ") : "no_resolved_observations" };
  }
  return { value, evidence: { ...base, status, estimateKind, numerator: n, denominator: d, unknownCount, unknownByReason, excludedByReason } };
}

const RATE_ERRORS: [ShotAnalysisMetricId, readonly ShotError[]][] = [
  ["shot.miss_rate", SHOT_ERRORS],
  ["shot.net_error_rate", ["net_error"]],
  ["shot.out_long_rate", ["out_long"]],
  ["shot.out_wide_rate", ["out_wide"]],
  ["shot.out_both_rate", ["out_both"]],
];

function cellsFor(rows: ShotAnalysisRow[], serves: number, generation: string): MetricCell[] {
  const cells: MetricCell[] = [];
  const serveSamples = Array.from({ length: serves }, () => excluded("serve_attempt"));
  for (const side of ["A", "B"] as const) {
    for (const condition of shotConditions()) {
      const key = shotConditionKey(condition);
      const held = rows.map((row) => population(row, side, condition));
      const samples = (pick: (row: ShotAnalysisRow) => Sample) => [...serveSamples, ...rows.map((row, i) => held[i] ?? pick(row))];
      const push = (metricId: ShotAnalysisMetricId, sampled: Sample[], rate: boolean) => {
        const base = {
          snapshotId: `${generation}:${metricId}:${side}:${key}`,
          subjectType: "team" as const,
          subjectId: `${generation}-${side}`,
          filters: { bins: { ...condition } },
          binVersion: CONTACT_ZONE_VERSION,
          candidateCount: sampled.length,
          winnerSource: null,
        };
        cells.push({ metricId, side, condition: key, ...cellOf(sampled, rate, base) });
      };
      for (const [metricId, errors] of RATE_ERRORS) push(metricId, samples((row) => rateSample(row, errors)), true);
      const estimated = (row: ShotAnalysisRow) => row.trajectory?.sourceKind !== "observed";
      push("shot.mean_speed", samples((row) => meanSample(row.speedKmh, "outgoing_speed_missing", estimated(row))), false);
      push("shot.mean_contact_height", samples((row) => meanSample(row.contact?.heightM ?? null, "contact_height_missing", estimated(row))), false);
    }
  }
  return cells;
}

function coverageOf(rows: ShotAnalysisRow[], serves: number): ShotAnalysisCoverage {
  const count = <T extends string>(keys: readonly T[], pick: (row: ShotAnalysisRow) => string | null) =>
    Object.fromEntries(keys.map((k) => [k, rows.filter((r) => pick(r) === k).length])) as Record<T, number>;
  const zoneMissing: Record<string, number> = {};
  for (const row of rows) if (row.zoneMissingReason) zoneMissing[row.zoneMissingReason] = (zoneMissing[row.zoneMissingReason] ?? 0) + 1;
  const unknownStroke = rows.filter((r) => r.stroke === null).length;
  return {
    analyzedShots: rows.length,
    byStroke: count<AnalysisStroke>(ANALYSIS_STROKES, (r) => r.stroke),
    byZone: count<ContactZone>(CONTACT_ZONES, (r) => r.zone),
    zoneMissingByReason: zoneMissing,
    unknownStroke,
    unknownStrokeByReason: unknownStroke > 0 ? { shot_subtype_unknown: unknownStroke } : {},
    volleyCenter: rows.filter((r) => r.stroke === "volley_center").length,
    excludedByReason: { serve_attempt: serves },
  };
}

export interface DemoShotAnalysis {
  page: ShotPage;
  definitions: MetricDefinition[];
  cells: MetricCell[];
}

/**
 * Builds the shot analysis of one demo match. It also leaves some strokes
 * unknown or as centre volleys in `points`, as the real classifier does, so the
 * point list and the analysis agree on every shot.
 */
export function buildDemoShotAnalysis(seed: number, generation: string, points: Point[]): DemoShotAnalysis {
  const rng = createRng(seed ^ 0x5a17_c0de);
  // A stream of its own, so the shots drawn before uncertain contacts existed stay the same.
  const contactRng = createRng(seed ^ 0x0c0f_fee5);
  const rows: ShotAnalysisRow[] = [];
  let serves = 0;
  for (const point of points) {
    for (const [i, shot] of point.shots.entries()) {
      if (shot.role === "serve") {
        serves += 1;
        continue;
      }
      const r = rng.next();
      if (r < 0.07) shot.stroke = null;
      else if (r < 0.12 && (shot.stroke === "volley_forehand" || shot.stroke === "volley_backhand")) shot.stroke = "volley_center";
      const side = shot.hitter.side;
      if (side === null) throw new Error("demo shots always have a hitting side");
      const row: ShotAnalysisRow = {
        ...shot,
        // The analysis attributes each shot on its own; a few stay unresolved and count for neither pair.
        hitter: rng.chance(UNATTRIBUTED_SHARE) ? { side: null, playerId: null, status: "unknown" } : shot.hitter,
        pointId: point.id,
        zone: null,
        zoneMissingReason: null,
        outcome: { result: null, kind: "unavailable", source: null, holdReason: "not_generated" },
        trajectory: null,
        trajectoryMissingReason: null,
      };
      Object.assign(row, zoneOf(rng, row), trajectoryOf(rng, row, side));
      row.outcome = outcomeOf(rng, row, point, i === point.shots.length - 1);
      if (contactRng.chance(UNCERTAIN_CONTACT_SHARE)) {
        row.outcome = { result: null, kind: "unavailable", source: null, holdReason: CONTACT_NOT_CERTAIN };
      }
      checkOutcome(row);
      if (shot.stroke !== null && shot.stroke !== "volley_center" && !isAnalysisStroke(shot.stroke)) {
        throw new Error(`unexpected rally stroke ${shot.stroke}`);
      }
      rows.push(row);
    }
  }
  return {
    page: {
      generation,
      zoneVersion: CONTACT_ZONE_VERSION,
      shots: rows,
      total: rows.length,
      offset: 0,
      limit: rows.length,
      coverage: coverageOf(rows, serves),
    },
    definitions: SHOT_METRIC_DEFINITIONS,
    cells: cellsFor(rows, serves, generation),
  };
}
