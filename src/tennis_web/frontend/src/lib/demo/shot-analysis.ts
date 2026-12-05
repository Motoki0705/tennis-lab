/**
 * Synthetic stroke and contact-zone analysis for the demo matches. Like the
 * rest of the demo generator it plays the backend (#3590): it assigns zones and
 * trajectories to the invented shots and produces the `shot.*` metric cells in
 * the contract's shape. The screens only display what this returns.
 */
import {
  ANALYSIS_STROKES,
  checkOutcome,
  CONTACT_ZONE_VERSION,
  CONTACT_ZONES,
  isAnalysisStroke,
  OUTCOME_DEPENDENT_CONFIRMATION,
  SHOT_ERRORS,
  SHOT_METRIC_UNITS,
  shotConditionKey,
  shotConditions,
  shotOutcomeGroup,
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
/** Above this share of unknown results a rate is reported as a range. */
const INTERVAL_SHARE = 0.25;
/** Share of rally shots whose hitting pair stays unresolved. */
const UNATTRIBUTED_SHARE = 0.03;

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

/** The codes behind an unavailable value, joined as the API joins them. */
function unavailable(reasons: (string | null)[]): MetricValue {
  const codes = [...new Set(reasons.filter((r): r is string => r !== null))].sort();
  return { kind: "unavailable", reason: codes.length > 0 ? codes.join(", ") : "no_resolved_observations" };
}

/**
 * A rate as the analytics store reports it. The denominator counts shots with
 * a counted result; `unresolved` holds the rest of the condition's shots and
 * the `possible` ones that might belong to it.
 */
function rate(rows: ShotAnalysisRow[], errors: readonly ShotError[], possible: number): MetricValue {
  const known = rows.filter((r) => shotOutcomeGroup(r.outcome) !== "unresolved");
  const held = rows.length - known.length + possible;
  const hits = known.filter((r) => (errors as readonly (string | null)[]).includes(r.outcome.result)).length;
  if (known.length === 0) return unavailable(rows.map((r) => r.outcome.holdReason));
  if (held === 0) return { kind: "confirmed", value: hits / known.length, numerator: hits, denominator: known.length };
  const all = known.length + held;
  if (held / all > INTERVAL_SHARE) {
    return { kind: "interval", low: hits / all, high: (hits + held) / all, reference: hits / known.length, denominator: known.length, unresolved: held };
  }
  return { kind: "reference", value: hits / known.length, numerator: hits, denominator: known.length, unresolved: held };
}

function mean(rows: ShotAnalysisRow[], pick: (row: ShotAnalysisRow) => number | null, missing: string, possible: number): MetricValue {
  const values = rows.map(pick).filter((v): v is number => v !== null);
  if (values.length === 0) return unavailable(rows.length > 0 ? [missing] : []);
  const value = values.reduce((a, b) => a + b, 0) / values.length;
  const held = rows.length - values.length + possible;
  if (held === 0) return { kind: "confirmed", value, numerator: values.length, denominator: values.length };
  return { kind: "reference", value, numerator: values.length, denominator: values.length, unresolved: held };
}

function matches(row: ShotAnalysisRow, side: SideId, { stroke, zone }: ShotConditionParts): boolean {
  if (row.hitter.side !== side) return false;
  // Stroke conditions leave out unknown strokes and centre volleys; zone conditions keep them.
  if (stroke !== undefined && row.stroke !== stroke) return false;
  if (zone !== undefined && row.zone !== zone) return false;
  return true;
}

/** A shot that might belong to the condition: its pair, or its zone under a zone condition, is unresolved. */
function mightMatch(row: ShotAnalysisRow, side: SideId, { stroke, zone }: ShotConditionParts): boolean {
  if (stroke !== undefined && row.stroke !== stroke) return false;
  const sideOpen = row.hitter.side === null;
  const zoneOpen = zone !== undefined && row.zone === null;
  if (!sideOpen && row.hitter.side !== side) return false;
  if (!zoneOpen && zone !== undefined && row.zone !== zone) return false;
  return sideOpen || zoneOpen;
}

function cellsFor(rows: ShotAnalysisRow[]): MetricCell[] {
  const cells: MetricCell[] = [];
  for (const side of ["A", "B"] as const) {
    for (const condition of shotConditions()) {
      const selected = rows.filter((row) => matches(row, side, condition));
      const possible = rows.filter((row) => mightMatch(row, side, condition)).length;
      const key = shotConditionKey(condition);
      const push = (metricId: ShotAnalysisMetricId, value: MetricValue) => cells.push({ metricId, side, condition: key, value, evidence: null });
      push("shot.miss_rate", rate(selected, SHOT_ERRORS, possible));
      push("shot.net_error_rate", rate(selected, ["net_error"], possible));
      push("shot.out_long_rate", rate(selected, ["out_long"], possible));
      push("shot.out_wide_rate", rate(selected, ["out_wide"], possible));
      push("shot.out_both_rate", rate(selected, ["out_both"], possible));
      push("shot.mean_speed", mean(selected, (row) => row.speedKmh, "speed_missing", possible));
      push("shot.mean_contact_height", mean(selected, (row) => row.contact?.heightM ?? null, "contact_height_missing", possible));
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
    cells: cellsFor(rows),
  };
}
