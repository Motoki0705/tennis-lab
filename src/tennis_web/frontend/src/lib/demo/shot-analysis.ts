/**
 * Synthetic stroke and contact-zone analysis for the demo matches. Like the
 * rest of the demo generator it plays the backend (#3590): it assigns zones and
 * trajectories to the invented shots and produces the `shot.*` metric cells in
 * the contract's shape, with their evidence. The screens only display what
 * this returns.
 *
 * The outcomes and the cells follow main's rules, copied once in
 * [analytics-rules.ts](./analytics-rules.ts). This file invents the facts those
 * rules read: the recorded result and its route, S4's landing, and the
 * measurements.
 */
import {
  ANALYSIS_STROKES,
  checkOutcome,
  CONTACT_ZONE_VERSION,
  CONTACT_ZONES,
  isAnalysisStroke,
  SHOT_ERRORS,
  SHOT_METRIC_UNITS,
  shotConditionKey,
  shotConditions,
  ZONE_RANGE,
  type ShotError,
} from "@/lib/contract/shot-analysis";
import { COURT } from "@/lib/court/geometry";
import type {
  AnalysisStroke,
  ContactZone,
  MetricCell,
  MetricDefinition,
  Point,
  ShotAnalysisCoverage,
  ShotAnalysisMetricId,
  ShotAnalysisRow,
  ShotPage,
  ShotTrajectory,
  SideId,
  TrajectoryPoint,
} from "@/lib/contract/types";
import {
  adoptOutcome,
  cellOf,
  CONTACT_NOT_CERTAIN,
  excludedSample,
  meanSample,
  population,
  rateSample,
  SHOT_RATE_ERRORS,
  type LandingResult,
  type OutcomeFacts,
  type Sample,
  type ShotRateId,
} from "./analytics-rules";
import { createRng, type Rng } from "./random";

const SAMPLE_HZ = 15;
const GRAVITY = 9.81;
/** Share of rally shots whose hitting pair stays unresolved. */
const UNATTRIBUTED_SHARE = 0.03;
/** Share of rally shots whose contact is not certain: they keep their measurements but no statistic adopts them. */
const UNCERTAIN_CONTACT_SHARE = 0.04;
/**
 * Share of rally shots whose court end stays unresolved. The API cannot turn
 * their positions into court coordinates, so they have no contact, landing or
 * path, while the analytics still adopts their speed and contact height.
 */
const UNRESOLVED_END_SHARE = 0.04;
const TEAM_END_UNRESOLVED = "team_end_unresolved";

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

/** S4's line test of a demo landing; a landing outside neither line cannot be called. */
function lineTest(landing: NonNullable<ShotAnalysisRow["landing"]>): LandingResult {
  if (landing.call === "in") return "in";
  if (landing.call === "unknown") return "uncertain";
  const wide = Math.abs(landing.x) > COURT.doublesHalfWidth;
  const long = Math.abs(landing.y) > COURT.halfLength;
  if (wide && long) return "out_both";
  if (long) return "out_long";
  if (wide) return "out_wide";
  return "uncertain";
}

/**
 * The facts behind a demo shot's outcome: a reviewed ending for some points'
 * last shots, a net stop, or a rally that went on; and S4's landing.
 */
function outcomeFacts(rng: Rng, row: ShotAnalysisRow, point: Point, last: boolean, hold: string | null): OutcomeFacts {
  const cause = point.terminalCause;
  let immediate: OutcomeFacts["immediate"] = null;
  if (last && cause !== "unknown" && point.winner?.status === "confirmed" && rng.chance(0.5)) {
    immediate = { result: (SHOT_ERRORS as readonly string[]).includes(cause) ? (cause as ShotError) : "legal", route: "reviewed_terminal_cause" };
  } else if (row.netFault) {
    immediate = { result: "net_error", route: "annotated_net_stop" };
  } else if (!last) {
    immediate = { result: "legal", route: "continued_play" };
  }
  const landing = row.landing && { source: row.landing.source, result: lineTest(row.landing) };
  return { hold, immediate, landing };
}

/** What the analytics measured for a shot, kept even when the row cannot place it on the court. */
interface Measured {
  speedKmh: number | null;
  heightM: number | null;
  estimated: boolean;
}

function cellsFor(rows: ShotAnalysisRow[], measured: Map<string, Measured>, serves: number, generation: string): MetricCell[] {
  const cells: MetricCell[] = [];
  const serveSamples = Array.from({ length: serves }, () => excludedSample("serve_attempt"));
  const measuredOf = (row: ShotAnalysisRow) => {
    const found = measured.get(row.id);
    if (!found) throw new Error(`Shot ${row.id} has no measurements.`);
    return found;
  };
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
      for (const [metricId, errors] of Object.entries(SHOT_RATE_ERRORS) as [ShotRateId, readonly string[]][]) {
        push(metricId, samples((row) => rateSample(row.outcome, errors)), true);
      }
      const mean = (pick: (m: Measured) => number | null, missing: string) => (row: ShotAnalysisRow) => {
        const m = measuredOf(row);
        return meanSample(pick(m), missing, m.estimated);
      };
      push("shot.mean_speed", samples(mean((m) => m.speedKmh, "outgoing_speed_missing")), false);
      push("shot.mean_contact_height", samples(mean((m) => m.heightM, "contact_height_missing")), false);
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
  // Streams of their own, so the shots drawn before uncertain contacts and unresolved ends existed stay the same.
  const contactRng = createRng(seed ^ 0x0c0f_fee5);
  const endRng = createRng(seed ^ 0x3e9d_0e4d);
  const rows: ShotAnalysisRow[] = [];
  const measured = new Map<string, Measured>();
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
      const facts = outcomeFacts(rng, row, point, i === point.shots.length - 1, null);
      if (contactRng.chance(UNCERTAIN_CONTACT_SHARE)) facts.hold = CONTACT_NOT_CERTAIN;
      row.outcome = adoptOutcome(facts);
      checkOutcome(row);
      measured.set(row.id, { speedKmh: row.speedKmh, heightM: row.contact?.heightM ?? null, estimated: row.trajectory?.sourceKind !== "observed" });
      if (endRng.chance(UNRESOLVED_END_SHARE)) {
        // The zone comes from the distance to the net and stays; the court positions go, in the point list too.
        Object.assign(row, {
          courtEndSource: null,
          contact: null,
          contactMissingReason: TEAM_END_UNRESOLVED,
          landing: null,
          landingMissingReason: TEAM_END_UNRESOLVED,
          trajectory: null,
          trajectoryMissingReason: TEAM_END_UNRESOLVED,
        });
        Object.assign(shot, { courtEndSource: null, contact: null, contactMissingReason: TEAM_END_UNRESOLVED, landing: null, landingMissingReason: TEAM_END_UNRESOLVED });
      }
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
    cells: cellsFor(rows, measured, serves, generation),
  };
}
