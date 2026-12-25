import { metricPresentation } from "@/lib/contract/statistics-copy";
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
import { playerSubject, subjectPlayer, TEAM_SUBJECTS } from "@/lib/contract/metric-subject";
import { adoptOutcome, cellOf, CONTACT_NOT_CERTAIN, practicalOutcome, practicalZone, SERVE_ATTEMPT, shotSample, type ContactFacts, type LandingResult } from "./analytics-rules";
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

export const SHOT_METRIC_DEFINITIONS: MetricDefinition[] = (Object.entries(SHOT_METRIC_UNITS) as [ShotAnalysisMetricId, MetricDefinition["unit"]][]).map(([id, unit]) => ({
  id,
  scope: "side",
  ...metricPresentation(id),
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
function outcomeFacts(rng: Rng, row: ShotAnalysisRow, point: Point, last: boolean): Pick<ContactFacts, "immediate" | "landing"> {
  const cause = point.terminalCause;
  let immediate: ContactFacts["immediate"] = null;
  if (last && cause !== "unknown" && point.winner?.status === "confirmed" && rng.chance(0.5)) {
    immediate = { result: (SHOT_ERRORS as readonly string[]).includes(cause) ? (cause as ShotError) : "legal", route: "reviewed_terminal_cause" };
  } else if (row.netFault) {
    immediate = { result: "net_error", route: "annotated_net_stop" };
  } else if (!last) {
    immediate = { result: "legal", route: "continued_play" };
  }
  if (!row.landing) return { immediate, landing: null };
  const nominal = lineTest({ ...row.landing, call: row.landing.practicalCall });
  return {
    immediate,
    landing: {
      source: row.landing.source,
      result: lineTest(row.landing),
      nominalResult: nominal === "uncertain" ? undefined : nominal,
    },
  };
}

/**
 * The facts of a serve. The population leaves it out first, by its role, so
 * the demo draws no zone, outcome or measurement for it.
 */
function serveFacts(shot: Point["shots"][number]): ContactFacts {
  return {
    team: shot.hitter.side,
    teamMissingReason: null,
    stroke: shot.stroke,
    role: "serve",
    zone: null,
    zoneMissingReason: "contact_zone_not_generated",
    contactY: null,
    eligibility: null,
    immediate: null,
    landing: null,
    speed: null,
    height: null,
  };
}

/**
 * The cells of every side and condition, each contact taken through the
 * analytics' entry (`shotSample`). The facts keep what the analytics measured
 * even when the row cannot place the shot on the court.
 */
function cellsFor(contacts: ContactFacts[], generation: string, playerIds: readonly string[]): MetricCell[] {
  const cells: MetricCell[] = [];
  for (const subject of [...TEAM_SUBJECTS, ...playerIds.map(playerSubject)]) {
    const playerId = subjectPlayer(subject);
    const side = subject === "A" || subject === "B" ? subject : null;
    for (const condition of shotConditions()) {
      const key = shotConditionKey(condition);
      for (const metricId of Object.keys(SHOT_METRIC_UNITS) as ShotAnalysisMetricId[]) {
        const sampled = contacts.map((contact) => shotSample(metricId, contact, subject, condition));
        const practical = contacts.map((contact) => shotSample(metricId, contact, subject, condition, true));
        const base = {
          snapshotId: `${generation}:${metricId}:${subject}:${key}`,
          subjectType: playerId === null ? "team" as const : "player" as const,
          subjectId: playerId ?? subject,
          filters: { bins: { ...condition } },
          binVersion: CONTACT_ZONE_VERSION,
          candidateCount: sampled.length,
          winnerSource: null,
        };
        cells.push({ metricId, side, playerId, condition: key, ...cellOf(sampled, SHOT_METRIC_UNITS[metricId] === "ratio", base, practical) });
      }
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
    excludedByReason: { [SERVE_ATTEMPT]: serves },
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
export function buildDemoShotAnalysis(seed: number, generation: string, points: Point[], playerIds: readonly string[], source: ShotPage["source"]): DemoShotAnalysis {
  const rng = createRng(seed ^ 0x5a17_c0de);
  // Streams of their own, so the shots drawn before uncertain contacts and unresolved ends existed stay the same.
  const contactRng = createRng(seed ^ 0x0c0f_fee5);
  const endRng = createRng(seed ^ 0x3e9d_0e4d);
  const rows: ShotAnalysisRow[] = [];
  const contacts: ContactFacts[] = [];
  let serves = 0;
  for (const point of points) {
    for (const [i, shot] of point.shots.entries()) {
      if (shot.role === "serve") {
        // A serve is a contact of the match too; the population leaves it to the serve analysis.
        serves += 1;
        contacts.push(serveFacts(shot));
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
        hitter: rng.chance(UNATTRIBUTED_SHARE) ? { side: null, playerId: null, displayName: null, status: "unknown" } : shot.hitter,
        pointId: point.id,
        zone: null,
        zoneMissingReason: null,
        practicalZone: null,
        outcome: { result: null, kind: "unavailable", source: null, holdReason: "not_generated" },
        practicalOutcome: null,
        trajectory: null,
        trajectoryMissingReason: null,
      };
      Object.assign(row, zoneOf(rng, row), trajectoryOf(rng, row, side));
      const outcome = outcomeFacts(rng, row, point, i === point.shots.length - 1);
      const source = row.trajectory?.sourceKind === "observed" ? "observed" : "estimated";
      const height = row.contact?.heightM ?? null;
      const contact: ContactFacts = {
        team: row.hitter.side,
        teamMissingReason: null,
        playerId: row.hitter.playerId,
        stroke: row.stroke,
        role: row.role,
        zone: row.zone,
        zoneMissingReason: row.zoneMissingReason,
        contactY: row.contact?.y ?? null,
        eligibility: contactRng.chance(UNCERTAIN_CONTACT_SHARE) ? CONTACT_NOT_CERTAIN : null,
        ...outcome,
        speed: row.speedKmh === null ? null : { value: row.speedKmh, source },
        height: height === null ? null : { value: height, source },
      };
      row.outcome = adoptOutcome(contact);
      row.practicalZone = practicalZone(contact);
      row.practicalOutcome = practicalOutcome(contact, row.outcome);
      row.practicalPopulation = { side: row.hitter.side, playerId: row.hitter.playerId, stroke: row.stroke };
      row.practicalZoneSources = row.zone === null && row.practicalZone !== null
        ? ["nearest_bin", "unverified_estimate"] : [];
      checkOutcome(row);
      contacts.push(contact);
      if (contact.eligibility !== null && row.landing) {
        // Of a contact that is not certain the best reading makes no line call, in the point list either.
        row.landing = shot.landing = { ...row.landing, practicalCall: "unknown", practicalSources: [] };
      }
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
      generation, source,
      zoneVersion: CONTACT_ZONE_VERSION,
      shots: rows,
      total: rows.length,
      offset: 0,
      limit: rows.length,
      coverage: coverageOf(rows, serves),
    },
    definitions: SHOT_METRIC_DEFINITIONS.flatMap((def) => [def, { ...def, scope: "player" }]),
    cells: cellsFor(contacts, generation, playerIds),
  };
}
