/**
 * Hitter posture at shot contacts (`/v0/matches/{id}/shot-poses`, shot_pose.v1).
 *
 * Pages are loaded whole and checked against the match generation. The
 * whole-match coverage and group summaries the API sends are recomputed from
 * the rows with the analytics rules (`shot_pose_groups`) and must agree, so a
 * demo page and an API page follow one contract.
 */
import type { PointLink } from "@/lib/viz3d/point-link";
import type { PoseSequence } from "@/lib/viz3d/skeleton";

import type { components } from "./openapi.generated";
import type { MatchDetail, StrokeType } from "./types";

type Schemas = components["schemas"];
export type ShotPosePage = Schemas["ShotPosePage"];
export type ShotPoseRow = Schemas["ShotPoseRow"];
export type ShotPoseGroup = Schemas["ShotPoseGroup"];
export type ShotPoseCoverage = Schemas["ShotPoseCoverage"];
export type ShotPoseDefinition = Schemas["ShotPoseDefinition"];
export type ShotPoseDetail = Schemas["ShotPoseDetail"];
export type ShotPoseSequence = Schemas["ShotPoseSequence"];
export type ShotPoseFeatureValue = Schemas["ShotPoseFeatureValue"];
export type ShotPoseFeatureSummary = Schemas["ShotPoseFeatureSummary"];
export type ContactForm = Schemas["ContactForm"];
export type ShotPoseOutcome = ShotPoseRow["outcome"]["group"];
export type ShotPoseMissKind = NonNullable<ShotPoseRow["outcome"]["missKind"]>;
export type ShotPoseUnavailableReason = NonNullable<ShotPosePage["unavailableReason"]>;

export const SHOT_POSE_VERSION = "shot_pose.v1";
export const CONTACT_FORM_VERSION = "contact_form.v1";
export const SHOT_POSE_PAGE_SIZE = 500;
export const SHOT_POSE_COORDINATES = "court_pair_a_negative_y";
export const SHOT_POSE_FEATURES = ["trunkLean", "kneeFlexion"] as const;
export type ShotPoseFeature = (typeof SHOT_POSE_FEATURES)[number];
export const SHOT_POSE_OUTCOMES = ["success", "miss", "held"] as const satisfies readonly ShotPoseOutcome[];
export const SHOT_POSE_MISS_KINDS = [
  "net_error", "out_long", "out_wide", "out_both", "serve_fault",
] as const satisfies readonly ShotPoseMissKind[];
/** The strokes the form comparison is made for, in display order. */
export const SHOT_POSE_FORM_STROKES = [
  "forehand", "backhand", "volley_forehand", "volley_backhand", "smash",
] as const satisfies readonly StrokeType[];
const STROKES: readonly StrokeType[] = [
  "forehand", "backhand", "volley_forehand", "volley_backhand", "smash", "volley_center", "serve_overhead", "serve_underhand",
];
const SUCCESS_BASES = ["continued_play", "reviewed_unreturned", "reviewed_serve_in"];
const MISS_BASES = ["reviewed_terminal_error", "reviewed_serve_fault"];
const UNAVAILABLE: readonly (ShotPoseUnavailableReason | null)[] = [null, "reviewed_sequence_required", "shot_pose_requires_extraction"];

export interface ShotPoseAnalysis {
  generation: string;
  definition: ShotPoseDefinition;
  rows: ShotPoseRow[];
  coverage: ShotPoseCoverage;
  /** Whole-match summaries per player, stroke and outcome; misses also per miss kind. */
  groups: ShotPoseGroup[];
  unavailableReason: ShotPoseUnavailableReason | null;
}

export class ShotPoseGenerationMismatch extends Error {
  name = "ShotPoseGenerationMismatch";
}

function tally(reasons: readonly (string | null)[]): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const reason of reasons) if (reason !== null) counts[reason] = (counts[reason] ?? 0) + 1;
  return counts;
}

/** The whole-match coverage of `shot_pose_coverage`. */
export function shotPoseCoverage(rows: readonly ShotPoseRow[]): ShotPoseCoverage {
  const feature = (name: ShotPoseFeature) => ({
    withValue: rows.filter((row) => row[name].valueDeg !== null).length,
    missingByReason: tally(rows.filter((row) => row[name].valueDeg === null).map((row) => row[name].missingReason)),
  });
  return {
    shots: rows.length,
    byOutcome: tally(rows.map((row) => row.outcome.group)),
    outcomeHeldByReason: tally(rows.filter((row) => row.outcome.group === "held").map((row) => row.outcome.heldReason)),
    poseMissingByReason: tally(rows.map((row) => row.poseMissingReason)),
    trunkLean: feature("trunkLean"),
    kneeFlexion: feature("kneeFlexion"),
  };
}

/** NumPy's default ("linear") percentile, including its interpolation from the nearer end. */
export function percentile(sorted: readonly number[], q: number): number {
  const index = (sorted.length - 1) * (q / 100);
  const lower = Math.floor(index);
  const upper = Math.min(lower + 1, sorted.length - 1);
  const t = index - lower;
  const a = sorted[lower];
  const span = sorted[upper] - a;
  return t >= 0.5 ? sorted[upper] - span * (1 - t) : a + span * t;
}

function median(sorted: readonly number[]): number {
  const middle = sorted.length >> 1;
  return sorted.length % 2 === 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function featureSummary(rows: readonly ShotPoseRow[], name: ShotPoseFeature, definition: ShotPoseDefinition): ShotPoseFeatureSummary {
  const measured = rows.filter((row) => row[name].valueDeg !== null);
  const values = measured.map((row) => row[name].valueDeg as number);
  const sorted = [...values].sort((a, b) => a - b);
  const points = new Set(measured.map((row) => row.pointId)).size;
  const hold = measured.length < definition.minDistributionShots ? "fewer_than_min_shots"
    : points < definition.minDistributionPoints ? "fewer_than_min_points" : null;
  let example: ShotPoseRow | null = null;
  if (measured.length > 0) {
    const center = median(sorted);
    // Rows arrive in shot order, so the first nearest drawable shot is the lowest ID, as in analytics.
    for (const row of measured) {
      if (row.poseMissingReason !== null) continue;
      if (example === null || Math.abs((row[name].valueDeg as number) - center) < Math.abs((example[name].valueDeg as number) - center)) {
        example = row;
      }
    }
  }
  return {
    count: measured.length,
    pointCount: points,
    distribution: hold === null ? { q1: percentile(sorted, 25), median: percentile(sorted, 50), q3: percentile(sorted, 75) } : null,
    distributionHoldReason: hold,
    missingByReason: tally(rows.filter((row) => row[name].valueDeg === null).map((row) => row[name].missingReason)),
    exampleShotId: example?.shotId ?? null,
  };
}

const compareText = (a: string, b: string) => (a < b ? -1 : a > b ? 1 : 0);

/** The group summaries of `shot_pose_groups`: held outcomes and rows without a player or stroke form no group. */
export function shotPoseGroups(rows: readonly ShotPoseRow[], definition: ShotPoseDefinition): ShotPoseGroup[] {
  const groups = new Map<string, { player: string; stroke: StrokeType; outcome: "success" | "miss"; kind: ShotPoseMissKind | null; rows: ShotPoseRow[] }>();
  const add = (row: ShotPoseRow, outcome: "success" | "miss", kind: ShotPoseMissKind | null) => {
    const player = row.playerId as string;
    const stroke = row.stroke as StrokeType;
    const key = JSON.stringify([player, stroke, outcome, kind]);
    const group = groups.get(key) ?? { player, stroke, outcome, kind, rows: [] };
    group.rows.push(row);
    groups.set(key, group);
  };
  for (const row of rows) {
    const outcome = row.outcome.group;
    if (row.playerId === null || row.stroke === null || outcome === "held") continue;
    add(row, outcome, null);
    if (outcome === "miss") add(row, "miss", row.outcome.missKind);
  }
  const kindOrder = (kind: ShotPoseMissKind | null) => (kind === null ? -1 : SHOT_POSE_MISS_KINDS.indexOf(kind));
  return [...groups.values()]
    .sort((a, b) => compareText(a.player, b.player) || compareText(a.stroke, b.stroke)
      || SHOT_POSE_OUTCOMES.indexOf(a.outcome) - SHOT_POSE_OUTCOMES.indexOf(b.outcome) || kindOrder(a.kind) - kindOrder(b.kind))
    .map((group) => ({
      playerId: group.player,
      stroke: group.stroke,
      outcome: group.outcome,
      missKind: group.kind,
      shotCount: group.rows.length,
      pointCount: new Set(group.rows.map((row) => row.pointId)).size,
      trunkLean: featureSummary(group.rows, "trunkLean", definition),
      kneeFlexion: featureSummary(group.rows, "kneeFlexion", definition),
    }));
}

function sameNumber(a: unknown, b: number): boolean {
  return typeof a === "number" && Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(b));
}

function sameValue(actual: unknown, expected: unknown): boolean {
  if (typeof expected === "number") return sameNumber(actual, expected);
  if (expected === null || typeof expected !== "object") return actual === expected;
  if (actual === null || typeof actual !== "object" || Array.isArray(actual) !== Array.isArray(expected)) return false;
  const a = actual as Record<string, unknown>;
  const e = expected as Record<string, unknown>;
  return Object.keys(a).length === Object.keys(e).length
    && Object.keys(e).every((key) => Object.hasOwn(a, key) && sameValue(a[key], e[key]));
}

function nonemptyText(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function checkFeature(value: ShotPoseFeatureValue | undefined): boolean {
  if (!value) return false;
  const measured = value.valueDeg === null
    ? nonemptyText(value.missingReason)
    : Number.isFinite(value.valueDeg) && value.valueDeg >= 0 && value.valueDeg <= 180 && value.missingReason === null;
  const coverage = value.windowCoverage === null || (value.windowCoverage >= 0 && value.windowCoverage <= 1);
  return measured && coverage && (value.timingSpreadDeg === null || value.timingSpreadDeg >= 0);
}

/** The measures are the distances between the positions the views draw, up to the API's rounding. */
function checkContactForm(row: ShotPoseRow): boolean {
  const form = row.contactForm;
  if (form === null) return nonemptyText(row.contactFormMissingReason);
  const { ball, hip, velocity, speedMps, forwardSpeedMps } = form;
  const forward = hip[1] < 0 ? 1 : -1;
  const near = (value: number, expected: number) => Math.abs(value - expected) <= 3e-4;
  const moving = velocity === null || speedMps === null || forwardSpeedMps === null
    ? velocity === null && speedMps === null && forwardSpeedMps === null && nonemptyText(form.speedMissingReason)
    : form.speedMissingReason === null && near(speedMps, Math.hypot(...velocity)) && near(forwardSpeedMps, velocity[1] * forward);
  return row.contactFormMissingReason === null && row.poseMissingReason === null && Number.isFinite(form.offsetSec)
    && near(form.heightM, ball[2])
    && near(form.frontM, (ball[1] - hip[1]) * forward)
    && near(form.sideM, Math.abs(ball[0] - hip[0]))
    && moving;
}

export function checkShotPoseRow(row: ShotPoseRow): void {
  const { outcome } = row;
  if (!nonemptyText(row.shotId) || !nonemptyText(row.pointId) || !nonemptyText(row.clipId)
    || !Number.isSafeInteger(row.frame) || row.frame < 0 || !Number.isFinite(row.timeSec)
    || (row.frameUncertainty !== null && (!Number.isSafeInteger(row.frameUncertainty) || row.frameUncertainty < 0))
    || (row.stroke !== null && !STROKES.includes(row.stroke)) || (row.side !== null && row.side !== "A" && row.side !== "B")
    || (row.playerId !== null && !nonemptyText(row.playerId))
    || (row.hitterSlot !== null && !(Number.isSafeInteger(row.hitterSlot) && row.hitterSlot >= 0 && row.hitterSlot < 4))) {
    throw new Error(`Invalid shot pose row ${row.shotId}.`);
  }
  const labelled = outcome?.group === "success"
    ? outcome.basis !== null && SUCCESS_BASES.includes(outcome.basis) && outcome.missKind === null && outcome.heldReason === null
    : outcome?.group === "miss"
      ? outcome.basis !== null && MISS_BASES.includes(outcome.basis) && outcome.missKind !== null
        && SHOT_POSE_MISS_KINDS.includes(outcome.missKind) && outcome.heldReason === null
        && (outcome.missKind === "serve_fault") === (outcome.basis === "reviewed_serve_fault")
      : outcome?.group === "held" && outcome.basis === null && outcome.missKind === null && nonemptyText(outcome.heldReason);
  if (!labelled) throw new Error(`Invalid outcome label for shot pose ${row.shotId}.`);
  if (!SHOT_POSE_FEATURES.every((name) => checkFeature(row[name]))) {
    throw new Error(`Invalid feature value or missing reason for shot pose ${row.shotId}.`);
  }
  // A shot without a pose has neither features nor a skeleton, for the same reason.
  if (row.poseMissingReason !== null && (!nonemptyText(row.poseMissingReason) || row.sequenceMissingReason !== row.poseMissingReason
    || SHOT_POSE_FEATURES.some((name) => row[name].valueDeg !== null))) {
    throw new Error(`Invalid pose missing reason for shot pose ${row.shotId}.`);
  }
  if (!checkContactForm(row)) throw new Error(`Invalid contact form or missing reason for shot pose ${row.shotId}.`);
  if (row.sequenceMissingReason !== null && !nonemptyText(row.sequenceMissingReason)) {
    throw new Error(`Invalid sequence missing reason for shot pose ${row.shotId}.`);
  }
  if (row.input?.poseVersion !== SHOT_POSE_VERSION || !nonemptyText(row.inputSha256)) {
    throw new Error(`Invalid input version for shot pose ${row.shotId}.`);
  }
}

/** Load the unfiltered pages in order and check each against the match generation and the analytics rules. */
export async function loadShotPosePages(
  expectedGeneration: MatchDetail["source"]["generation"] | undefined,
  read: (offset: number, limit: number) => ShotPosePage | Promise<ShotPosePage>,
): Promise<ShotPoseAnalysis> {
  const first = await read(0, SHOT_POSE_PAGE_SIZE);
  const { generation, total, coverage, groups, definition, unavailableReason } = first;
  const expected = expectedGeneration === undefined ? generation : expectedGeneration;
  const rows: ShotPoseRow[] = [];
  const ids = new Set<string>();

  function append(page: ShotPosePage, offset: number) {
    if (!nonemptyText(expected) || page.generation !== expected) {
      throw new ShotPoseGenerationMismatch(`Shot pose page at offset ${offset} differs from match generation ${expected} (received ${page.generation}).`);
    }
    if (page.poseVersion !== SHOT_POSE_VERSION || page.contactFormVersion !== CONTACT_FORM_VERSION
      || page.unavailableReason !== unavailableReason || !UNAVAILABLE.includes(unavailableReason)
      || !sameValue(page.definition, definition)) {
      throw new Error(`Invalid version, definition or availability on shot pose page at offset ${offset}.`);
    }
    if (!Number.isSafeInteger(total) || total < 0 || page.total !== total || page.offset !== offset || page.limit !== SHOT_POSE_PAGE_SIZE
      || !Array.isArray(page.rows) || page.rows.length !== Math.min(SHOT_POSE_PAGE_SIZE, total - offset)) {
      throw new Error(`Invalid shot pose pagination at offset ${offset}.`);
    }
    if (!sameValue(page.coverage, coverage) || !sameValue(page.groups, groups)) {
      throw new Error(`Inconsistent shot pose summaries at offset ${offset}.`);
    }
    for (const row of page.rows) {
      checkShotPoseRow(row);
      if (ids.has(row.shotId)) throw new Error(`Duplicate shot pose ${row.shotId}.`);
      ids.add(row.shotId);
      rows.push(row);
    }
  }

  append(first, 0);
  for (let offset = SHOT_POSE_PAGE_SIZE; offset < total; offset += SHOT_POSE_PAGE_SIZE) append(await read(offset, SHOT_POSE_PAGE_SIZE), offset);
  if (coverage?.shots !== total || !sameValue(coverage, shotPoseCoverage(rows))) {
    throw new Error("Shot pose coverage does not match the rows.");
  }
  if (!sameValue(groups, shotPoseGroups(rows, definition))) {
    throw new Error("Shot pose groups do not match the rows.");
  }
  if ((total === 0) !== (unavailableReason !== null)) {
    throw new Error("Shot pose availability does not match the rows.");
  }
  return { generation, definition, rows, coverage, groups, unavailableReason };
}

/** Check a detail response: the sequence is present exactly when the shot names no missing reason. */
export function checkShotPoseDetail(detail: ShotPoseDetail, expectedGeneration?: string): void {
  checkShotPoseRow(detail.shot);
  if (expectedGeneration !== undefined && detail.generation !== expectedGeneration) {
    throw new ShotPoseGenerationMismatch(`Shot pose ${detail.shot.shotId} differs from match generation ${expectedGeneration}.`);
  }
  const sequence = detail.sequence;
  if ((sequence === null) !== (detail.shot.sequenceMissingReason !== null)) {
    throw new Error(`Shot pose ${detail.shot.shotId} sequence disagrees with its missing reason.`);
  }
  if (sequence === null) return;
  const contactIndex = sequence.contactFrame - sequence.startFrame;
  if (sequence.coordinateSystem !== SHOT_POSE_COORDINATES || sequence.skeleton !== "coco17" || !(sequence.fps > 0)
    || sequence.contactFrame !== detail.shot.frame || sequence.frames.length === 0 || sequence.ball.length !== sequence.frames.length
    || contactIndex < 0 || contactIndex >= sequence.frames.length || sequence.frames[contactIndex].t !== 0) {
    throw new Error(`Invalid skeleton window for shot pose ${detail.shot.shotId}.`);
  }
  sequence.frames.forEach((frame, index) => {
    if (frame.joints.length !== 17 || Math.abs(frame.t - (index - contactIndex) / sequence.fps) > 1e-9) {
      throw new Error(`Invalid skeleton frame ${index} for shot pose ${detail.shot.shotId}.`);
    }
  });
}

export interface ShotPoseSequenceStyle {
  id?: string;
  label: string;
  color: string;
  point: PointLink | null;
}

/**
 * The 3D view's `PoseSequence` of a checked detail, or the reason it has none
 * (no skeleton window, or a hitter without a resolved pair).
 */
export function shotPoseSequence(detail: ShotPoseDetail, style: ShotPoseSequenceStyle): PoseSequence | { missingReason: string } {
  const { shot, sequence } = detail;
  if (sequence === null) return { missingReason: shot.sequenceMissingReason as string };
  if (shot.side === null) return { missingReason: "hitter_side_unresolved" };
  return {
    id: style.id ?? shot.shotId,
    label: style.label,
    side: shot.side,
    color: style.color,
    skeleton: "coco17",
    fps: sequence.fps,
    frames: sequence.frames.map((frame) => ({ t: frame.t, joints: frame.joints })),
    contactWindow: sequence.contactWindow,
    qualityNotes: [...new Set(SHOT_POSE_FEATURES.flatMap((name) => shot[name].missingReason ?? []))],
    ball: sequence.ball,
    point: style.point,
  };
}
