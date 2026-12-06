/**
 * Ball trajectories as the 3D parts take them, and the checks run before
 * drawing. Coordinates are the court frame described in `coords.ts`.
 */
import type { CourtVec3 } from "./coords";
import { type CourtFrame, courtFrame, withinCourtLimit } from "./court-frame";
import { countByReason, type MissingCount } from "./missing";
import type { PointLink } from "./point-link";

/**
 * One sample: seconds from the contact, then court metres. The same tuple as
 * the `[t, x, y, z]` points of `shot_trajectory.v1` (#3590).
 */
export type TrajectorySample = readonly [t: number, x: number, y: number, z: number];

export type BounceCall = "in" | "out" | "unknown";

/** The first bounce, as the shot row reports it (the `landing` of #3590). */
export interface BounceMark {
  x: number;
  y: number;
  call: BounceCall;
  source: "observed" | "estimated";
}

/** A colour group chosen by the caller, e.g. points won and lost. */
export interface TrajectoryCategory {
  id: string;
  label: string;
  /** Use a slot from `palette.ts`, or `NEUTRAL` for unresolved data. */
  color: string;
  /** Draw dashed. Use it for uncertain groups so they never rely on colour alone. */
  dashed?: boolean;
}

export interface TrajectoryItem {
  id: string;
  /**
   * Continuous pieces in time order. A gap between pieces is a gap in the
   * observation and is never bridged. A piece of one sample (e.g. the contact
   * followed by lost frames, as #3590 returns it) has no line: it is counted
   * as an isolated point and the other pieces are still drawn.
   */
  segments: readonly (readonly TrajectorySample[])[];
  category: string;
  bounce: BounceMark | null;
  /** The point the item belongs to (its page and video); null when the backend could not tell. */
  point: PointLink | null;
  /** One line for the list and the tooltip, e.g. "第5ポイント 3打目 フォア". */
  label: string;
  /** Values the backend reported for this shot (speed, ...). The parts never compute them. */
  details?: readonly { label: string; value: string }[];
}

export type TrajectoryProblem =
  | "no_segments"
  | "empty_segment"
  | "no_line"
  | "non_finite"
  | "time_not_increasing"
  | "segments_overlap"
  | "too_many_samples"
  | "out_of_range";

export const TRAJECTORY_PROBLEM_LABEL: Record<TrajectoryProblem, string> = {
  no_segments: "点列がない",
  empty_segment: "点のない区間がある",
  no_line: "線にできる区間がない（1点だけの区間のみ）",
  non_finite: "数値でない値がある",
  time_not_increasing: "時刻が増えていない",
  segments_overlap: "区間の時刻が重なっている",
  too_many_samples: "点が多すぎる",
  out_of_range: "範囲外（コートから遠すぎる点がある）",
};

/**
 * Most samples one trajectory may have (8 s at 15 Hz; a flight to the first
 * bounce is 1-2 s). Longer inputs are counted as invalid, not drawn, so one
 * item cannot make the geometry unbounded.
 */
export const MAX_TRAJECTORY_SAMPLES = 120;

/**
 * Line segments one display builds at most, over all its panels together,
 * the focused trajectory's highlight included.
 */
export const TRAJECTORY_SEGMENT_BUDGET = 60_000;

/** Smoothing of the focused trajectory, and its lines drawn along the curve (ground shadow, halo, line). */
export const HIGHLIGHT_SUBDIVISIONS = 8;
const HIGHLIGHT_LINES = 3;
/** Drop lines are drawn from ends at least this high (metres). */
const DROP_MIN_HEIGHT_M = 0.05;

/**
 * The segments the highlight of the longest valid trajectory takes (one item
 * is focused per display: selected, else hovered), set aside first.
 */
export const HIGHLIGHT_SEGMENT_RESERVE = HIGHLIGHT_LINES * (MAX_TRAJECTORY_SAMPLES - 1) * HIGHLIGHT_SUBDIVISIONS + 2;

/**
 * What the ordinary lines may use: `prepareTrajectories` keeps the samples
 * within it (items beyond are over the limit), and the curve gets coarser
 * instead of exceeding it (`trajectoryLook`).
 */
export const LINE_SEGMENT_BUDGET = TRAJECTORY_SEGMENT_BUDGET - HIGHLIGHT_SEGMENT_RESERVE;

/** Default drawing budget. About 100 trajectories is the expected use; 300 keeps phones smooth. */
export const DEFAULT_TRAJECTORY_LIMIT = 300;
/** Upper bound a caller may raise the budget to. */
export const MAX_TRAJECTORY_LIMIT = 1000;

export function trajectoryProblem(item: TrajectoryItem): TrajectoryProblem | null {
  if (item.segments.length === 0) return "no_segments";
  let samples = 0;
  for (const segment of item.segments) samples += segment.length;
  if (samples > MAX_TRAJECTORY_SAMPLES) return "too_many_samples";
  let lastT = -Infinity;
  for (const segment of item.segments) {
    if (segment.length === 0) return "empty_segment";
    if (segment[0][0] <= lastT) return "segments_overlap";
    for (let i = 0; i < segment.length; i++) {
      const s = segment[i];
      if (s.length !== 4 || !s.every(Number.isFinite)) return "non_finite";
      if (i > 0 && s[0] <= segment[i - 1][0]) return "time_not_increasing";
    }
    lastT = segment[segment.length - 1][0];
  }
  const bounce = item.bounce;
  if (bounce && !(Number.isFinite(bounce.x) && Number.isFinite(bounce.y))) return "non_finite";
  if (!item.segments.some((segment) => segment.length >= 2)) return "no_line";
  if (trajectoryPoints(item).some((p) => !withinCourtLimit(p))) return "out_of_range";
  return null;
}

/** The not-drawn items of `prepareTrajectories`, counted by problem label. */
export function problemCounts(invalid: readonly { problem: TrajectoryProblem }[]): MissingCount[] {
  return countByReason(invalid.map((i) => TRAJECTORY_PROBLEM_LABEL[i.problem]));
}

/** The remark for single-sample pieces, which are counted rather than drawn as lines. */
export function isolatedPointsNote(count: number): string[] {
  return count > 0 ? [`線にしない孤立点 ${count}点（欠測の間に1点だけ残った区間）`] : [];
}

/** Sample intervals of the pieces that are drawn as lines (one line segment each before smoothing). */
export function lineIntervals(item: TrajectoryItem): number {
  let n = 0;
  for (const segment of item.segments) n += Math.max(0, segment.length - 1);
  return n;
}

/** Pieces of a single sample: no line is drawn for them. */
export function isolatedPoints(item: TrajectoryItem): number {
  return item.segments.filter((segment) => segment.length === 1).length;
}

export interface PreparedTrajectories {
  /** Items to draw, in the caller's order. */
  drawn: TrajectoryItem[];
  /** Items with samples the parts cannot draw, with the reason. */
  invalid: { id: string; problem: TrajectoryProblem }[];
  /** Valid items beyond the drawing limit or the segment budget (input order). */
  overLimit: number;
  /** Single-sample pieces of the drawn items, which have no line. */
  isolatedPoints: number;
}

/**
 * Splits the items into drawn, invalid and over-budget. Items are drawn in
 * input order until `limit` items or `TRAJECTORY_SEGMENT_BUDGET` sample
 * intervals are reached; the rest are over the limit. Nothing is dropped
 * without being counted: the views show `invalid`, `overLimit` and
 * `isolatedPoints`. Throws on a caller error (duplicate id, unknown
 * category, bad limit).
 */
export function prepareTrajectories(
  items: readonly TrajectoryItem[],
  categories: readonly TrajectoryCategory[],
  limit: number = DEFAULT_TRAJECTORY_LIMIT,
): PreparedTrajectories {
  if (!Number.isInteger(limit) || limit < 1 || limit > MAX_TRAJECTORY_LIMIT) {
    throw new Error(`limit must be an integer in 1..${MAX_TRAJECTORY_LIMIT} (got ${limit})`);
  }
  const known = new Set(categories.map((c) => c.id));
  if (known.size !== categories.length) throw new Error("Trajectory category ids must be unique");
  const seen = new Set<string>();
  const drawn: TrajectoryItem[] = [];
  const invalid: PreparedTrajectories["invalid"] = [];
  let overLimit = 0;
  let intervals = 0;
  let full = false;
  for (const item of items) {
    if (seen.has(item.id)) throw new Error(`Duplicate trajectory id ${JSON.stringify(item.id)}`);
    seen.add(item.id);
    if (!known.has(item.category)) {
      throw new Error(`Trajectory ${JSON.stringify(item.id)} uses unknown category ${JSON.stringify(item.category)}`);
    }
    const problem = trajectoryProblem(item);
    if (problem) {
      invalid.push({ id: item.id, problem });
      continue;
    }
    full ||= drawn.length >= limit || intervals + lineIntervals(item) > LINE_SEGMENT_BUDGET;
    if (full) {
      overLimit += 1;
      continue;
    }
    drawn.push(item);
    intervals += lineIntervals(item);
  }
  return { drawn, invalid, overLimit, isolatedPoints: drawn.reduce((n, item) => n + isolatedPoints(item), 0) };
}

/**
 * Subdivisions per sample interval that keep the line segments of all items
 * within `TRAJECTORY_SEGMENT_BUDGET` (at most `preferred`, at least 1 = the
 * straight polyline through the samples).
 */
export function subdivisionsFor(items: readonly TrajectoryItem[], preferred: number): number {
  const intervals = items.reduce((n, item) => n + lineIntervals(item), 0);
  if (intervals === 0) return preferred;
  return Math.max(1, Math.min(preferred, Math.floor(LINE_SEGMENT_BUDGET / intervals)));
}

export interface TrajectoryLook {
  subdivisions: number;
  /** Line width (pixels) and opacity. */
  width: number;
  opacity: number;
}

/**
 * How one display draws its lines, from all the items it shows in all its
 * panels together: dense sets get thinner, lighter lines so the crossing
 * pattern stays readable, and the smoothing shares one segment budget.
 */
export function trajectoryLook(items: readonly TrajectoryItem[]): TrajectoryLook {
  const base =
    items.length > 150
      ? { subdivisions: 3, width: 1.2, opacity: 0.6 }
      : items.length > 50
        ? { subdivisions: 5, width: 1.5, opacity: 0.75 }
        : { subdivisions: 6, width: 2, opacity: 0.92 };
  return { ...base, subdivisions: subdivisionsFor(items, base.subdivisions) };
}

/** The smoothed lines of an item: one per piece of two or more samples. Gaps and isolated points have none. */
export function smoothedRuns(item: TrajectoryItem, subdivisions: number): CourtVec3[][] {
  return item.segments.filter((segment) => segment.length >= 2).map((segment) => smoothSegment(segment, subdivisions));
}

/** Line segments the layers build for these items (the quantity `LINE_SEGMENT_BUDGET` bounds). */
export function countLineSegments(items: readonly TrajectoryItem[], subdivisions: number): number {
  let n = 0;
  for (const item of items) for (const run of smoothedRuns(item, subdivisions)) n += run.length - 1;
  return n;
}

/** Every point an item draws: its samples and its bounce (on the ground). */
function trajectoryPoints(item: TrajectoryItem): CourtVec3[] {
  const points: CourtVec3[] = [];
  for (const segment of item.segments) for (const [, x, y, z] of segment) points.push([x, y, z]);
  if (item.bounce) points.push([item.bounce.x, item.bounce.y, 0]);
  return points;
}

/**
 * The court a trajectory display shows (`courtFrame`): the stage with every
 * sample and bounce of the valid items. Built from the caller's items, not
 * the drawn subset, so filtering or the limit never moves the camera or
 * resizes the court. Shared by the panels, the 3D view and the 2D view.
 */
export function trajectoryFrame(items: readonly TrajectoryItem[]): CourtFrame {
  return courtFrame(items.filter((item) => trajectoryProblem(item) === null).flatMap(trajectoryPoints));
}

/** The item a layer highlights: the selected one, else the hovered one; `null` when neither is among `items`. */
export function focusedItem(items: readonly TrajectoryItem[], selectedId: string | null, hoveredId: string | null): number | null {
  const id = selectedId ?? hoveredId;
  if (id === null) return null;
  const index = items.findIndex((item) => item.id === id);
  return index < 0 ? null : index;
}

/** Vertical drop lines from the first and last sample to the ground, for ends above the ground. */
export function highlightDrops(item: TrajectoryItem): [CourtVec3, CourtVec3][] {
  const first = item.segments[0][0];
  const lastSegment = item.segments[item.segments.length - 1];
  const last = lastSegment[lastSegment.length - 1];
  return [first, last].filter((s) => s[3] >= DROP_MIN_HEIGHT_M).map((s) => [[s[1], s[2], 0], [s[1], s[2], s[3]]]);
}

/** Line segments of the focused item's highlight (at most `HIGHLIGHT_SEGMENT_RESERVE` for a valid item). */
export function countHighlightSegments(item: TrajectoryItem): number {
  return HIGHLIGHT_LINES * countLineSegments([item], HIGHLIGHT_SUBDIVISIONS) + highlightDrops(item).length;
}

/**
 * A smooth curve through the samples of one continuous piece (centripetal
 * Catmull-Rom, which does not overshoot sharp turns). It only interpolates
 * between neighbouring samples and passes through every sample.
 */
export function smoothSegment(segment: readonly TrajectorySample[], subdivisions = 6): CourtVec3[] {
  if (segment.length < 2) throw new Error("A segment needs at least two samples");
  if (!Number.isInteger(subdivisions) || subdivisions < 1) throw new Error("subdivisions must be a positive integer");
  const p = segment.map((s) => [s[1], s[2], s[3]] as const);
  const out: CourtVec3[] = [p[0]];
  for (let i = 0; i < p.length - 1; i++) {
    const p1 = p[i];
    const p2 = p[i + 1];
    const p0 = i > 0 ? p[i - 1] : reflect(p2, p1);
    const p3 = i + 2 < p.length ? p[i + 2] : reflect(p1, p2);
    for (let k = 1; k <= subdivisions; k++) {
      out.push(k === subdivisions ? p2 : centripetal(p0, p1, p2, p3, k / subdivisions));
    }
  }
  return out;
}

/** The mirror image of `a` about `b` (2b - a). */
function reflect(a: CourtVec3, b: CourtVec3): CourtVec3 {
  return [2 * b[0] - a[0], 2 * b[1] - a[1], 2 * b[2] - a[2]];
}

function knot(a: CourtVec3, b: CourtVec3): number {
  const d = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
  // Repeated samples (a ball at rest) still need distinct knots.
  return Math.max(Math.sqrt(d), 1e-6);
}

/** Barry-Goldman evaluation of the centripetal Catmull-Rom segment p1 → p2 at u in [0, 1]. */
function centripetal(p0: CourtVec3, p1: CourtVec3, p2: CourtVec3, p3: CourtVec3, u: number): CourtVec3 {
  const t0 = 0;
  const t1 = t0 + knot(p0, p1);
  const t2 = t1 + knot(p1, p2);
  const t3 = t2 + knot(p2, p3);
  const t = t1 + (t2 - t1) * u;
  const lerp = (a: CourtVec3, b: CourtVec3, ta: number, tb: number): CourtVec3 => {
    const w = (t - ta) / (tb - ta);
    return [a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w, a[2] + (b[2] - a[2]) * w];
  };
  const a1 = lerp(p0, p1, t0, t1);
  const a2 = lerp(p1, p2, t1, t2);
  const a3 = lerp(p2, p3, t2, t3);
  const b1 = lerp(a1, a2, t0, t2);
  const b2 = lerp(a2, a3, t1, t3);
  return lerp(b1, b2, t1, t2);
}

/** Number of samples per category among the drawn items, in category order. */
export function countByCategory(
  items: readonly TrajectoryItem[],
  categories: readonly TrajectoryCategory[],
): { category: TrajectoryCategory; count: number }[] {
  return categories.map((category) => ({
    category,
    count: items.filter((item) => item.category === category.id).length,
  }));
}
