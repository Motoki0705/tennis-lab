/**
 * Ball trajectories as the 3D parts take them, and the checks run before
 * drawing. Coordinates are the court frame described in `coords.ts`.
 */
import type { CourtVec3 } from "./coords";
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
   * observation and is never bridged.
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
  | "short_segment"
  | "non_finite"
  | "time_not_increasing"
  | "segments_overlap"
  | "too_many_samples";

export const TRAJECTORY_PROBLEM_LABEL: Record<TrajectoryProblem, string> = {
  no_segments: "点列がない",
  short_segment: "2点未満の区間がある",
  non_finite: "数値でない値がある",
  time_not_increasing: "時刻が増えていない",
  segments_overlap: "区間の時刻が重なっている",
  too_many_samples: "点が多すぎる",
};

/**
 * Most samples one trajectory may have (8 s at 15 Hz; a flight to the first
 * bounce is 1-2 s). Longer inputs are counted as invalid, not drawn, so one
 * item cannot make the geometry unbounded.
 */
export const MAX_TRAJECTORY_SAMPLES = 120;

/** Smoothed points the layer builds at most over all drawn items; the curve gets coarser instead. */
export const TRAJECTORY_POINT_BUDGET = 60_000;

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
    if (segment.length < 2) return "short_segment";
    if (segment[0][0] <= lastT) return "segments_overlap";
    for (let i = 0; i < segment.length; i++) {
      const s = segment[i];
      if (s.length !== 4 || !s.every(Number.isFinite)) return "non_finite";
      if (i > 0 && s[0] <= segment[i - 1][0]) return "time_not_increasing";
    }
    lastT = segment[segment.length - 1][0];
  }
  return null;
}

export interface PreparedTrajectories {
  /** Items to draw, in the caller's order. */
  drawn: TrajectoryItem[];
  /** Items with samples the parts cannot draw, with the reason. */
  invalid: { id: string; problem: TrajectoryProblem }[];
  /** Valid items beyond the drawing budget. */
  overLimit: number;
}

/**
 * Splits the items into drawn, invalid and over-budget. Nothing is dropped
 * without being counted: the views show `invalid` and `overLimit`.
 * Throws on a caller error (duplicate id, unknown category, bad limit).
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
  for (const item of items) {
    if (seen.has(item.id)) throw new Error(`Duplicate trajectory id ${JSON.stringify(item.id)}`);
    seen.add(item.id);
    if (!known.has(item.category)) {
      throw new Error(`Trajectory ${JSON.stringify(item.id)} uses unknown category ${JSON.stringify(item.category)}`);
    }
    const problem = trajectoryProblem(item);
    if (problem) invalid.push({ id: item.id, problem });
    else if (drawn.length < limit) drawn.push(item);
    else overLimit += 1;
  }
  return { drawn, invalid, overLimit };
}

/**
 * Subdivisions per sample interval that keep the smoothed points of all items
 * within `TRAJECTORY_POINT_BUDGET` (at most `preferred`, at least 1 = the
 * straight polyline through the samples).
 */
export function subdivisionsFor(items: readonly TrajectoryItem[], preferred: number): number {
  let intervals = 0;
  for (const item of items) for (const segment of item.segments) intervals += Math.max(0, segment.length - 1);
  if (intervals === 0) return preferred;
  return Math.max(1, Math.min(preferred, Math.floor(TRAJECTORY_POINT_BUDGET / intervals)));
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
