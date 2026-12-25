/**
 * The measured flight of a ball (`shot_trajectory.v1`) as the page carries it:
 * every sample, rounded to centimetres and hundredths of a second. Its runs
 * are never joined, because the ball was not seen between them.
 */
import type { ShotTrajectory } from "@/lib/contract/types";

import type { Vec3 } from "./camera";

export type FlightPoint = [t: number, x: number, y: number, z: number];

export interface Flight {
  runs: FlightPoint[][];
  /** The path was estimated from few observations. */
  estimated: boolean;
}

const cm = (value: number) => Math.round(value * 100) / 100;

export function flightOf(trajectory: ShotTrajectory): Flight {
  return {
    runs: trajectory.segments.map((run) => run.map(([t, x, y, z]): FlightPoint => [cm(t), cm(x), cm(y), cm(z)])),
    estimated: trajectory.sourceKind === "estimated",
  };
}

const mirrored = (a: Vec3, b: Vec3): Vec3 => [2 * b[0] - a[0], 2 * b[1] - a[1], 2 * b[2] - a[2]];
/** Repeated samples (a ball at rest) still need distinct knots. */
const knot = (a: Vec3, b: Vec3) => Math.max(Math.sqrt(Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2])), 1e-6);

/** The centripetal Catmull-Rom curve between p1 and p2 at u in [0, 1] (Barry-Goldman). */
function between(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, u: number): Vec3 {
  const t1 = knot(p0, p1);
  const t2 = t1 + knot(p1, p2);
  const t3 = t2 + knot(p2, p3);
  const t = t1 + (t2 - t1) * u;
  const lerp = (a: Vec3, b: Vec3, from: number, to: number): Vec3 => {
    const w = (t - from) / (to - from);
    return [a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w, a[2] + (b[2] - a[2]) * w];
  };
  const a1 = lerp(p0, p1, 0, t1);
  const a2 = lerp(p1, p2, t1, t2);
  const a3 = lerp(p2, p3, t2, t3);
  return lerp(lerp(a1, a2, 0, t2), lerp(a2, a3, t1, t3), t1, t2);
}

/** A smooth line through every sample of one run; it only interpolates between neighbours. */
export function flightCurve(run: readonly FlightPoint[], steps = 5): Vec3[] {
  const p = run.map(([, x, y, z]): Vec3 => [x, y, z]);
  const out = p.slice(0, 1);
  for (let i = 0; i + 1 < p.length; i++) {
    const before = i > 0 ? p[i - 1] : mirrored(p[i + 1], p[i]);
    const after = i + 2 < p.length ? p[i + 2] : mirrored(p[i], p[i + 1]);
    for (let k = 1; k < steps; k++) out.push(between(before, p[i], p[i + 1], after, k / steps));
    out.push(p[i + 1]);
  }
  return out;
}
