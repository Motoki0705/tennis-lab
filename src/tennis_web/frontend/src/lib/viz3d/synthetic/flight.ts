/**
 * A plausible ball flight for synthetic data. Not a physics model of the
 * pipeline: horizontal speed decays like air drag, height follows gravity with
 * extra drop for topspin, and the flight is lengthened until it clears the net
 * when it is meant to.
 */
import { type CourtVec3, NET } from "../coords";
import type { TrajectorySample } from "../trajectories";

const G = 9.81;
/** Sampling rate of `shot_trajectory.v1` (#3590 thins to about 15 Hz). */
export const SAMPLE_HZ = 15;

export interface FlightSpec {
  from: CourtVec3;
  /** Ground point where the flight ends (the first bounce), or the end of tracking. */
  to: { x: number; y: number; z?: number };
  speedKmh: number;
  /** Extra downward acceleration as a fraction of g (topspin > 0, slice < 0). */
  spin?: number;
  /** Lengthen the flight until it passes over the net. */
  clearNet?: boolean;
  /** Samples per second; defaults to the contract's ~15 Hz. */
  hz?: number;
}

export function simulateFlight(spec: FlightSpec): TrajectorySample[] {
  const [x0, y0, z0] = spec.from;
  const z1 = spec.to.z ?? 0.033;
  const dx = spec.to.x - x0;
  const dy = spec.to.y - y0;
  const d = Math.hypot(dx, dy);
  const g = G * (1 + (spec.spin ?? 0));
  const k = 0.6;
  const vAvg = Math.max(8, (spec.speedKmh / 3.6) * 0.78);
  let T = Math.min(2.4, Math.max(0.3, d / vAvg));
  const crossesNet = Math.sign(y0) !== Math.sign(spec.to.y) && y0 !== 0;
  const progress = (t: number, total: number) => (1 - Math.exp(-k * t)) / (1 - Math.exp(-k * total));
  const height = (t: number, total: number) => {
    const vz0 = (z1 - z0 + 0.5 * g * total * total) / total;
    return z0 + vz0 * t - 0.5 * g * t * t;
  };
  if (spec.clearNet && crossesNet) {
    for (let i = 0; i < 40; i++) {
      // Time at which the ball crosses y = 0.
      const share = -y0 / dy;
      let lo = 0;
      let hi = T;
      for (let j = 0; j < 30; j++) {
        const mid = (lo + hi) / 2;
        if (progress(mid, T) < share) lo = mid;
        else hi = mid;
      }
      if (height(lo, T) > NET.heightM + 0.12) break;
      T *= 1.06;
    }
  }
  const samples: TrajectorySample[] = [];
  const hz = spec.hz ?? SAMPLE_HZ;
  // The last regular sample stays at least 0.15 sample before T so times never collide when rounded.
  const steps = Math.max(1, Math.ceil(T * hz - 0.15));
  for (let i = 0; i <= steps; i++) {
    // Both ends of the flight are kept, as #3590 keeps the ends of each piece.
    const t = i === steps ? T : i / hz;
    const s = progress(t, T);
    samples.push([round(t, 3), round(x0 + dx * s), round(y0 + dy * s), round(Math.max(0, height(t, T)))]);
  }
  return samples;
}

function round(v: number, digits = 2) {
  const f = 10 ** digits;
  return Math.round(v * f) / f;
}

/**
 * Splits a flight by removing samples `start .. start + length - 1` (a tracking
 * gap), as #3590 returns it: the piece before the gap is kept even when it is
 * the contact alone (one sample).
 */
export function withGap(samples: TrajectorySample[], start: number, length: number): TrajectorySample[][] {
  if (start < 1 || start + length >= samples.length) throw new Error("The gap must leave samples on both sides");
  return [samples.slice(0, start), samples.slice(start + length)];
}
