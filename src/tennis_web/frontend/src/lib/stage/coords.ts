/**
 * The court frame of the page and of its 3D stage.
 *
 * - Origin: the centre of the net, on the ground. Units: metres.
 * - x: across the court, positive to pair A's right when pair A faces the net.
 * - y: along the court. The net is y = 0, pair A's end is y < 0, pair B's end y > 0.
 * - z: height above the ground, up.
 *
 * It is right-handed (x × y = z) and is the frame of the API contract
 * (`coordinateSystem: "court_pair_a_negative_y"`, #3590) and of the 2D court
 * drawings. The backend applies the end changes, so the page never needs to
 * know them.
 */
import { COURT } from "@/lib/court/geometry";

import type { Vec3 } from "./camera";

/** three.js is y-up: (x, y, z) becomes (x, z, -y), a rotation about the x axis, so handedness and lengths are kept. */
export function courtToWorld([x, y, z]: Vec3): [number, number, number] {
  return [x, z, -y];
}

/** Soft tennis net (analytics profile `soft_tennis_standard`): flat, 1.07 m. */
export const NET = {
  heightM: 1.07,
  /** From the middle of the court to a post, which stands outside the doubles sideline. */
  halfWidthM: COURT.doublesHalfWidth + 0.914,
} as const;

const LINE_M = 0.05;
const BASELINE_M = 0.1;
const { halfLength: L, doublesHalfWidth: D, singlesHalfWidth: S, serviceLineFromNet: V } = COURT;

/** Every line of the court with its width. */
export const COURT_LINES: readonly { from: readonly [number, number]; to: readonly [number, number]; width: number }[] = [
  { from: [-D, -L], to: [D, -L], width: BASELINE_M }, { from: [-D, L], to: [D, L], width: BASELINE_M },
  { from: [-D, -L], to: [-D, L], width: LINE_M }, { from: [D, -L], to: [D, L], width: LINE_M },
  { from: [-S, -L], to: [-S, L], width: LINE_M }, { from: [S, -L], to: [S, L], width: LINE_M },
  { from: [-S, -V], to: [S, -V], width: LINE_M }, { from: [-S, V], to: [S, V], width: LINE_M },
  { from: [0, -V], to: [0, V], width: LINE_M },
  { from: [0, -L], to: [0, -L + 0.15], width: LINE_M }, { from: [0, L], to: [0, L - 0.15], width: LINE_M },
];
