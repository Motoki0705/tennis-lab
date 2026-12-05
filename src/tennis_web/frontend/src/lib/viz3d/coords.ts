/**
 * The court frame every 3D part takes its input in.
 *
 * - Origin: the centre of the net, on the ground. Units: metres.
 * - x: across the court, positive to pair A's right when pair A faces the net.
 * - y: along the court. The net is y = 0, pair A's end is y < 0, pair B's end y > 0.
 * - z: height above the ground, up.
 *
 * It is right-handed (x × y = z) and is the frame of the API contract
 * (`coordinateSystem: "court_pair_a_negative_y"`, #3590) and of the 2D court
 * map. The backend applies the end changes, so a part never needs to know them.
 *
 * three.js is y-up. `courtToWorld` maps (x, y, z) to (x, z, -y), a rotation
 * about the x axis, so handedness and lengths are kept.
 */
import { COURT } from "@/lib/court/geometry";

export type CourtVec3 = readonly [x: number, y: number, z: number];

export function courtToWorld([x, y, z]: CourtVec3): [number, number, number] {
  return [x, z, -y];
}

/** The inverse of `courtToWorld`. */
export function worldToCourt([x, y, z]: readonly [number, number, number]): [number, number, number] {
  return [x, -z, y];
}

/** Soft tennis net (analytics profile `soft_tennis_standard`): flat, 1.07 m. */
export const NET = {
  heightM: 1.07,
  /** Posts stand this far outside the doubles sidelines. */
  postOffsetM: 0.914,
} as const;

export const BALL_RADIUS_M = 0.033;

/** The ground area a 3D part draws at least: the court and a margin around it. */
export const STAGE_EXTENT = {
  halfWidth: COURT.doublesHalfWidth + COURT.apron.side,
  halfLength: COURT.halfLength + COURT.apron.end,
} as const;

/** A ground rectangle in court metres. */
export interface GroundRect {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
}

/** The stage (court and run-off) as a ground rectangle: what every court display shows at least (`courtFrame`). */
export const STAGE_GROUND: GroundRect = {
  minX: -STAGE_EXTENT.halfWidth,
  maxX: STAGE_EXTENT.halfWidth,
  minY: -STAGE_EXTENT.halfLength,
  maxY: STAGE_EXTENT.halfLength,
};

export function isFiniteVec3(v: readonly number[]): boolean {
  return v.length === 3 && v.every(Number.isFinite);
}
