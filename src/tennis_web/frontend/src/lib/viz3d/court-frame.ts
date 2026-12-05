/**
 * What a court display (positions, trajectories, serves, poses) shows of the
 * court, decided once from its data and shared by its panels, its 3D view and
 * its 2D stand-in: the stage widened to every valid point, and the 3D
 * presets' focus widened the same way. Points no real play reaches are out
 * of range: counted, never drawn, and never widening the view.
 */
import { type CourtVec3, type GroundRect, STAGE_GROUND } from "./coords";
import { courtFocus, type ViewFocus } from "./view";

/**
 * The farthest a believable point is from the net centre (metres). A soft
 * tennis court with its run-off spans about ±7.7 m × ±15.1 m (`STAGE_EXTENT`);
 * beyond twice that no player or ball is, so such a value is an error.
 */
export const COURT_LIMIT_M = { halfWidth: 20, halfLength: 30, height: 30, belowGround: 2 } as const;

export function withinCourtLimit(p: CourtVec3): boolean {
  const L = COURT_LIMIT_M;
  return Math.abs(p[0]) <= L.halfWidth && Math.abs(p[1]) <= L.halfLength && p[2] <= L.height && p[2] >= -L.belowGround;
}

/** Ground kept beyond a point outside the stage, so its mark is whole. */
const GROUND_MARGIN_M = 1;

export interface CourtFrame {
  /** The ground drawn: the 3D ground plane, the 2D view box, the density grid. */
  ground: GroundRect;
  /** What the 3D presets keep in view: the court with the same points (`courtFocus`). */
  focus: ViewFocus;
}

/** The frame of a display from its valid points; a point beyond `COURT_LIMIT_M` is a caller error (count it out first). */
export function courtFrame(points: Iterable<CourtVec3>): CourtFrame {
  const list = [...points];
  for (const p of list) if (!p.every(Number.isFinite) || !withinCourtLimit(p)) throw new Error(`A point to frame is out of range: ${p}`);
  return { ground: groundAround(list), focus: courtFocus(list) };
}

/**
 * The stage widened to hold every point with a margin (`courtFrame`'s
 * ground). For points the display itself moved (the pose overlay's aligned
 * figures), which `COURT_LIMIT_M` does not judge; a non-finite point is a
 * caller error.
 */
export function groundAround(points: Iterable<CourtVec3>): GroundRect {
  const ground = { ...STAGE_GROUND };
  for (const p of points) {
    if (!p.every(Number.isFinite)) throw new Error(`A point on the ground is not finite: ${p}`);
    ground.minX = Math.min(ground.minX, p[0] - GROUND_MARGIN_M);
    ground.maxX = Math.max(ground.maxX, p[0] + GROUND_MARGIN_M);
    ground.minY = Math.min(ground.minY, p[1] - GROUND_MARGIN_M);
    ground.maxY = Math.max(ground.maxY, p[1] + GROUND_MARGIN_M);
  }
  return ground;
}

export function containsGround(ground: GroundRect, x: number, y: number): boolean {
  return x >= ground.minX && x <= ground.maxX && y >= ground.minY && y <= ground.maxY;
}
