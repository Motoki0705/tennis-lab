/**
 * Where the stage's camera stands. A view names a direction and the points
 * that must be seen; the distance follows from the shape of the canvas,
 * so one view serves a phone, a wide screen and a canvas partly covered by
 * controls.
 *
 * Positions are in the court frame (`coords.ts`): metres, the net at
 * y = 0, pair A's end at negative y, z up.
 */
import type { SideId } from "@/lib/contract/types";
import { COURT } from "@/lib/court/geometry";

export type Vec3 = readonly [x: number, y: number, z: number];

export interface Box {
  min: Vec3;
  max: Vec3;
}

export interface StageView {
  /** Degrees around the vertical: 0 looks from pair A's end over the net, 90 from A's right side, 180 from pair B's end. */
  azimuthDeg: number;
  /** Degrees above the horizon, up to 90 (straight down). */
  elevationDeg: number;
  /** All of these points are in the picture. */
  subject: readonly Vec3[];
  fovDeg: number;
}

/** What controls cover along the edges of the canvas: in pixels, or as shares of it from 0 to 1. */
export interface Insets {
  top: number;
  right: number;
  bottom: number;
  left: number;
}
const NO_INSETS: Insets = { top: 0, right: 0, bottom: 0, left: 0 };

/** The most of its width and of its height that a canvas gives up to the controls. */
const MOST_COVERED = 0.45;

/** Covered pixels as shares of a canvas. On one too small for its controls they lie over the subject, which keeps more than half of each side. */
export function coveredShares({ top, right, bottom, left }: Insets, width: number, height: number): Insets {
  const perPixel = (covered: number, size: number) => (covered > size * MOST_COVERED ? MOST_COVERED / covered : 1 / size);
  const [x, y] = [perPixel(left + right, width), perPixel(top + bottom, height)];
  return { top: top * y, right: right * x, bottom: bottom * y, left: left * x };
}

export interface CameraPose {
  position: Vec3;
  target: Vec3;
  fovDeg: number;
}

const RAD = Math.PI / 180;
const add = (a: Vec3, b: Vec3, k = 1): Vec3 => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** The camera's axes for a view: from the target back to the camera, to the right and up in the picture. */
export function viewAxes({ azimuthDeg, elevationDeg }: Pick<StageView, "azimuthDeg" | "elevationDeg">): { back: Vec3; right: Vec3; up: Vec3 } {
  const [a, e] = [azimuthDeg * RAD, elevationDeg * RAD];
  return {
    back: [Math.sin(a) * Math.cos(e), -Math.cos(a) * Math.cos(e), Math.sin(e)],
    right: [Math.cos(a), Math.sin(a), 0],
    up: [-Math.sin(a) * Math.sin(e), Math.cos(a) * Math.sin(e), Math.cos(e)],
  };
}

export function boxCorners({ min, max }: Box): Vec3[] {
  return [min[0], max[0]].flatMap((x) => [min[1], max[1]].flatMap((y) => [min[2], max[2]].map((z): Vec3 => [x, y, z])));
}

/** The camera that shows the whole subject inside the uncovered part of a canvas of this aspect, as large as it fits. The insets are shares. */
export function fitView(view: StageView, aspect: number, insets: Insets = NO_INSETS): CameraPose {
  if (!(aspect > 0)) throw new Error(`A stage needs a positive aspect, not ${aspect}.`);
  const { back, right, up } = viewAxes(view);
  const tan = Math.tan((view.fovDeg * RAD) / 2);
  const free = { x: 1 - insets.left - insets.right, y: 1 - insets.top - insets.bottom };
  if (!(free.x > 0 && free.y > 0)) throw new Error("The controls cover the whole stage.");
  // The middle of the uncovered part, in units of half the canvas.
  const middle = { x: insets.left - insets.right, y: insets.bottom - insets.top };
  const points = view.subject;
  if (points.length === 0) throw new Error("A view needs something to show.");
  const middleOf = (k: 0 | 1 | 2) => (Math.min(...points.map((point) => point[k])) + Math.max(...points.map((point) => point[k]))) / 2;
  let target: Vec3 = [middleOf(0), middleOf(1), middleOf(2)];
  let distance = 10;
  // Perspective moves the middle of the picture as the distance changes, so both are found together.
  for (let round = 0; round < 24; round++) {
    const seen = points.map((point) => {
      const d = add(point, target, -1);
      const depth = Math.max(distance - dot(d, back), 0.05);
      return { x: dot(d, right) / (depth * tan * aspect), y: dot(d, up) / (depth * tan) };
    });
    const [x0, x1] = [Math.min(...seen.map(({ x }) => x)), Math.max(...seen.map(({ x }) => x))];
    const [y0, y1] = [Math.min(...seen.map(({ y }) => y)), Math.max(...seen.map(({ y }) => y))];
    const fill = Math.max((x1 - x0) / 2 / free.x, (y1 - y0) / 2 / free.y);
    target = add(add(target, right, ((x0 + x1) / 2 - middle.x) * distance * tan * aspect), up, ((y0 + y1) / 2 - middle.y) * distance * tan);
    distance *= fill;
  }
  return { position: add(target, back, distance), target, fovDeg: view.fovDeg };
}

/** The court with a little of its run-off, up to the height a smash is met at. */
export const COURT_BOX: Box = {
  min: [-COURT.doublesHalfWidth - 0.66, -COURT.halfLength - 1.1, 0],
  max: [COURT.doublesHalfWidth + 0.66, COURT.halfLength + 1.1, 1.9],
};

/** The same with the ground a rally is played on behind the nearer baseline. */
export function rallyBox(side: SideId): Box {
  const [near, far] = [COURT.halfLength + 3, COURT.halfLength + 1.1];
  return { min: [COURT_BOX.min[0], side === "A" ? -near : -far, 0], max: [COURT_BOX.max[0], side === "A" ? far : near, COURT_BOX.max[2]] };
}

/** The same view seen by the pair on the other end. */
const from = (side: SideId, azimuthDeg: number) => (side === "A" ? azimuthDeg : azimuthDeg + 180);

export const VIEW_IDS = ["behind", "side", "top"] as const;
export type ViewId = (typeof VIEW_IDS)[number];

/** The three standing views of a box, from the end of the pair whose shots are shown. A raised one gives the far ground more room. */
export function standingView(id: ViewId, side: SideId, box: Box = COURT_BOX, raised = false): StageView {
  const subject = boxCorners(box);
  if (id === "top") return { azimuthDeg: from(side, 0), elevationDeg: 89.5, subject, fovDeg: 24 };
  if (id === "side") return { azimuthDeg: from(side, 72), elevationDeg: 17, subject, fovDeg: 30 };
  return { azimuthDeg: from(side, 0), elevationDeg: raised ? 38 : 24, subject, fovDeg: 34 };
}

/** A box around a point on the ground, for looking at one player. */
export function bodyBox([x, y]: readonly [number, number], reach = 1.15, height = 2.2): Box {
  return { min: [x - reach, y - reach, 0], max: [x + reach, y + reach, height] };
}
