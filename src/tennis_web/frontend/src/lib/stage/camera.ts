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
  /**
   * Degrees above the horizon, up to 90 (straight down). Higher up, the
   * subject is taller in the picture: of a lowest and a highest elevation, the
   * camera takes the one between them at which the subject fills the canvas in
   * both directions, or the end that comes closest to that.
   */
  elevationDeg: number | readonly [lowest: number, highest: number];
  /** Turns by a quarter on a canvas so much wider than high that the subject is then far larger: seen from above, a court lies down on a low one. */
  turns?: boolean;
  /** All of these points are in the picture. */
  subject: readonly Vec3[];
  fovDeg: number;
}

/** A view from one elevation, whatever the canvas. */
export interface FixedView extends StageView {
  elevationDeg: number;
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
export function viewAxes({ azimuthDeg, elevationDeg }: Pick<FixedView, "azimuthDeg" | "elevationDeg">): { back: Vec3; right: Vec3; up: Vec3 } {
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

/** How much nearer the camera must come for a view to turn. */
const WORTH_TURNING = 0.67;

/** The nearest camera of a view, its distance, and whether it is the height of the canvas that keeps it from coming closer. */
function nearest(view: FixedView, aspect: number, insets: Insets): { pose: CameraPose; away: number; low: boolean } {
  const { back, right, up } = viewAxes(view);
  const tan = Math.tan((view.fovDeg * RAD) / 2);
  const middleOf = (k: 0 | 1 | 2) => (Math.min(...view.subject.map((point) => point[k])) + Math.max(...view.subject.map((point) => point[k]))) / 2;
  const depth = dot([middleOf(0), middleOf(1), middleOf(2)], back);
  // A point is inside an edge of the picture where a sum of the camera's place across the view and its depth is
  // large enough, so in each direction the outermost point of either side sets how close it may come and where it then stands.
  const direction = (axis: Vec3, slope: number, from: number, to: number) => {
    const least = Math.max(...view.subject.map((point) => dot(point, axis) + to * slope * dot(point, back)));
    const most = Math.min(...view.subject.map((point) => dot(point, axis) + from * slope * dot(point, back)));
    return { nearest: (least - most) / ((to - from) * slope), at: (away: number) => (least - to * slope * away + most - from * slope * away) / 2 };
  };
  const across = direction(right, tan * aspect, 2 * insets.left - 1, 1 - 2 * insets.right);
  const upright = direction(up, tan, 2 * insets.bottom - 1, 1 - 2 * insets.top);
  const away = Math.max(across.nearest, upright.nearest);
  const target = add(add(add([0, 0, 0], right, across.at(away)), up, upright.at(away)), back, depth);
  return { pose: { position: add(target, back, away - depth), target, fovDeg: view.fovDeg }, away, low: upright.nearest > across.nearest };
}

/** The camera that shows the whole subject inside the uncovered part of a canvas of this aspect, as large as it fits. The insets are shares. */
export function fitView(view: StageView, aspect: number, insets: Insets = NO_INSETS): CameraPose {
  if (!(aspect > 0)) throw new Error(`A stage needs a positive aspect, not ${aspect}.`);
  if (!(insets.left + insets.right < 1 && insets.top + insets.bottom < 1)) throw new Error("The controls cover the whole stage.");
  if (view.subject.length === 0) throw new Error("A view needs something to show.");
  const { azimuthDeg, elevationDeg } = view;
  const at = (elevation: number, turned = false) => nearest({ ...view, azimuthDeg: azimuthDeg + (turned ? 90 : 0), elevationDeg: elevation }, aspect, insets);
  if (typeof elevationDeg === "number") {
    const [upright, turned] = [at(elevationDeg), at(elevationDeg, true)];
    return (view.turns && turned.away < upright.away * WORTH_TURNING ? turned : upright).pose;
  }
  let [lowest, highest] = elevationDeg;
  if (at(lowest).low) return at(lowest).pose;
  if (!at(highest).low) return at(highest).pose;
  for (let round = 0; round < 16; round++) {
    const middle = (lowest + highest) / 2;
    if (at(middle).low) highest = middle;
    else lowest = middle;
  }
  return at(lowest).pose;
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
  if (id === "top") return { azimuthDeg: from(side, 0), elevationDeg: 89.5, turns: true, subject, fovDeg: 24 };
  if (id === "side") return { azimuthDeg: from(side, 72), elevationDeg: [14, 28], subject, fovDeg: 30 };
  return { azimuthDeg: from(side, 0), elevationDeg: raised ? [26, 46] : [16, 36], subject, fovDeg: 34 };
}

/** A box around a point on the ground, for looking at one player. */
export function bodyBox([x, y]: readonly [number, number], reach = 1.15, height = 2.2): Box {
  return { min: [x - reach, y - reach, 0], max: [x + reach, y + reach, height] };
}
