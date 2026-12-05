/**
 * Camera views and the state a view shell hands to its 3D scene. No three.js
 * here, so the shells (and their tests) stay out of the 3D bundle.
 */
import { type CourtVec3, type GroundRect, STAGE_EXTENT } from "./coords";
import type { BenchmarkSummary } from "./perf";

export type ViewPreset = "behind_a" | "behind_b" | "top" | "side";

export const VIEW_PRESETS: readonly { id: ViewPreset; label: string }[] = [
  { id: "behind_a", label: "A側の後ろ" },
  { id: "behind_b", label: "B側の後ろ" },
  { id: "top", label: "真上" },
  { id: "side", label: "横" },
];

/** Vertical field of view of every stage camera, degrees. */
export const CAMERA_FOV_DEG = 38;
/** Near clipping distance of every stage camera (metres). */
export const CAMERA_NEAR_M = 0.3;
/** Far clipping distance of every stage camera (metres), unless the orbit reaches farther (`orbitLimits`). */
export const CAMERA_FAR_M = 300;

/**
 * Where the orbit's centre may go (court frame): over the stage, from the
 * ground to 3 m. The orbit holds its centre inside, and the presets aim inside
 * too (`presetPose`), so holding it never moves a preset.
 */
export const ORBIT_TARGET_BOUNDS = {
  min: [-STAGE_EXTENT.halfWidth, -STAGE_EXTENT.halfLength, 0],
  max: [STAGE_EXTENT.halfWidth, STAGE_EXTENT.halfLength, 3],
} as const;

export function clampOrbitTarget(p: CourtVec3): CourtVec3 {
  const { min, max } = ORBIT_TARGET_BOUNDS;
  return [Math.min(Math.max(p[0], min[0]), max[0]), Math.min(Math.max(p[1], min[1]), max[1]), Math.min(Math.max(p[2], min[2]), max[2])];
}

/** The orbit's distance range from its centre (metres), before the presets widen it (`orbitLimits`). */
export const ORBIT_DISTANCE_M = { min: 2.5, max: 70 } as const;

/** Height up to which a far plane keeps the ground's air drawn (a high lob), with the focus (`orbitLimits`). */
const SKY_M = 12;

/** Directions from the target to the camera (court frame). */
const PRESET_DIR: Record<ViewPreset, CourtVec3> = {
  behind_a: unit([0, -0.86, 0.5]),
  behind_b: unit([0, 0.86, 0.5]),
  // A hair off the pole so the orbit keeps a defined "up": pair A at the bottom, like the 2D map.
  top: unit([0, -0.012, 1]),
  side: unit([0.94, 0, 0.34]),
};

/** What the court presets keep in view: the court, the serve area behind the baselines and lobs. */
const COURT_BOX = { min: [-6.2, -13.2, 0], max: [6.2, 13.2, 3] } as const;
/** The court presets look at this point, slid at most `COURT_REACH_M` towards the camera (the play is near the ground). */
const COURT_AIM: CourtVec3 = [0, 0, 0.6];
const COURT_REACH_M = 6;

export interface CameraPose {
  position: CourtVec3;
  target: CourtVec3;
}

/**
 * What the presets keep in view, a box in court metres. `court`: the court
 * with what is drawn on it (`courtFocus`), aimed low like the court alone.
 * `subject`: a box around a subject instead of the court (e.g. the players'
 * bodies), aimed at its centre.
 */
export interface ViewFocus {
  kind: "court" | "subject";
  min: CourtVec3;
  max: CourtVec3;
}

/**
 * The court widened to hold every point (`null` points, e.g. invalid input,
 * are a caller error): what a court part's presets frame, so nothing it can
 * draw (a lob, a player behind the baseline) is cut off.
 */
export function courtFocus(points: Iterable<CourtVec3>): ViewFocus {
  const min: [number, number, number] = [...COURT_BOX.min];
  const max: [number, number, number] = [...COURT_BOX.max];
  for (const p of points) {
    if (!p.every(Number.isFinite)) throw new Error(`A point to frame is not finite: ${p}`);
    for (let k = 0; k < 3; k++) {
      min[k] = Math.min(min[k], p[k]);
      max[k] = Math.max(max[k], p[k]);
    }
  }
  return { kind: "court", min, max };
}

/**
 * The smallest camera distance along `dir` at which every corner of the box
 * is inside the view (perspective camera looking at `target`).
 */
export function fitDistance(
  dir: CourtVec3,
  target: CourtVec3,
  box: { min: readonly number[]; max: readonly number[] },
  fovDeg: number,
  aspect: number,
): number {
  const tanV = Math.tan((fovDeg * Math.PI) / 360);
  const tanH = tanV * aspect;
  // Camera basis: forward = -dir, right = forward × up(z), up = right × forward.
  const f: CourtVec3 = [-dir[0], -dir[1], -dir[2]];
  let r: CourtVec3 = [f[1], -f[0], 0];
  const rn = Math.hypot(r[0], r[1]);
  r = rn < 1e-6 ? [1, 0, 0] : [r[0] / rn, r[1] / rn, 0];
  const u: CourtVec3 = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
  let d = 0;
  for (const x of [box.min[0], box.max[0]])
    for (const y of [box.min[1], box.max[1]])
      for (const z of [box.min[2], box.max[2]]) {
        const v: CourtVec3 = [x - target[0], y - target[1], z - target[2]];
        const along = v[0] * dir[0] + v[1] * dir[1] + v[2] * dir[2];
        const sx = Math.abs(v[0] * r[0] + v[1] * r[1] + v[2] * r[2]);
        const sy = Math.abs(v[0] * u[0] + v[1] * u[1] + v[2] * u[2]);
        d = Math.max(d, along + sx / tanH, along + sy / tanV);
      }
  return d;
}

/**
 * The camera pose of a preset that keeps the focus (by default the court) in
 * view on a canvas of this aspect. The look-at point slides along the ground
 * towards the camera when that lets the camera come closer (the near end
 * looks larger in perspective, so a centred target wastes the top of the view).
 */
export function presetPose(preset: ViewPreset, aspect: number, focus?: ViewFocus | null): CameraPose {
  const dir = PRESET_DIR[preset];
  if (!(Number.isFinite(aspect) && aspect > 0)) throw new Error(`The aspect must be positive (got ${aspect})`);
  const box = focus ?? courtFocus([]);
  if (!(box.min.every((v, i) => Number.isFinite(v) && v <= box.max[i]) && box.max.every(Number.isFinite))) {
    throw new Error("The focus box needs finite min <= max");
  }
  const court = box.kind === "court";
  const base: CourtVec3 = court ? COURT_AIM : [(box.min[0] + box.max[0]) / 2, (box.min[1] + box.max[1]) / 2, (box.min[2] + box.max[2]) / 2];
  const ground = Math.hypot(dir[0], dir[1]);
  const slide: CourtVec3 = ground > 0.2 ? [dir[0] / ground, dir[1] / ground, 0] : [0, 0, 0];
  const reach = court ? COURT_REACH_M : Math.max(box.max[0] - box.min[0], box.max[1] - box.min[1]) / 2;
  let best = { distance: Infinity, target: base };
  for (let k = -10; k <= 10; k++) {
    const s = (k / 10) * reach;
    const target = clampOrbitTarget([base[0] + slide[0] * s, base[1] + slide[1] * s, base[2]]);
    const distance = fitDistance(dir, target, box, CAMERA_FOV_DEG, aspect);
    if (distance < best.distance - 1e-9) best = { distance, target };
  }
  const distance = best.distance * 1.03;
  const target = best.target;
  return {
    position: [target[0] + dir[0] * distance, target[1] + dir[1] * distance, target[2] + dir[2] * distance],
    target,
  };
}

/** How far a pose's camera stands from what it looks at. */
export function poseDistance(pose: CameraPose): number {
  return Math.hypot(pose.position[0] - pose.target[0], pose.position[1] - pose.target[1], pose.position[2] - pose.target[2]);
}

export interface OrbitLimits {
  minDistance: number;
  maxDistance: number;
  /** Far clipping distance: everything on the stage stays drawn with the camera at `maxDistance`. */
  far: number;
}

/**
 * The orbit's limits on a canvas (panel) of this aspect, from the same
 * computation as the presets (`presetPose`): the usual distance range,
 * widened to every preset's distance, so the orbit never pulls a preset in
 * (cutting off what it fits) or pushes it out; and a far plane beyond the
 * farthest distance plus the drawn ground (`CourtFrame.ground`, which holds
 * the stage) and the focus.
 */
export function orbitLimits(aspect: number, focus: ViewFocus | null, ground: GroundRect): OrbitLimits {
  const { min: tMin, max: tMax } = ORBIT_TARGET_BOUNDS;
  if (!(ground.minX <= tMin[0] && ground.maxX >= tMax[0] && ground.minY <= tMin[1] && ground.maxY >= tMax[1])) {
    throw new Error("The ground must hold the stage (build it with courtFrame)");
  }
  const distances = VIEW_PRESETS.map(({ id }) => poseDistance(presetPose(id, aspect, focus)));
  const maxDistance = Math.max(ORBIT_DISTANCE_M.max, ...distances);
  // The orbit's centre stays on the stage, inside this box, so nothing drawn (the ground, its air, the focus) is farther from the camera than this.
  const box = focus ?? courtFocus([]);
  const drawn = { min: [ground.minX, ground.minY, 0], max: [ground.maxX, ground.maxY, SKY_M] };
  const reach = Math.hypot(...[0, 1, 2].map((k) => Math.max(drawn.max[k], box.max[k]) - Math.min(drawn.min[k], box.min[k])));
  return {
    minDistance: Math.min(ORBIT_DISTANCE_M.min, ...distances),
    maxDistance,
    far: Math.max(CAMERA_FAR_M, maxDistance + reach),
  };
}

function unit(v: CourtVec3): CourtVec3 {
  const n = Math.hypot(v[0], v[1], v[2]);
  return [v[0] / n, v[1] / n, v[2] / n];
}

/** Why a view shows its 2D stand-in instead of the 3D scene. */
export type FallbackReason = "no_webgl" | "context_lost" | "load_failed";

/** Why the 2D stand-in is shown; `standIn` names it, e.g. "上から見た図". */
export function fallbackMessage(reason: FallbackReason, standIn: string): string {
  switch (reason) {
    case "no_webgl":
      return `この端末・ブラウザでは3D表示（WebGL）を使えないため、${standIn}で表示しています。`;
    case "context_lost":
      return `3D表示が止まったため、${standIn}に切り替えました。ページを読み直すと3Dに戻せます。`;
    case "load_failed":
      return `3D表示を読み込めなかったため、${standIn}で表示しています。`;
  }
}

export interface RenderStats {
  /** Draw calls and triangles of the last rendered frame. */
  calls: number;
  triangles: number;
}

/** What the shell passes to every 3D scene. */
export interface FrameState {
  view: ViewPreset;
  /** Changes whenever a preset button is pressed, so pressing the same preset again re-applies it. */
  viewNonce: number;
  focus: ViewFocus | null;
  /** The ground drawn under the scene (`CourtFrame.ground`; the stage unless the data reaches beyond it). */
  ground: GroundRect;
  /** Orbit and pinch respond. Off on touch screens until the user turns it on, so the page scrolls. */
  interactive: boolean;
  /** Mouse-wheel zoom responds (only after a click inside the canvas, so the page scroll is not captured). */
  wheelZoom: boolean;
  reducedMotion: boolean;
  /** The canvas is on screen; off-screen canvases do not draw. */
  visible: boolean;
  coarsePointer: boolean;
  /** Increments to start a 4-second orbit that measures the frame rate. */
  benchmarkNonce: number;
  onReady: () => void;
  onContextLost: () => void;
  onStats: (stats: RenderStats) => void;
  onBenchmark: (summary: BenchmarkSummary | null) => void;
}
