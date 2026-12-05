/**
 * Camera views and the state a view shell hands to its 3D scene. No three.js
 * here, so the shells (and their tests) stay out of the 3D bundle.
 */
import type { CourtVec3 } from "./coords";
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

export interface CameraPose {
  position: CourtVec3;
  target: CourtVec3;
}

/** What the presets keep in view instead of the whole court (e.g. the players' bodies): a box in court metres. */
export interface ViewFocus {
  min: CourtVec3;
  max: CourtVec3;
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
 * The camera pose of a preset that keeps the court (or the focus) in view on
 * a canvas of this aspect. The look-at point slides along the ground towards
 * the camera when that lets the camera come closer (the near end looks larger
 * in perspective, so a centred target wastes the top of the view).
 */
export function presetPose(preset: ViewPreset, aspect: number, focus?: ViewFocus | null): CameraPose {
  const dir = PRESET_DIR[preset];
  if (focus && !(focus.min.every((v, i) => Number.isFinite(v) && v <= focus.max[i]) && focus.max.every(Number.isFinite))) {
    throw new Error("The focus box needs finite min <= max");
  }
  const base: CourtVec3 = focus
    ? [(focus.min[0] + focus.max[0]) / 2, (focus.min[1] + focus.max[1]) / 2, (focus.min[2] + focus.max[2]) / 2]
    : [0, 0, 0.6];
  const box = focus ?? COURT_BOX;
  const a = Math.max(aspect, 0.2);
  const ground = Math.hypot(dir[0], dir[1]);
  const slide: CourtVec3 = ground > 0.2 ? [dir[0] / ground, dir[1] / ground, 0] : [0, 0, 0];
  const reach = focus ? Math.max(focus.max[0] - focus.min[0], focus.max[1] - focus.min[1]) / 2 : 6;
  let best = { distance: Infinity, target: base };
  for (let k = -10; k <= 10; k++) {
    const s = (k / 10) * reach;
    const target: CourtVec3 = [base[0] + slide[0] * s, base[1] + slide[1] * s, base[2]];
    const distance = fitDistance(dir, target, box, CAMERA_FOV_DEG, a);
    if (distance < best.distance - 1e-9) best = { distance, target };
  }
  const distance = best.distance * 1.03;
  const target = best.target;
  return {
    position: [target[0] + dir[0] * distance, target[1] + dir[1] * distance, target[2] + dir[2] * distance],
    target,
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
