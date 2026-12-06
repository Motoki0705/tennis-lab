/**
 * The frame of the pose view's 2D stand-in: the skeleton seen from behind
 * the player's end (A: from y < 0, B: from y > 0), so left and right match
 * the 3D "behind" views. Horizontal = court x (mirrored from B's end),
 * vertical = height. The frame covers every valid joint of every frame, so
 * the figure keeps its scale over time and a raised arm is never cut; its
 * heights are the 3D focus's (`poseHeightRange`), a foot below the ground
 * included.
 */
import type { CourtVec3 } from "./coords";
import type { CourtSide } from "./side";
import { type PoseSequence, poseHeightRange } from "./skeleton";

/** Room beside the joints (each side) and above the highest one, metres. */
const SIDE_MARGIN_M = 0.4;
const HEADROOM_M = 0.3;
/** Below the ground line (or the lowest joint, when one is below it), metres. */
const FOOT_ROOM_M = 0.1;
/** The smallest height shown, so a short sequence keeps a familiar scale. */
const MIN_HEIGHT_M = 2.2;

/** Horizontal position seen from behind `behind`'s end. */
export function backX(behind: CourtSide, p: CourtVec3): number {
  return behind === "A" ? p[0] : -p[0];
}

function extent(sequences: readonly PoseSequence[], behindOf: (s: PoseSequence) => CourtSide) {
  const heights = poseHeightRange(sequences);
  if (!heights) return null;
  let min = Infinity;
  let max = -Infinity;
  for (const s of sequences)
    for (const f of s.frames)
      for (const j of f.joints) {
        if (!j) continue;
        const x = backX(behindOf(s), j);
        min = Math.min(min, x);
        max = Math.max(max, x);
      }
  return { min, max, top: heights.high + HEADROOM_M, depth: FOOT_ROOM_M - heights.low };
}

/** The smallest frame (metres) shared by side-by-side back views, so their figures have one scale. */
export interface BackViewFrame {
  widthM: number;
  /** Above the ground line. */
  heightM: number;
  /** Below the ground line. */
  depthM: number;
}

/** A frame wide enough for the widest sequence (each seen from its own end), tall enough for the highest joint and deep enough for the lowest. */
export function backViewFrame(sequences: readonly PoseSequence[]): BackViewFrame {
  let widthM = 0;
  let heightM = MIN_HEIGHT_M;
  let depthM = FOOT_ROOM_M;
  for (const s of sequences) {
    const e = extent([s], (x) => x.side);
    if (!e) continue;
    widthM = Math.max(widthM, e.max - e.min + 2 * SIDE_MARGIN_M);
    heightM = Math.max(heightM, e.top);
    depthM = Math.max(depthM, e.depth);
  }
  return { widthM, heightM, depthM };
}

/** The SVG box (metres; y = −height, so up is up) of one back view: its joints centred, at least `frame` large. */
export function backViewBox(
  sequences: readonly PoseSequence[],
  behind: CourtSide,
  frame: BackViewFrame,
): { minX: number; minY: number; width: number; height: number } | null {
  const e = extent(sequences, () => behind);
  if (!e) return null;
  const width = Math.max(frame.widthM, e.max - e.min + 2 * SIDE_MARGIN_M);
  const height = Math.max(frame.heightM, e.top);
  const depth = Math.max(frame.depthM, e.depth);
  return { minX: (e.min + e.max) / 2 - width / 2, minY: -height, width, height: height + depth };
}
