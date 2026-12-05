/**
 * How a bounce mark shows the two independent facts of a landing (#3590
 * returns them separately, so an observed landing can have no call): where
 * the position came from, as the fill (observed = filled, estimated = ring),
 * and the in/out call, as the shape and colour (in = circle in the line's
 * colour, out = square in the out colour, unknown = grey diamond). The 3D
 * layer, the 2D map and the legend all use this one rule.
 */
import { NEUTRAL, OUT_MARK } from "./palette";
import type { BounceCall, BounceMark } from "./trajectories";

export type LandingShape = "circle" | "square" | "diamond";

export interface LandingMarkStyle {
  shape: LandingShape;
  /** Observed: filled. Estimated: an outline (ring) only. */
  filled: boolean;
  /** The colour: the trajectory's own (`null`) or a fixed one for the call. */
  color: string | null;
}

export const LANDING_CALL: Record<BounceCall, { shape: LandingShape; color: string | null; label: string }> = {
  in: { shape: "circle", color: null, label: "イン" },
  out: { shape: "square", color: OUT_MARK, label: "アウト" },
  unknown: { shape: "diamond", color: NEUTRAL, label: "判定不明" },
};

export const LANDING_SOURCE_LABEL: Record<BounceMark["source"], string> = {
  observed: "観測",
  estimated: "推定",
};

export function landingMark(bounce: BounceMark): LandingMarkStyle {
  const call = LANDING_CALL[bounce.call];
  return { shape: call.shape, filled: bounce.source === "observed", color: call.color };
}
