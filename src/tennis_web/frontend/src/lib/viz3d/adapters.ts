/**
 * Adapters from API rows to the props of the 3D parts. The parts depend only
 * on their own prop types; these functions are the one place that knows the
 * API shape (`contract/types.ts`).
 */
import type { Shot, ShotTrajectory, SideId } from "@/lib/contract/types";

import type { PositionQuality } from "./positions";
import type { CourtSide } from "./side";
import type { BounceMark, TrajectorySample } from "./trajectories";

export const TRAJECTORY_SOURCE_LABEL: Record<ShotTrajectory["sourceKind"], string> = {
  observed: "観測",
  estimated: "推定",
};

/** The pieces of a `shot_trajectory.v1`. Refuses any other version or frame instead of guessing. */
export function trajectorySegments(trajectory: ShotTrajectory): TrajectorySample[][] {
  if (trajectory.version !== "shot_trajectory.v1") {
    throw new Error(`Unsupported trajectory version ${JSON.stringify(trajectory.version)}`);
  }
  if (trajectory.coordinateSystem !== "court_pair_a_negative_y") {
    throw new Error(`Unsupported coordinate system ${JSON.stringify(trajectory.coordinateSystem)}`);
  }
  return trajectory.segments;
}

/** The bounce mark from a shot row's `landing` (#3590 uses the same field for the bounce). */
export function bounceFromLanding(landing: Shot["landing"]): BounceMark | null {
  return landing ? { x: landing.x, y: landing.y, call: landing.call, source: landing.source } : null;
}

/** The parts' side for an API pair id (pair A is the end at y < 0 in both). */
export function courtSide(side: SideId): CourtSide {
  switch (side) {
    case "A":
      return "A";
    case "B":
      return "B";
  }
}

/** Pair labels keyed by the parts' sides. Throws unless the match has exactly pairs A and B. */
export function sideLabelsOf(sides: readonly { id: SideId; label: string }[]): Record<CourtSide, string> {
  const a = sides.filter((s) => s.id === "A");
  const b = sides.filter((s) => s.id === "B");
  if (sides.length !== 2 || a.length !== 1 || b.length !== 1) {
    throw new Error(`Expected pairs A and B, got ${JSON.stringify(sides.map((s) => s.id))}`);
  }
  return { [courtSide(a[0].id)]: a[0].label, [courtSide(b[0].id)]: b[0].label } as Record<CourtSide, string>;
}

/** A position row's `quality.observed` (#3611): `null` means the row does not say, a state of its own. */
export function positionQuality(observed: boolean | null): PositionQuality {
  if (observed === null) return "unknown";
  return observed ? "observed" : "estimated";
}
