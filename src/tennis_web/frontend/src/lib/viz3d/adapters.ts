/**
 * Adapters from API rows to the props of the 3D parts. The parts depend only
 * on their own prop types; these functions are the one place that knows the
 * API shape.
 *
 * `ShotTrajectory` and `TrajectoryPoint` copy the contract types of PR #3626
 * (#3590), which is not merged yet. When it merges, replace the copies with
 * imports from `contract/types.ts` (see the PR's "契約が決まったら合わせる箇所").
 */
import type { Shot } from "@/lib/contract/types";

import type { BounceMark, TrajectorySample } from "./trajectories";

/** `[t, x, y, z]`: seconds since the contact, metres in the court frame. */
export type TrajectoryPoint = [t: number, x: number, y: number, z: number];

export interface ShotTrajectory {
  version: "shot_trajectory.v1";
  coordinateSystem: "court_pair_a_negative_y";
  input: {
    sceneSchemaVersion: number;
    sceneSha256: string;
    geometryVersion: string;
    observationSha256: string | null;
  };
  sourceKind: "observed" | "estimated";
  /** Each run is continuous. */
  segments: TrajectoryPoint[][];
}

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
