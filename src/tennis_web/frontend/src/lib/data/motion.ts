import "server-only";

import {
  checkPointMotion, checkShotMotions, MotionGenerationMismatch, type PointMotion, type ShotMotionSet,
} from "@/lib/contract/motion";
import type { ServerIdentity } from "@/lib/auth/token";
import { demoPointMotion, demoShotMotions } from "@/lib/demo/motion";

import { backend, BackendFailure, readBackend } from "./backend";
import { dataSourceKind } from "./settings";

/** What the motion routes answer: the motion, or the status that refuses it. */
export type MotionRead<T> = { motion: T } | { status: 401 | 403 | 404 };

/** The API's answer, or its refusal; the identity comes from the route, which has checked the account. */
async function read<T extends { generation: string }>(
  identity: ServerIdentity | null,
  request: (client: ReturnType<typeof backend>) => Promise<{ data?: T; error?: unknown; response: Response }>,
  demo: () => T | null,
  check: (motion: T) => void,
): Promise<MotionRead<T>> {
  let motion: T | null;
  if (dataSourceKind() === "api") {
    if (identity === null) throw new Error("Reading a motion from the API needs the account's identity.");
    const result = await request(backend(identity));
    const { status } = result.response;
    if (status === 401 || status === 403 || status === 404) return { status };
    motion = readBackend(result);
  } else {
    motion = demo();
  }
  if (motion === null) return { status: 404 };
  try {
    check(motion);
  } catch (error) {
    if (error instanceof MotionGenerationMismatch) throw new BackendFailure("stale");
    throw error;
  }
  return { motion };
}

/** Everyone's motion during one point. */
export function readPointMotion(identity: ServerIdentity | null, matchId: string, pointId: string, generation: string): Promise<MotionRead<PointMotion>> {
  return read<PointMotion>(
    identity,
    (client) => client.GET("/v0/matches/{id}/points/{point_id}/motion", {
      params: { path: { id: matchId, point_id: pointId }, query: { estimationMode: "best_estimate" } },
    }),
    () => demoPointMotion(matchId, pointId, "best_estimate"),
    (motion) => checkPointMotion(motion, pointId, generation),
  );
}

/** One player's motion around every contact of one stroke. */
export function readShotMotions(
  identity: ServerIdentity | null, matchId: string, playerId: string, stroke: ShotMotionSet["stroke"], generation: string,
): Promise<MotionRead<ShotMotionSet>> {
  return read<ShotMotionSet>(
    identity,
    (client) => client.GET("/v0/matches/{id}/shot-motions", {
      params: { path: { id: matchId }, query: { estimationMode: "best_estimate", playerId, stroke } },
    }),
    () => demoShotMotions(matchId, playerId, stroke, "best_estimate"),
    (motion) => checkShotMotions(motion, playerId, stroke, generation),
  );
}
