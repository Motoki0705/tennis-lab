import "server-only";

import { notFound } from "next/navigation";

import { checkRowsAgainstCells, shotMetricTable, type ShotAnalysis, type ShotMetricTable } from "@/lib/contract/shot-analysis";
import { checkServeAnalysis } from "@/lib/contract/serve-analysis";
import type { PositionAnalysis } from "@/lib/contract/position-analysis";
import type { ShotPoseAnalysis } from "@/lib/contract/shot-pose";
import type { MatchDetail, ServeAnalysis } from "@/lib/contract/types";
import { BackendFailure } from "./backend";
import { getMatch } from "./index";
import { getPositionAnalysis } from "./positions";
import { getServeAnalysis } from "./serves";
import { getShotPoseAnalysis } from "./shot-poses";
import { getShotAnalysis } from "./shots";

/**
 * The match detail in the best estimate. A match without one comes back in
 * strict with its reason; anything else is a backend error.
 */
export async function loadMatch(matchId: string): Promise<MatchDetail> {
  const match = await getMatch(matchId, "full", "best_estimate");
  if (!match) notFound();
  const expected = match.bestEstimateAvailable ? "best_estimate" : "strict";
  const reason = match.bestEstimateAvailable ? null : "best_estimate_unavailable";
  if (match.source.estimationMode !== expected || match.source.fallbackReason !== reason) throw new BackendFailure("failed");
  return match;
}

export interface MatchAnalysisData {
  match: MatchDetail;
  shots: ShotAnalysis;
  /** Null for a generation without shot analysis. */
  shotTable: ShotMetricTable | null;
  serves: ServeAnalysis;
  positions: PositionAnalysis;
  shotPoses: ShotPoseAnalysis;
}

/**
 * Everything the match page shows, read once: the detail, every shot, every
 * serve, every position and every shot pose, all from the detail's generation. Rows that
 * disagree with the saved cells stop the page instead of contradicting it.
 */
export async function loadMatchAnalysis(matchId: string): Promise<MatchAnalysisData> {
  const [detail, shotRows, serveRows, positionRows, poseRows] = await Promise.allSettled([
    loadMatch(matchId),
    getShotAnalysis(matchId, "best_estimate"),
    getServeAnalysis(matchId, "best_estimate"),
    getPositionAnalysis(matchId, "best_estimate"),
    getShotPoseAnalysis(matchId, "best_estimate"),
  ]);
  for (const result of [detail, shotRows, serveRows, positionRows, poseRows]) {
    if (result.status === "rejected") throw result.reason;
  }
  const match = (detail as PromiseFulfilledResult<MatchDetail>).value;
  const shots = (shotRows as PromiseFulfilledResult<ShotAnalysis>).value;
  const serves = (serveRows as PromiseFulfilledResult<ServeAnalysis>).value;
  const positions = (positionRows as PromiseFulfilledResult<PositionAnalysis>).value;
  const shotPoses = (poseRows as PromiseFulfilledResult<ShotPoseAnalysis | null>).value;
  // The detail was found, so its shot poses must be too (an empty match still answers with a reason).
  if (shotPoses === null) throw new Error(`Match ${match.id} has no shot pose response.`);
  if ([shots, serves, positions, shotPoses].some(({ generation }) => generation !== match.source.generation)) throw new BackendFailure("stale");

  const pointIds = new Set(match.points.map(({ id }) => id));
  const unlinked = shots.shots.find((shot) => shot.pointId !== null && !pointIds.has(shot.pointId));
  if (unlinked) throw new Error(`Shot ${unlinked.id} refers to point ${unlinked.pointId}, which match ${match.id} does not list.`);
  const shotTable = shotMetricTable(match);
  if (shotTable !== null) checkRowsAgainstCells(shotTable, shots.shots);
  checkServeAnalysis(match, serves);
  return { match, shots, shotTable, serves, positions, shotPoses };
}
