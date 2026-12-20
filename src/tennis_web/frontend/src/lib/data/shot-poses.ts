import "server-only";

import { redirect } from "next/navigation";
import { cache } from "react";

import { matchBackend, requireApprovedAccount } from "@/lib/auth/access";
import {
  checkShotPoseDetail,
  loadShotPosePages,
  ShotPoseGenerationMismatch,
  type ShotPoseAnalysis,
  type ShotPoseDetail,
} from "@/lib/contract/shot-pose";
import type { EstimationMode } from "@/lib/contract/types";
import { demoShotPoseDetail, demoShotPosePage } from "@/lib/demo/shot-poses";

import { BackendFailure, readBackend } from "./backend";
import { authRequired, dataSourceKind } from "./settings";

function readFound<T>(result: { data?: T; error?: unknown; response: Response }): T | null {
  if (result.response.status === 401 || result.response.status === 403) redirect("/access");
  return result.response.status === 404 ? null : readBackend(result);
}

class MissingMatch extends Error {}

/**
 * Every shot pose row of a match with its whole-match summaries, or null for an
 * unknown match. Pass the match generation to bind the pages to the page's match.
 */
export const getShotPoseAnalysis = cache(async (
  matchId: string, estimationMode: EstimationMode, expectedGeneration?: string,
): Promise<ShotPoseAnalysis | null> => {
  try {
    if (dataSourceKind() === "api") {
      const client = await matchBackend();
      return await loadShotPosePages(expectedGeneration, async (offset, limit) => {
        const page = readFound(await client.GET("/v0/matches/{id}/shot-poses", {
          params: { path: { id: matchId }, query: { estimationMode, offset, limit } },
        }));
        if (page === null) throw new MissingMatch();
        return page;
      });
    }
    if (authRequired()) await requireApprovedAccount();
    return await loadShotPosePages(expectedGeneration, (offset, limit) => {
      const page = demoShotPosePage(matchId, offset, limit, estimationMode);
      if (!page) throw new MissingMatch();
      return page;
    });
  } catch (error) {
    if (error instanceof MissingMatch) return null;
    if (error instanceof ShotPoseGenerationMismatch) throw new BackendFailure("stale");
    throw error;
  }
});

/** One shot's posture and skeleton window in the court frame, or null for an unknown match or shot. */
export const getShotPoseDetail = cache(async (
  matchId: string, shotId: string, estimationMode: EstimationMode, expectedGeneration?: string,
): Promise<ShotPoseDetail | null> => {
  let detail: ShotPoseDetail | null;
  if (dataSourceKind() === "api") {
    detail = readFound(await (await matchBackend()).GET("/v0/matches/{id}/shot-poses/{shot_id}", {
      params: { path: { id: matchId, shot_id: shotId }, query: { estimationMode } },
    }));
  } else {
    if (authRequired()) await requireApprovedAccount();
    detail = demoShotPoseDetail(matchId, shotId, estimationMode);
  }
  if (detail === null) return null;
  try {
    checkShotPoseDetail(detail, expectedGeneration);
  } catch (error) {
    if (error instanceof ShotPoseGenerationMismatch) throw new BackendFailure("stale");
    throw error;
  }
  return detail;
});
