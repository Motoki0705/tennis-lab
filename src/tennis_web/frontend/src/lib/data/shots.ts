import "server-only";

import { redirect } from "next/navigation";
import { cache } from "react";

import { matchBackend, requireApprovedAccount } from "@/lib/auth/access";
import { joinShotPages, type ShotAnalysis } from "@/lib/contract/shot-analysis";
import type { EstimationMode, ShotPage } from "@/lib/contract/types";
import { demoShotPage } from "@/lib/demo/generate";
import { BackendFailure, readBackend } from "./backend";
import { authRequired, dataSourceKind } from "./settings";

/** The largest page `/shots` serves. */
const PAGE_SIZE = 500;

/**
 * Every analysed shot of a match, from one saved generation.
 */
export const getShotAnalysis = cache(async (matchId: string, estimationMode: EstimationMode): Promise<ShotAnalysis> => {
  if (dataSourceKind() === "api") {
    const client = await matchBackend();
    const read = async (offset: number): Promise<ShotPage> => {
      const result = await client.GET("/v0/matches/{id}/shots", {
        params: { path: { id: matchId }, query: { estimationMode, offset, limit: PAGE_SIZE } },
      });
      if (result.response.status === 401 || result.response.status === 403) redirect("/access");
      return readBackend(result);
    };
    const first = await read(0);
    const rest = await Promise.all(
      Array.from({ length: Math.max(Math.ceil(first.total / PAGE_SIZE) - 1, 0) }, (_, i) => read((i + 1) * PAGE_SIZE)),
    );
    if (rest.some((page) => page.generation !== first.generation)) throw new BackendFailure("stale");
    return joinShotPages([first, ...rest]);
  }
  if (authRequired()) await requireApprovedAccount();
  const page = demoShotPage(matchId, estimationMode);
  if (!page) throw new Error(`Demo match ${matchId} has no shot analysis.`);
  return joinShotPages([page]);
});
