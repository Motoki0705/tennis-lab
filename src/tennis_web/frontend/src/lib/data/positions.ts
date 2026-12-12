import "server-only";

import { redirect } from "next/navigation";
import { cache } from "react";

import { matchBackend, requireApprovedAccount } from "@/lib/auth/access";
import { loadPositionPages, PositionGenerationMismatch } from "@/lib/contract/position-analysis";
import type { EstimationMode } from "@/lib/contract/types";
import { demoPositionPage } from "@/lib/demo/generate";

import { BackendFailure, readBackend } from "./backend";
import { authRequired, dataSourceKind } from "./settings";

export const getPositionAnalysis = cache(async (matchId: string, estimationMode: EstimationMode) => {
  if (dataSourceKind() === "api") {
    const client = await matchBackend();
    try {
      return await loadPositionPages(undefined, async (offset, limit) => {
        const result = await client.GET("/v0/matches/{id}/positions", {
          params: { path: { id: matchId }, query: { estimationMode, offset, limit } },
        });
        if (result.response.status === 401 || result.response.status === 403) redirect("/access");
        return readBackend(result);
      });
    } catch (error) {
      if (error instanceof PositionGenerationMismatch) throw new BackendFailure("stale");
      throw error;
    }
  }
  if (authRequired()) await requireApprovedAccount();
  return loadPositionPages(undefined, (offset, limit) => {
    const page = demoPositionPage(matchId, offset, limit, estimationMode);
    if (!page) throw new Error(`Demo match ${matchId} is missing from the position data source.`);
    return page;
  });
});
