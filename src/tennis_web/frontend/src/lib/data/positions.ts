import "server-only";

import { redirect } from "next/navigation";
import { cache } from "react";

import { requireApprovedAccount } from "@/lib/auth/access";
import { loadPositionPages, PositionGenerationMismatch } from "@/lib/contract/position-analysis";
import type { MatchDetail } from "@/lib/contract/types";
import { demoPositionPage } from "@/lib/demo/generate";

import { backend, BackendFailure, readBackend } from "./backend";
import { authRequired, dataSourceKind } from "./settings";

export const getPositionAnalysis = cache(async (matchId: string, generation: MatchDetail["source"]["generation"]) => {
  if (dataSourceKind() === "api") {
    const client = backend(await requireApprovedAccount());
    try {
      return await loadPositionPages(generation, async (offset, limit) => {
        const result = await client.GET("/v0/matches/{id}/positions", {
          params: { path: { id: matchId }, query: { offset, limit } },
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
  return loadPositionPages(generation, (offset, limit) => {
    const page = demoPositionPage(matchId, offset, limit);
    if (!page) throw new Error(`Demo match ${matchId} is missing from the position data source.`);
    return page;
  });
});
