import "server-only";

import { redirect } from "next/navigation";
import { cache } from "react";

import { requireApprovedAccount } from "@/lib/auth/access";
import { loadPositionPages } from "@/lib/contract/position-analysis";
import type { MatchDetail, PositionPage } from "@/lib/contract/types";
import { demoPositionPage } from "@/lib/demo/generate";

import { fetchBackend, readBackend } from "./backend";
import { authRequired, dataSourceKind } from "./settings";

export const getPositionAnalysis = cache(async (matchId: string, generation: MatchDetail["source"]["generation"]) => {
  if (dataSourceKind() === "api") {
    const identity = await requireApprovedAccount();
    return loadPositionPages(generation, async (offset, limit) => {
      const response = await fetchBackend(
        `/v0/matches/${encodeURIComponent(matchId)}/positions?offset=${offset}&limit=${limit}`,
        identity,
      );
      if (response.status === 401 || response.status === 403) redirect("/access");
      return readBackend<PositionPage>(response);
    });
  }
  if (authRequired()) await requireApprovedAccount();
  return loadPositionPages(generation, (offset, limit) => {
    const page = demoPositionPage(matchId, offset, limit);
    if (!page) throw new Error(`Demo match ${matchId} is missing from the position data source.`);
    return page;
  });
});
