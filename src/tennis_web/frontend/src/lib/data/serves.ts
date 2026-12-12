import "server-only";

import { redirect } from "next/navigation";
import { cache } from "react";

import { matchBackend, requireApprovedAccount } from "@/lib/auth/access";
import type { EstimationMode, ServeAnalysis } from "@/lib/contract/types";
import { demoServeAnalysis } from "@/lib/demo/generate";

import { readBackend } from "./backend";
import { authRequired, dataSourceKind } from "./settings";

export const getServeAnalysis = cache(async (matchId: string, estimationMode: EstimationMode): Promise<ServeAnalysis> => {
  if (dataSourceKind() === "api") {
    const result = await (await matchBackend()).GET("/v0/matches/{id}/serves", {
      params: { path: { id: matchId }, query: { estimationMode } },
    });
    if (result.response.status === 401 || result.response.status === 403) redirect("/access");
    return readBackend(result);
  }
  if (authRequired()) await requireApprovedAccount();
  const analysis = demoServeAnalysis(matchId, estimationMode);
  if (analysis === null) throw new Error(`Demo match ${matchId} has no serve analysis.`);
  return analysis;
});
