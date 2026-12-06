import "server-only";

import { redirect } from "next/navigation";

import { requireApprovedAccount } from "@/lib/auth/access";
import { checkServeAnalysis } from "@/lib/contract/serve-analysis";
import type { MatchDetail, ServeAnalysis } from "@/lib/contract/types";
import { demoServeAnalysis } from "@/lib/demo/generate";

import { backend, readBackend } from "./backend";
import { authRequired, dataSourceKind } from "./settings";

async function readServes(matchId: string): Promise<ServeAnalysis> {
  if (dataSourceKind() === "api") {
    const result = await backend(await requireApprovedAccount()).GET("/v0/matches/{id}/serves", {
      params: { path: { id: matchId } },
    });
    if (result.response.status === 401 || result.response.status === 403) redirect("/access");
    return readBackend(result);
  }
  if (authRequired()) await requireApprovedAccount();
  const analysis = demoServeAnalysis(matchId);
  if (analysis === null) throw new Error(`Demo match ${matchId} has no serve analysis.`);
  return analysis;
}

export async function loadServeAnalysis(match: MatchDetail) {
  const analysis = await readServes(match.id);
  return { rows: analysis.serves, metrics: checkServeAnalysis(match, analysis) };
}
