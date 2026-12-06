import "server-only";

import { redirect } from "next/navigation";

import { requireApprovedAccount } from "@/lib/auth/access";
import { checkServeAnalysis } from "@/lib/contract/serve-analysis";
import type { MatchDetail, ServeAnalysis } from "@/lib/contract/types";
import { demoServeAnalysis } from "@/lib/demo/generate";

import { fetchBackend, readBackend } from "./backend";
import { authRequired, dataSourceKind } from "./settings";

async function readServes(matchId: string): Promise<ServeAnalysis> {
  if (dataSourceKind() === "api") {
    const response = await fetchBackend(`/v0/matches/${encodeURIComponent(matchId)}/serves`, await requireApprovedAccount());
    if (response.status === 401 || response.status === 403) redirect("/access");
    return readBackend<ServeAnalysis>(response);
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
