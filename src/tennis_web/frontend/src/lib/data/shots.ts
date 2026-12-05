import "server-only";

import { redirect } from "next/navigation";
import { cache } from "react";

import { requireApprovedAccount } from "@/lib/auth/access";
import { joinShotPages, type ShotAnalysis } from "@/lib/contract/shot-analysis";
import type { MatchDetail, ShotPage } from "@/lib/contract/types";
import { demoShotPage } from "@/lib/demo/generate";
import { fetchBackend, readBackend } from "./backend";
import { authRequired, dataSourceKind } from "./settings";

/** The largest page `/shots` serves. */
const PAGE_SIZE = 100;

/**
 * Every analysed shot of a match. The rows must come from the same metrics
 * generation as the match detail, so the drawn shots and the rates beside
 * them agree.
 */
export const getShotAnalysis = cache(async (matchId: string, generation: MatchDetail["source"]["generation"]): Promise<ShotAnalysis> => {
  if (dataSourceKind() === "api") {
    const identity = await requireApprovedAccount();
    const read = async (offset: number): Promise<ShotPage> => {
      const response = await fetchBackend(
        `/v0/matches/${encodeURIComponent(matchId)}/shots?offset=${offset}&limit=${PAGE_SIZE}`,
        identity,
      );
      if (response.status === 401 || response.status === 403) redirect("/access");
      return readBackend<ShotPage>(response);
    };
    const first = await read(0);
    const rest = await Promise.all(
      Array.from({ length: Math.max(Math.ceil(first.total / PAGE_SIZE) - 1, 0) }, (_, i) => read((i + 1) * PAGE_SIZE)),
    );
    const analysis = joinShotPages([first, ...rest]);
    if (analysis.generation !== generation) {
      throw new Error(`Shot rows of ${matchId} come from generation ${analysis.generation}, not ${generation}; reload the match.`);
    }
    return analysis;
  }
  if (authRequired()) await requireApprovedAccount();
  const page = demoShotPage(matchId);
  if (!page) throw new Error(`Demo match ${matchId} has no shot analysis.`);
  return joinShotPages([page]);
});
