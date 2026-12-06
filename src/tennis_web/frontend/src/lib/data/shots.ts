import "server-only";

import { redirect } from "next/navigation";
import { cache } from "react";

import { requireApprovedAccount } from "@/lib/auth/access";
import { joinShotPages, type ShotAnalysis } from "@/lib/contract/shot-analysis";
import type { MatchDetail, ShotPage } from "@/lib/contract/types";
import { demoShotPage } from "@/lib/demo/generate";
import { backend, BackendFailure, readBackend } from "./backend";
import { authRequired, dataSourceKind } from "./settings";

/** The largest page `/shots` serves. */
const PAGE_SIZE = 500;

/**
 * Every analysed shot of a match. The rows must come from the same metrics
 * generation as the match detail, so the drawn shots and the rates beside
 * them agree.
 */
export const getShotAnalysis = cache(async (matchId: string, generation: MatchDetail["source"]["generation"]): Promise<ShotAnalysis> => {
  if (dataSourceKind() === "api") {
    const client = backend(await requireApprovedAccount());
    const read = async (offset: number): Promise<ShotPage> => {
      const result = await client.GET("/v0/matches/{id}/shots", {
        params: { path: { id: matchId }, query: { offset, limit: PAGE_SIZE } },
      });
      if (result.response.status === 401 || result.response.status === 403) redirect("/access");
      const page = readBackend(result);
      if (page.generation !== generation) throw new BackendFailure("stale");
      return page;
    };
    const first = await read(0);
    const rest = await Promise.all(
      Array.from({ length: Math.max(Math.ceil(first.total / PAGE_SIZE) - 1, 0) }, (_, i) => read((i + 1) * PAGE_SIZE)),
    );
    return joinShotPages([first, ...rest]);
  }
  if (authRequired()) await requireApprovedAccount();
  const page = demoShotPage(matchId);
  if (!page) throw new Error(`Demo match ${matchId} has no shot analysis.`);
  return joinShotPages([page]);
});
