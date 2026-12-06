import "server-only";

import { redirect } from "next/navigation";
import { cache } from "react";

import { matchBackend, requireApprovedAccount } from "@/lib/auth/access";
import type { components } from "@/lib/contract/openapi.generated";
import type { MatchDetail, MatchSummary } from "@/lib/contract/types";
import { demoMatches } from "@/lib/demo/generate";
import { readBackend } from "./backend";
import { authRequired, dataSourceKind } from "./settings";

function summarize(match: MatchDetail): MatchSummary {
  return {
    id: match.id,
    title: match.title,
    playedOn: match.playedOn,
    importedAt: match.importedAt,
    venue: match.venue,
    sport: match.sport,
    format: match.format,
    sides: match.sides,
    players: match.players,
    pairs: match.pairs,
    result: match.result,
    coverage: match.coverage,
    source: match.source,
    metricsStatus: match.metricsStatus,
    isDemo: match.isDemo,
  };
}

export const listMatches = cache(async (): Promise<MatchSummary[]> => {
  if (dataSourceKind() === "api") {
    const result = await (await matchBackend()).GET("/v0/matches");
    if (result.response.status === 401 || result.response.status === 403) redirect("/access");
    return readBackend(result);
  }
  if (authRequired()) await requireApprovedAccount();
  return demoMatches().map(summarize);
});

export type MatchDetailView = components["schemas"]["MatchDetailView"];

function readMatch<T>(result: { data?: T; error?: unknown; response: Response }): T | null {
  if (result.response.status === 401 || result.response.status === 403) redirect("/access");
  return result.response.status === 404 ? null : readBackend(result);
}

export const getMatch = cache(async (id: string, view: MatchDetailView): Promise<MatchDetail | null> => {
  if (dataSourceKind() === "api") {
    return readMatch(await (await matchBackend()).GET("/v0/matches/{id}", {
      params: { path: { id }, query: { view } },
    }));
  }
  if (authRequired()) await requireApprovedAccount();
  return demoMatches().find((m) => m.id === id) ?? null;
});

export const getMatchSummary = cache(async (id: string): Promise<MatchSummary | null> => {
  if (dataSourceKind() === "api") {
    return readMatch(await (await matchBackend()).GET("/v0/matches/{id}/summary", { params: { path: { id } } }));
  }
  const match = await getMatch(id, "overview");
  return match === null ? null : summarize(match);
});

export function buildMatchIds(): string[] {
  // Cache Components needs a sample parameter to validate the route at build time.
  return dataSourceKind() === "demo" ? demoMatches().map((m) => m.id) : ["__build_sample__"];
}
