import "server-only";

import { redirect } from "next/navigation";
import { cache } from "react";

import { requireApprovedAccount } from "@/lib/auth/access";
import type { MatchDetail, MatchSummary } from "@/lib/contract/types";
import { demoMatches } from "@/lib/demo/generate";
import { fetchBackend, readBackend } from "./backend";
import { authRequired, dataSourceKind } from "./settings";

function summarize(match: MatchDetail): MatchSummary {
  return {
    id: match.id,
    title: match.title,
    playedOn: match.playedOn,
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

export async function listMatches(): Promise<MatchSummary[]> {
  if (dataSourceKind() === "api") {
    const response = await fetchBackend("/v0/matches", await requireApprovedAccount());
    if (response.status === 401 || response.status === 403) redirect("/access");
    return readBackend<MatchSummary[]>(response);
  }
  if (authRequired()) await requireApprovedAccount();
  return demoMatches()
    .map(summarize)
    .sort((a, b) => (b.playedOn ?? "").localeCompare(a.playedOn ?? ""));
}

export const getMatch = cache(async (id: string): Promise<MatchDetail | null> => {
  if (dataSourceKind() === "api") {
    const response = await fetchBackend(`/v0/matches/${encodeURIComponent(id)}`, await requireApprovedAccount());
    if (response.status === 401 || response.status === 403) redirect("/access");
    return response.status === 404 ? null : readBackend<MatchDetail>(response);
  }
  if (authRequired()) await requireApprovedAccount();
  return demoMatches().find((m) => m.id === id) ?? null;
});

export function buildMatchIds(): string[] {
  // Cache Components needs a sample parameter to validate the route at build time.
  return dataSourceKind() === "demo" ? demoMatches().map((m) => m.id) : ["__build_sample__"];
}
