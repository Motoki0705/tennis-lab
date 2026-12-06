import "server-only";

import { redirect } from "next/navigation";
import { cache } from "react";

import { requireApprovedAccount } from "@/lib/auth/access";
import type { MatchDetail, MatchSummary, Point } from "@/lib/contract/types";
import { demoMatches } from "@/lib/demo/generate";
import { backend, readBackend } from "./backend";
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

export async function listMatches(): Promise<MatchSummary[]> {
  if (dataSourceKind() === "api") {
    const result = await backend(await requireApprovedAccount()).GET("/v0/matches");
    if (result.response.status === 401 || result.response.status === 403) redirect("/access");
    return readBackend(result);
  }
  if (authRequired()) await requireApprovedAccount();
  return demoMatches().map(summarize);
}

export const getMatch = cache(async (id: string): Promise<MatchDetail | null> => {
  if (dataSourceKind() === "api") {
    const result = await backend(await requireApprovedAccount()).GET("/v0/matches/{id}", { params: { path: { id } } });
    if (result.response.status === 401 || result.response.status === 403) redirect("/access");
    return result.response.status === 404 ? null : readBackend(result);
  }
  if (authRequired()) await requireApprovedAccount();
  return demoMatches().find((m) => m.id === id) ?? null;
});

export async function getPoint(id: string, pointId: string): Promise<Point | null> {
  if (dataSourceKind() === "api") {
    const result = await backend(await requireApprovedAccount()).GET("/v0/matches/{id}/points/{point_id}", {
      params: { path: { id, point_id: pointId } },
    });
    if (result.response.status === 401 || result.response.status === 403) redirect("/access");
    return result.response.status === 404 ? null : readBackend(result);
  }
  const match = await getMatch(id);
  return match?.points.find((point) => point.id === pointId) ?? null;
}

export function buildMatchIds(): string[] {
  // Cache Components needs a sample parameter to validate the route at build time.
  return dataSourceKind() === "demo" ? demoMatches().map((m) => m.id) : ["__build_sample__"];
}
