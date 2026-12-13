import "server-only";

import { notFound } from "next/navigation";

import type { EstimationMode, MatchDetail } from "@/lib/contract/types";
import { BackendFailure } from "./backend";
import { getMatch, type MatchDetailView } from "./index";

export type MatchRoute = Pick<PageProps<"/matches/[matchId]">, "params" | "searchParams">;

export async function requestedMode({ searchParams }: MatchRoute): Promise<EstimationMode> {
  const { estimationMode = "best_estimate" } = await searchParams;
  if (estimationMode !== "best_estimate" && estimationMode !== "strict") notFound();
  return estimationMode;
}

export async function loadMatch(
  params: MatchRoute["params"], view: MatchDetailView, mode: EstimationMode = "best_estimate",
): Promise<MatchDetail> {
  const { matchId } = await params;
  const match = await getMatch(matchId, view, mode);
  if (!match) notFound();
  const expected = match.bestEstimateAvailable ? mode : "strict";
  const reason = mode === expected ? null : "best_estimate_unavailable";
  if (match.source.estimationMode !== expected || match.source.fallbackReason !== reason) throw new BackendFailure("failed");
  return match;
}

export async function loadMatchAnalysis<T extends { generation: string }>(
  route: MatchRoute,
  view: MatchDetailView,
  read: (id: string, mode: EstimationMode) => Promise<T>,
) {
  const [{ matchId }, mode] = await Promise.all([route.params, requestedMode(route)]);
  const [detail, rows] = await Promise.allSettled([loadMatch(route.params, view, mode), read(matchId, mode)]);
  if (detail.status === "rejected") throw detail.reason;
  if (rows.status === "rejected") throw rows.reason;
  const match = detail.value;
  const analysis = rows.value;
  if (analysis.generation !== match.source.generation) throw new BackendFailure("stale");
  return { match, analysis };
}
