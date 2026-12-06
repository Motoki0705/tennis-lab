import "server-only";

import { notFound } from "next/navigation";

import type { MatchDetail, MatchSummary } from "@/lib/contract/types";
import { BackendFailure } from "./backend";
import { getMatch, getMatchSummary, type MatchDetailView } from "./index";

export async function loadMatch(params: Promise<{ matchId: string }>, view: MatchDetailView): Promise<MatchDetail> {
  const { matchId } = await params;
  const match = await getMatch(matchId, view);
  if (!match) notFound();
  return match;
}

export async function loadMatchSummary(params: Promise<{ matchId: string }>): Promise<MatchSummary> {
  const { matchId } = await params;
  const match = await getMatchSummary(matchId);
  if (!match) notFound();
  return match;
}

export async function loadMatchAnalysis<T extends { generation: string }>(
  params: Promise<{ matchId: string }>,
  view: MatchDetailView,
  read: (id: string) => Promise<T>,
) {
  const { matchId } = await params;
  const [detail, rows] = await Promise.allSettled([loadMatch(params, view), read(matchId)]);
  if (detail.status === "rejected") throw detail.reason;
  if (rows.status === "rejected") throw rows.reason;
  const match = detail.value;
  const analysis = rows.value;
  if (analysis.generation !== match.source.generation) throw new BackendFailure("stale");
  return { match, analysis };
}
