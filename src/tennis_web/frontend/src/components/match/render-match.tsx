import "server-only";

import type { ReactNode } from "react";

import { withBackendFeedback } from "@/components/app/with-backend-feedback";
import type { EstimationMode, MatchDetail } from "@/lib/contract/types";
import type { MatchDetailView } from "@/lib/data";
import { loadMatch, loadMatchAnalysis, requestedMode, type MatchRoute } from "@/lib/data/load-match";
import { MatchHeader } from "./match-header";
import { MatchTabs } from "./match-tabs";

function MatchPage({ match, children }: { match: MatchDetail; children: ReactNode }) {
  return (
    <>
      <MatchHeader match={match} />
      <MatchTabs matchId={match.id} />
      {children}
    </>
  );
}

export function renderMatch(route: MatchRoute, view: MatchDetailView, render: (match: MatchDetail) => ReactNode) {
  return withBackendFeedback(async () => {
    const match = await loadMatch(route.params, view, await requestedMode(route));
    return <MatchPage match={match}>{render(match)}</MatchPage>;
  });
}

export function renderMatchAnalysis<T extends { generation: string }>(
  route: MatchRoute,
  view: MatchDetailView,
  read: (id: string, mode: EstimationMode) => Promise<T>,
  render: (match: MatchDetail, analysis: T) => ReactNode,
) {
  return withBackendFeedback(async () => {
    const { match, analysis } = await loadMatchAnalysis(route, view, read);
    return <MatchPage match={match}>{render(match, analysis)}</MatchPage>;
  });
}
