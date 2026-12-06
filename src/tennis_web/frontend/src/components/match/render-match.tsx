import "server-only";

import type { ReactNode } from "react";

import { withBackendFeedback } from "@/components/app/with-backend-feedback";
import type { MatchDetail } from "@/lib/contract/types";
import type { MatchDetailView } from "@/lib/data";
import { loadMatch, loadMatchAnalysis } from "@/lib/data/load-match";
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

export function renderMatch(params: Promise<{ matchId: string }>, view: MatchDetailView, render: (match: MatchDetail) => ReactNode) {
  return withBackendFeedback(async () => {
    const match = await loadMatch(params, view);
    return <MatchPage match={match}>{render(match)}</MatchPage>;
  });
}

export function renderMatchAnalysis<T extends { generation: string }>(
  params: Promise<{ matchId: string }>,
  view: MatchDetailView,
  read: (id: string) => Promise<T>,
  render: (match: MatchDetail, analysis: T) => ReactNode,
) {
  return withBackendFeedback(async () => {
    const { match, analysis } = await loadMatchAnalysis(params, view, read);
    return <MatchPage match={match}>{render(match, analysis)}</MatchPage>;
  });
}
