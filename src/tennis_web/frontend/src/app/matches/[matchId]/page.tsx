import type { Metadata } from "next";

import { MetricBoard } from "@/components/metrics/metric-board";
import { PlayerMetrics } from "@/components/metrics/player-metrics";
import { DemoBanner } from "@/components/match/demo-banner";
import { renderMatch } from "@/components/match/render-match";
import { GameFlow } from "@/components/summary/game-flow";
import { Insights } from "@/components/summary/insights";
import { PointEndings } from "@/components/summary/point-endings";
import { lossConflicts } from "@/lib/contract/statistics-copy";
import { loadMatch } from "@/lib/data/load-match";
import { authRequired } from "@/lib/data/settings";

export async function generateMetadata({ params }: PageProps<"/matches/[matchId]">): Promise<Metadata> {
  if (authRequired()) return { title: "試合まとめ" };
  const match = await loadMatch(params, "overview");
  return { title: `${match.title} まとめ` };
}

export default function MatchSummaryPage(route: PageProps<"/matches/[matchId]">) {
  return renderMatch(route, "overview", (match) => (
    <div className="flex flex-col gap-10">
      {match.isDemo && <DemoBanner />}
      <Insights matchId={match.id} sides={match.sides} insights={match.insights} />
      <GameFlow match={match} />
      <MetricBoard match={match} />
      <PlayerMetrics match={match} />
      <PointEndings sides={match.sides} endings={match.pointEndings} conflicts={lossConflicts(match.points)} />
    </div>
  ));
}
