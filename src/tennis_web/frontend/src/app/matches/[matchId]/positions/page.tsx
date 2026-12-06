import type { Metadata } from "next";
import { Suspense } from "react";

import { withBackendFeedback } from "@/components/app/with-backend-feedback";
import { renderMatch } from "@/components/match/render-match";
import { PositionScreen } from "@/components/positions/position-screen";
import { Skeleton } from "@/components/ui/skeleton";
import { matchesSubject, playerSubject, TEAM_SUBJECTS, type MetricSubject } from "@/lib/contract/metric-subject";
import { positionZoneTable } from "@/lib/contract/position-analysis";
import { POSITION_PHASES, type MatchDetail, type PositionPhase } from "@/lib/contract/types";
import { loadMatch } from "@/lib/data/load-match";
import { getPositionAnalysis } from "@/lib/data/positions";
import { authRequired } from "@/lib/data/settings";
import { positionViewData, sideLabelsOf, type PositionViewData } from "@/lib/viz3d/adapters";

export async function generateMetadata({ params }: PageProps<"/matches/[matchId]/positions">): Promise<Metadata> {
  if (authRequired()) return { title: "ポジショニング" };
  const match = await loadMatch(params);
  return { title: `${match.title} ポジショニング` };
}

export default function PositionsPage({ params }: PageProps<"/matches/[matchId]/positions">) {
  return renderMatch(params, (match) => (
    <div className="flex flex-col gap-4">
      <div>
        <h2 className="text-lg font-semibold">ポジショニング分析</h2>
        <p className="text-sm text-muted-foreground">得点したポイントと失点したポイントで、選手の立ち位置を比べます。</p>
      </div>
      <Suspense fallback={<Skeleton className="h-[36rem] w-full rounded-2xl" />}>
        <PositionsContent match={match} />
      </Suspense>
    </div>
  ));
}

function PositionsContent({ match }: { match: MatchDetail }) {
  return withBackendFeedback(async () => {
    const analysis = await getPositionAnalysis(match.id, match.source.generation);
    const zones = positionZoneTable(match, analysis);
    if (zones === null) {
      return (
        <p className="rounded-2xl border border-dashed bg-card p-6 text-sm text-muted-foreground">
          {analysis.unavailableReason === "reviewed_sequence_required"
            ? "ポジショニング分析には、確認済みの試合データが必要です。"
            : "この試合のポジショニング集計はまだ作られていません。"}
        </p>
      );
    }
    const subjects = [...TEAM_SUBJECTS, ...match.players.map(({ id }) => playerSubject(id))];
    const views = Object.fromEntries((["all", ...subjects] as const).map((subject) => [
      subject,
      Object.fromEntries(POSITION_PHASES.map((phase) => [
        phase,
        positionViewData(analysis.positions.filter((row) =>
          row.phase === phase && (subject === "all" || matchesSubject(subject, row.side, row.playerId))), match),
      ])),
    ])) as Record<"all" | MetricSubject, Record<PositionPhase, PositionViewData>>;
    return <PositionScreen matchId={match.id} views={views} zoneTable={zones}
      sideLabels={sideLabelsOf(match.sides)} players={match.players} />;
  });
}
