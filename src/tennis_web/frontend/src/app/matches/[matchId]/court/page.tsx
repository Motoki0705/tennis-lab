import type { Metadata } from "next";
import { Suspense } from "react";

import { CourtExplorer, type ExplorerShot } from "@/components/court/court-explorer";
import { renderMatch } from "@/components/match/render-match";
import { Skeleton } from "@/components/ui/skeleton";
import { loadMatch } from "@/lib/data/load-match";
import { authRequired } from "@/lib/data/settings";

export async function generateMetadata({ params }: PageProps<"/matches/[matchId]/court">): Promise<Metadata> {
  if (authRequired()) return { title: "コート分析" };
  const match = await loadMatch(params, "court");
  return { title: `${match.title} コート分析` };
}

export default function CourtPage({ params }: PageProps<"/matches/[matchId]/court">) {
  return renderMatch(params, "court", (match) => {
    const shots: ExplorerShot[] = match.points.flatMap((p) =>
      p.shots.map((s) => ({ ...s, pointId: p.id, pointIndex: p.index })),
    );
    return (
      <div className="flex flex-col gap-6">
        <div>
          <h2 className="text-lg font-semibold">コートで見る配球</h2>
          <p className="text-sm text-muted-foreground">
            選んだペアや選手の着地点と打点を、打球の向きが下から上になるように表示します。印を押すと、そのポイントへ移動できます。
          </p>
        </div>
        <Suspense fallback={<Skeleton className="h-[36rem] w-full rounded-2xl" />}>
          <CourtExplorer matchId={match.id} sides={match.sides} players={match.players} shots={shots}
            metricDefinitions={match.metricDefinitions.filter(({ id, scope }) => id.startsWith("conditional.") && scope !== "match")}
            metrics={match.metrics.filter(({ metricId, side, playerId }) => metricId.startsWith("conditional.") && (side !== null || playerId !== null))} />
        </Suspense>
      </div>
    );
  });
}
