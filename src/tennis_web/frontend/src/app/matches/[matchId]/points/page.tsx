import type { Metadata } from "next";
import { Suspense } from "react";

import { renderMatch } from "@/components/match/render-match";
import { PointsExplorer } from "@/components/points/points-explorer";
import { Skeleton } from "@/components/ui/skeleton";
import { loadMatchSummary } from "@/lib/data/load-match";
import { authRequired } from "@/lib/data/settings";

export async function generateMetadata({ params }: PageProps<"/matches/[matchId]/points">): Promise<Metadata> {
  if (authRequired()) return { title: "ポイントと映像" };
  const match = await loadMatchSummary(params);
  return { title: `${match.title} ポイントと映像` };
}

export default function PointsPage({ params }: PageProps<"/matches/[matchId]/points">) {
  return renderMatch(params, "points", (match) => (
    <div className="flex flex-col gap-6">
      <div>
        <h2 className="text-lg font-semibold">ポイントを1つずつ見る</h2>
        <p className="text-sm text-muted-foreground">
          得点したペアや終わり方で絞り込み、ポイントを選ぶと映像と打球の流れを確認できます。
        </p>
      </div>
      <Suspense fallback={<Skeleton className="h-[36rem] w-full rounded-2xl" />}>
        <PointsExplorer matchId={match.id} sides={match.sides} points={match.points} />
      </Suspense>
    </div>
  ));
}
