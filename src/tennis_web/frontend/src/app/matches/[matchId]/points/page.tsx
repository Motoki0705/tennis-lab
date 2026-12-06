import type { Metadata } from "next";
import { Suspense } from "react";

import { withBackendFeedback } from "@/components/app/with-backend-feedback";
import { renderMatch } from "@/components/match/render-match";
import { PointsExplorer } from "@/components/points/points-explorer";
import { Skeleton } from "@/components/ui/skeleton";
import type { MatchDetail } from "@/lib/contract/types";
import { getPoint } from "@/lib/data";
import { loadMatch } from "@/lib/data/load-match";
import { authRequired } from "@/lib/data/settings";

export async function generateMetadata({ params }: PageProps<"/matches/[matchId]/points">): Promise<Metadata> {
  if (authRequired()) return { title: "ポイントと映像" };
  const match = await loadMatch(params);
  return { title: `${match.title} ポイントと映像` };
}

export default function PointsPage({ params, searchParams }: PageProps<"/matches/[matchId]/points">) {
  return renderMatch(params, (match) => (
    <div className="flex flex-col gap-6">
      <div>
        <h2 className="text-lg font-semibold">ポイントを1つずつ見る</h2>
        <p className="text-sm text-muted-foreground">
          得点したペアや終わり方で絞り込み、ポイントを選ぶと映像と打球の流れを確認できます。
        </p>
      </div>
      <Suspense fallback={<Skeleton className="h-[36rem] w-full rounded-2xl" />}>
        <PointSelection match={match} searchParams={searchParams} />
      </Suspense>
    </div>
  ));
}

function PointSelection({ match, searchParams }: {
  match: MatchDetail; searchParams: PageProps<"/matches/[matchId]/points">["searchParams"];
}) {
  return withBackendFeedback(async () => {
    const { point } = await searchParams;
    const selected = typeof point === "string" && match.points.some(({ id }) => id === point)
      ? await getPoint(match.id, point)
      : null;
    return <PointsExplorer matchId={match.id} sides={match.sides} points={match.points} selected={selected} />;
  });
}
