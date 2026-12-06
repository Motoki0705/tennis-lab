import type { Metadata } from "next";

import { renderMatch } from "@/components/match/render-match";
import { ShotScreenLoader } from "@/components/shots/shot-screen-loader";
import { StrokeAnalysis } from "@/components/shots/stroke-analysis";
import { loadMatch } from "@/lib/data/load-match";
import { authRequired } from "@/lib/data/settings";

export async function generateMetadata({ params }: PageProps<"/matches/[matchId]/strokes">): Promise<Metadata> {
  if (authRequired()) return { title: "ショット別" };
  const match = await loadMatch(params);
  return { title: `${match.title} ショット別` };
}

export default function StrokesPage({ params }: PageProps<"/matches/[matchId]/strokes">) {
  return renderMatch(params, (match) => (
    <div className="flex flex-col gap-6">
      <div>
        <h2 className="text-lg font-semibold">ショットの種類で比べる</h2>
        <p className="text-sm text-muted-foreground">
          フォア・バック・ボレー・スマッシュごとに、ミスの多さと内訳、ボールが落ちた場所、球速と打点の高さを並べます。種類を選ぶと、打球の通り道と1本ずつの映像へ進めます。
        </p>
      </div>
      <ShotScreenLoader match={match} screen={StrokeAnalysis} />
    </div>
  ));
}
