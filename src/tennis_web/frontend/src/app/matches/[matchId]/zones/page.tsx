import type { Metadata } from "next";

import { renderMatch } from "@/components/match/render-match";
import { ShotScreenLoader } from "@/components/shots/shot-screen-loader";
import { ZoneAnalysis } from "@/components/shots/zone-analysis";
import { loadMatch } from "@/lib/data/load-match";
import { authRequired } from "@/lib/data/settings";

export async function generateMetadata({ params }: PageProps<"/matches/[matchId]/zones">): Promise<Metadata> {
  if (authRequired()) return { title: "エリア別" };
  const match = await loadMatch(params);
  return { title: `${match.title} エリア別` };
}

export default function ZonesPage({ params }: PageProps<"/matches/[matchId]/zones">) {
  return renderMatch(params, (match) => (
    <div className="flex flex-col gap-6">
      <div>
        <h2 className="text-lg font-semibold">打った場所で比べる</h2>
        <p className="text-sm text-muted-foreground">
          ネットからの距離でコートを5つのエリアに分け、どこから打ったときにミスが多いか、ボールがどこへ飛んだかを見ます。
        </p>
      </div>
      <ShotScreenLoader match={match} screen={ZoneAnalysis} />
    </div>
  ));
}
