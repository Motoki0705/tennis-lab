import type { Metadata } from "next";

import { renderMatch } from "@/components/match/render-match";
import { ServeScreen } from "@/components/serves/serve-screen";
import { loadMatch } from "@/lib/data/load-match";
import { loadServeAnalysis } from "@/lib/data/serves";
import { authRequired } from "@/lib/data/settings";
import { serveItemsByTeam } from "@/lib/viz3d/adapters";

export async function generateMetadata({ params }: PageProps<"/matches/[matchId]/serve">): Promise<Metadata> {
  if (authRequired()) return { title: "サーブ分析" };
  const match = await loadMatch(params);
  return { title: `${match.title} サーブ分析` };
}

export default function ServePage({ params }: PageProps<"/matches/[matchId]/serve">) {
  return renderMatch(params, async (match) => {
    const { rows, metrics } = await loadServeAnalysis(match);
    const serves = serveItemsByTeam(rows, match.points);
    return <ServeScreen matchId={match.id} sides={match.sides} players={match.players} serves={serves} metrics={metrics} />;
  });
}
