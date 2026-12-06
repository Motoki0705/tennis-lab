import type { Metadata } from "next";

import { renderMatchAnalysis } from "@/components/match/render-match";
import { ServeScreen } from "@/components/serves/serve-screen";
import { checkServeAnalysis } from "@/lib/contract/serve-analysis";
import { loadMatch } from "@/lib/data/load-match";
import { getServeAnalysis } from "@/lib/data/serves";
import { authRequired } from "@/lib/data/settings";
import { serveItemsByTeam, sideLabelsOf } from "@/lib/viz3d/adapters";

export async function generateMetadata({ params }: PageProps<"/matches/[matchId]/serve">): Promise<Metadata> {
  if (authRequired()) return { title: "サーブ分析" };
  const match = await loadMatch(params, "serves");
  return { title: `${match.title} サーブ分析` };
}

export default function ServePage({ params }: PageProps<"/matches/[matchId]/serve">) {
  return renderMatchAnalysis(params, "serves", getServeAnalysis, (match, analysis) => {
    const metrics = checkServeAnalysis(match, analysis);
    const serves = serveItemsByTeam(analysis.serves, match.points);
    return <ServeScreen matchId={match.id} sideLabels={sideLabelsOf(match.sides)} serves={serves} metrics={metrics} />;
  });
}
