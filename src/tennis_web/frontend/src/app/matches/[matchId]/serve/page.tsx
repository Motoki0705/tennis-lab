import type { Metadata } from "next";

import { withBackendFeedback } from "@/components/app/with-backend-feedback";
import { ServeScreen } from "@/components/serves/serve-screen";
import { checkServeAnalysis } from "@/lib/contract/serve-analysis";
import { loadMatchAnalysis, loadMatchSummary } from "@/lib/data/load-match";
import { getServeAnalysis } from "@/lib/data/serves";
import { authRequired } from "@/lib/data/settings";
import { serveItemsByTeam, sideLabelsOf } from "@/lib/viz3d/adapters";

export async function generateMetadata({ params }: PageProps<"/matches/[matchId]/serve">): Promise<Metadata> {
  if (authRequired()) return { title: "サーブ分析" };
  const match = await loadMatchSummary(params);
  return { title: `${match.title} サーブ分析` };
}

export default function ServePage({ params }: PageProps<"/matches/[matchId]/serve">) {
  return withBackendFeedback(async () => {
    const { match, analysis } = await loadMatchAnalysis(params, "serves", getServeAnalysis);
    const metrics = checkServeAnalysis(match, analysis);
    const serves = serveItemsByTeam(analysis.serves, match.points);
    return <ServeScreen matchId={match.id} sideLabels={sideLabelsOf(match.sides)} serves={serves} metrics={metrics} />;
  });
}
