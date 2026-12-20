import type { Metadata } from "next";
import { Suspense } from "react";

import { withBackendFeedback } from "@/components/app/with-backend-feedback";
import { MatchAnalysis } from "@/components/analysis/match-analysis";
import { Skeleton } from "@/components/ui/skeleton";
import { buildAnalysisPage } from "@/lib/analysis/page-model";
import { loadMatch, loadMatchAnalysis } from "@/lib/data/load-match";
import { authRequired } from "@/lib/data/settings";

export async function generateMetadata({ params }: PageProps<"/matches/[matchId]">): Promise<Metadata> {
  if (authRequired()) return { title: "試合の振り返り" };
  const match = await loadMatch((await params).matchId);
  return { title: `${match.title} 振り返り` };
}

/**
 * The whole analysis of a match on one page. Everything is read on the
 * server once; the selected player (`?player=`) and the open point
 * (`?point=&shot=`) are applied in the browser without another request.
 */
export default function MatchPage({ params, searchParams }: PageProps<"/matches/[matchId]">) {
  return withBackendFeedback(async () => {
    const [{ matchId }] = await Promise.all([params, searchParams]);
    const { match, shots, shotTable, serves, positions, shotPoses } = await loadMatchAnalysis(matchId);
    const page = buildAnalysisPage({ match, shotRows: shots.shots, shotTable, serves, positions, shotPoses });
    return (
      <Suspense fallback={<Skeleton className="h-96 w-full rounded-2xl" />}>
        <MatchAnalysis page={page} protectedContent={authRequired()} />
      </Suspense>
    );
  });
}
