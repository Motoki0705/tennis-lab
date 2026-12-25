import type { Metadata } from "next";
import { Suspense } from "react";

import { MatchCards, MatchCardsLoading } from "@/components/app/match-cards";
import { withBackendFeedback } from "@/components/app/with-backend-feedback";
import { CourtBackdrop } from "@/components/court/court-backdrop";
import { DemoBanner } from "@/components/match/demo-banner";
import { listMatches } from "@/lib/data";
import { dataSourceKind } from "@/lib/data/settings";
import { matchCards } from "@/lib/navigation/match-groups";

export const metadata: Metadata = { title: "試合一覧" };

export default function MatchesPage() {
  return (
    <div className="relative isolate min-h-[calc(100svh-3.5rem)] overflow-hidden lg:min-h-svh">
      <CourtBackdrop className="-z-10" />
      <div className="mx-auto flex max-w-4xl flex-col gap-6 px-4 py-8 sm:px-8 lg:gap-8 lg:py-16">
        <div className="flex flex-col gap-2">
          <h1 className="text-2xl font-bold tracking-tight sm:text-3xl">試合を選んでください</h1>
          <p className="text-sm text-muted-foreground">打球とフォームを、3Dのコートで振り返れます。</p>
        </div>
        <Suspense fallback={<MatchCardsLoading />}><Matches /></Suspense>
        {dataSourceKind() === "demo" && <DemoBanner />}
      </div>
    </div>
  );
}

function Matches() {
  return withBackendFeedback(async () => <MatchCards matches={matchCards(await listMatches())} />);
}
