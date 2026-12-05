import type { Metadata } from "next";

import { MatchCard } from "@/components/match/match-card";
import { DemoBanner } from "@/components/match/demo-banner";
import { listMatches } from "@/lib/data";

export const metadata: Metadata = { title: "試合一覧" };

export default async function MatchesPage() {
  const matches = await listMatches();
  return (
    <div className="mx-auto flex max-w-6xl flex-col gap-6 px-4 py-8 sm:px-6">
      <div className="flex flex-col gap-2">
        <h1 className="text-2xl font-bold tracking-tight sm:text-3xl">試合をふり返る</h1>
        <p className="text-sm text-muted-foreground">
          試合を選ぶと、流れ・強みと課題・コートでの配球・各ポイントの映像を確認できます。
        </p>
      </div>
      {matches.some((m) => m.isDemo) && <DemoBanner />}
      <ul className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {matches.map((m, i) => (
          <li key={m.id}>
            <MatchCard match={m} order={i} />
          </li>
        ))}
      </ul>
    </div>
  );
}
