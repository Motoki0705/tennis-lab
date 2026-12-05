import type { Metadata } from "next";
import { ListChecks } from "lucide-react";

import { EmptyScreen } from "@/components/app/empty-screen";
import { OpenSidebarButton } from "@/components/app/app-shell";
import { DemoBanner } from "@/components/match/demo-banner";
import { dataSourceKind } from "@/lib/data/settings";

export const metadata: Metadata = { title: "試合一覧" };

export default function MatchesPage() {
  return (
    <EmptyScreen icon={ListChecks} title="試合を選んでください">
      <p className="text-sm text-muted-foreground">
        試合一覧から選ぶと、流れ・強みと課題・コートでの配球・各ポイントの映像を確認できます。
      </p>
      <OpenSidebarButton>試合一覧を開く</OpenSidebarButton>
      {dataSourceKind() === "demo" && <DemoBanner />}
    </EmptyScreen>
  );
}
