"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";

import { Segmented } from "@/components/controls/segmented";
import { ServeView } from "@/components/viz3d/serve-view";
import type { ServeMetricTable } from "@/lib/contract/serve-analysis";
import type { SideId } from "@/lib/contract/types";
import type { ServeAnalysisItem } from "@/lib/viz3d/adapters";

import { pointPath, ServeList } from "./serve-list";
import { ServeStatistics } from "./serve-statistics";

export function ServeScreen({ matchId, sideLabels, serves, metrics }: {
  matchId: string;
  sideLabels: Record<SideId, string>;
  serves: Record<SideId | "unknown", readonly ServeAnalysisItem[]>;
  metrics: ServeMetricTable | null;
}) {
  const router = useRouter();
  const [server, setServer] = useState<SideId>("A");
  const attempts = serves[server];
  return (
    <div className="flex min-w-0 flex-col gap-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <h2 className="text-lg font-semibold">サーブ分析</h2>
        <Segmented
          label="サーブしたペア"
          value={server}
          options={[["A", sideLabels.A], ["B", sideLabels.B]]}
          onChange={setServer}
        />
      </div>
      <ServeStatistics matchId={matchId} groups={metrics?.[server] ?? null} serves={attempts} />
      <section className="flex min-w-0 flex-col gap-3 rounded-2xl border bg-card p-3 sm:p-5" aria-labelledby="serve-trajectory-heading">
        <div>
          <h3 id="serve-trajectory-heading" className="text-base font-semibold">サーブの軌道</h3>
          <p className="text-sm text-muted-foreground">第1・第2で軌道を絞り込み、サーブを選ぶとポイントを開けます。</p>
        </div>
        {attempts.length > 0 ? (
          <ServeView
            key={server}
            title={`${sideLabels[server]}のサーブの軌道`}
            serves={attempts}
            serverSide={server}
            onOpenPoint={(pointId) => router.push(pointPath(matchId, pointId))}
          />
        ) : <p className="text-sm text-muted-foreground">このペアのサーブの記録がありません。</p>}
        {attempts.length > 0 && (
          <details className="rounded-lg border">
            <summary className="cursor-pointer px-3 py-2 text-sm font-medium">サーブ一覧（{attempts.length}本）</summary>
            <ServeList serves={attempts} matchId={matchId} />
          </details>
        )}
        {serves.unknown.length > 0 && (
          <details className="rounded-lg border">
            <summary className="cursor-pointer px-3 py-2 text-sm font-medium">ペアが不明なサーブ（{serves.unknown.length}本）</summary>
            <ServeList serves={serves.unknown} matchId={matchId} />
          </details>
        )}
      </section>
    </div>
  );
}
