"use client";

import { ArrowUpRight } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";

import { Segmented } from "@/components/controls/segmented";
import { ServeView } from "@/components/viz3d/serve-view";
import type { ServeMetricTable } from "@/lib/contract/serve-analysis";
import type { SideId } from "@/lib/contract/types";
import { matchPath } from "@/lib/navigation/analysis-tabs";
import { SERVE_OUTCOME_LABEL, SERVE_SIDE_LABEL, type ServeItem } from "@/lib/viz3d/serves";

import { ServeStatistics } from "./serve-statistics";

export type ServeRowsByTeam = Record<SideId | "unknown", ServeItem[]>;

function pointPath(matchId: string, pointId: string): string {
  return `${matchPath(matchId, "points")}?point=${encodeURIComponent(pointId)}`;
}

function ServeList({ serves, matchId }: { serves: readonly ServeItem[]; matchId: string }) {
  if (serves.length === 0) return null;
  return (
    <ul className="divide-y border-t">
      {serves.map(({ id, point, label, serveSide, outcome, trajectoryMissingReason }) => (
        <li key={id} className="flex flex-wrap items-center justify-between gap-2 px-3 py-2.5">
          <div className="min-w-0">
            <p className="text-sm font-medium">{label}</p>
            <p className="text-xs text-muted-foreground break-words">
              {serveSide === null ? "サイド不明" : SERVE_SIDE_LABEL[serveSide]} ・ {outcome === null ? "勝敗未確定" : SERVE_OUTCOME_LABEL[outcome]}
              {trajectoryMissingReason && ` ・ 軌道なし（${trajectoryMissingReason}）`}
            </p>
          </div>
          {point ? (
            <Link
              href={pointPath(matchId, point.pointId)}
              prefetch={false}
              aria-label={`${label}のポイントを開く`}
              className="inline-flex min-h-8 items-center gap-1 rounded-md px-2 text-xs font-medium text-primary hover:bg-muted"
            >
              {point.hasVideo ? "映像を見る" : "ポイントを開く"}<ArrowUpRight aria-hidden className="size-3.5" />
            </Link>
          ) : <span className="text-xs text-muted-foreground">対応するポイント不明</span>}
        </li>
      ))}
    </ul>
  );
}

export function ServeScreen({ matchId, sideLabels, serves, metrics }: {
  matchId: string;
  sideLabels: Record<SideId, string>;
  serves: ServeRowsByTeam;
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
      <ServeStatistics groups={metrics?.[server] ?? null} serves={attempts} />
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
