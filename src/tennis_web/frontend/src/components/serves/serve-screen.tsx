"use client";

import { useMatchHref } from "@/components/match/match-link";
import { useRouter } from "next/navigation";
import { useState } from "react";

import { Segmented } from "@/components/controls/segmented";
import { PlayerPicker } from "@/components/controls/player-picker";
import { ServeView } from "@/components/viz3d/serve-view";
import type { ServeMetricTable } from "@/lib/contract/serve-analysis";
import { playerSide, playerSubject } from "@/lib/contract/metric-subject";
import type { MatchSide, PlayerRef, SideId } from "@/lib/contract/types";
import type { ServeAnalysisItem } from "@/lib/viz3d/adapters";

import { pointPath, ServeList } from "./serve-list";
import { ServeStatistics } from "./serve-statistics";

export function ServeScreen({ matchId, sides, players, serves, metrics }: {
  matchId: string;
  sides: [MatchSide, MatchSide];
  players: PlayerRef[];
  serves: Record<SideId | "unknown", readonly ServeAnalysisItem[]>;
  metrics: ServeMetricTable | null;
}) {
  const router = useRouter();
  const matchHref = useMatchHref();
  const [server, setServer] = useState<SideId>("A");
  const [playerId, setPlayerId] = useState<string | null>(null);
  const subject = playerId === null ? server : playerSubject(playerId);
  const attempts = playerId === null ? serves[server] : Object.values(serves).flat().filter((serve) => serve.playerId === playerId);
  const label = players.find(({ id }) => id === playerId)?.displayName ?? sides.find(({ id }) => id === server)?.label;
  return (
    <div className="flex min-w-0 flex-col gap-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <h2 className="text-lg font-semibold">サーブ分析</h2>
        <div className="flex flex-wrap items-end gap-3">
          <Segmented
            label="サーブしたペア"
            value={server}
            options={sides.map(({ id, label }) => [id, label])}
            onChange={(side) => {
              setServer(side);
              setPlayerId(null);
            }}
          />
          <PlayerPicker players={players} value={playerId} onChange={(id) => {
            setPlayerId(id);
            setServer(playerSide(sides, id) ?? server);
          }} />
        </div>
      </div>
      <ServeStatistics key={subject} matchId={matchId} groups={metrics?.[subject] ?? null} serves={attempts} />
      <section className="flex min-w-0 flex-col gap-3 rounded-2xl border bg-card p-3 sm:p-5" aria-labelledby="serve-trajectory-heading">
        <div>
          <h3 id="serve-trajectory-heading" className="text-base font-semibold">サーブの軌道</h3>
          <p className="text-sm text-muted-foreground">第1・第2で軌道を絞り込み、サーブを選ぶとポイントを開けます。</p>
        </div>
        {attempts.length > 0 ? (
          <ServeView
            key={subject}
            title={`${label}のサーブの軌道`}
            serves={attempts}
            serverSide={server}
            onOpenPoint={(pointId) => router.push(matchHref(pointPath(matchId, pointId)))}
          />
        ) : <p className="text-sm text-muted-foreground">{label}のサーブの記録がありません。</p>}
        {attempts.length > 0 && (
          <details className="rounded-lg border">
            <summary className="cursor-pointer px-3 py-2 text-sm font-medium">サーブ一覧（{attempts.length}本）</summary>
            <ServeList serves={attempts} matchId={matchId} />
          </details>
        )}
        {playerId === null && serves.unknown.length > 0 && (
          <details className="rounded-lg border">
            <summary className="cursor-pointer px-3 py-2 text-sm font-medium">ペアが不明なサーブ（{serves.unknown.length}本）</summary>
            <ServeList serves={serves.unknown} matchId={matchId} />
          </details>
        )}
      </section>
    </div>
  );
}
