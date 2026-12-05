"use client";

import Link from "next/link";
import { useState } from "react";
import { Film } from "lucide-react";

import { isRangedOutcome, ZONE_LABEL } from "@/lib/contract/shot-analysis";
import type { ShotAnalysisRow } from "@/lib/contract/types";
import { STROKE_LABEL } from "@/lib/format";
import { matchPath } from "@/lib/navigation/analysis-tabs";
import { cn } from "@/lib/utils";
import { OutcomeLegend, OutcomeResult, outcomeBasis } from "./shot-outcome";

const PAGE = 12;

/** Link to the point with this shot selected on the point screen. */
export function shotPointHref(matchId: string, row: Pick<ShotAnalysisRow, "id" | "pointId">): string | null {
  if (row.pointId === null) return null;
  return `${matchPath(matchId, "points")}?${new URLSearchParams({ point: row.pointId, shot: row.id })}`;
}

/**
 * The shots behind the numbers above, in match order, with the same outcome
 * the miss rates use. Choosing a row shows its path on the court; the film
 * link opens the point with its video.
 */
export function ShotList({
  matchId,
  shots,
  pointIndex,
  playerNames,
  selectedId,
  onSelect,
  color,
}: {
  matchId: string;
  shots: ShotAnalysisRow[];
  pointIndex: Record<string, number>;
  playerNames: Record<string, string>;
  selectedId: string | null;
  onSelect: (id: string | null) => void;
  color: string;
}) {
  const [shown, setShown] = useState(PAGE);
  const selectedAt = selectedId === null ? -1 : shots.findIndex((s) => s.id === selectedId);
  const visible = shots.slice(0, Math.max(shown, selectedAt + 1));
  if (shots.length === 0) {
    return <p className="rounded-xl border border-dashed p-4 text-sm text-muted-foreground">この条件の打球はありません。</p>;
  }
  return (
    <div className="flex flex-col gap-2">
      <OutcomeLegend ranged={shots.some((r) => isRangedOutcome(r.outcome))} />
      <ol aria-label="打球の一覧" className="flex flex-col divide-y overflow-hidden rounded-xl border bg-card text-sm">
        {visible.map((row) => {
          const point = row.pointId === null ? null : pointIndex[row.pointId];
          if (point === undefined) throw new Error(`Shot ${row.id} refers to an unknown point ${row.pointId}.`);
          const href = shotPointHref(matchId, row);
          const selected = row.id === selectedId;
          return (
            <li key={row.id} className={cn("grid grid-cols-[minmax(0,1fr)_auto] items-stretch", selected && "bg-muted")}>
              <button
                onClick={() => onSelect(selected ? null : row.id)}
                aria-pressed={selected}
                className="grid min-w-0 grid-cols-[3.25rem_minmax(0,1fr)] items-center gap-x-3 gap-y-1 px-3 py-2 text-left transition hover:bg-muted/60 sm:grid-cols-[3.25rem_minmax(0,1fr)_auto]"
              >
                <span className="font-numeric text-xs leading-tight text-muted-foreground tabular-nums">
                  {point === null ? "点なし" : `P${point}`}
                  <span className="block">{row.index}球目</span>
                </span>
                <span className="min-w-0">
                  <span className="block truncate">
                    {row.stroke ? STROKE_LABEL[row.stroke] : "種類不明"}
                    <span className="text-muted-foreground"> ・ {row.zone ? ZONE_LABEL[row.zone] : "エリア不明"}</span>
                  </span>
                  <span className="block text-xs text-muted-foreground">
                    {(row.hitter.playerId && playerNames[row.hitter.playerId]) ?? "打った人は不明"}
                    {row.hitter.status === "estimated" && "（推定）"}
                    {" ・ "}
                    {row.speedKmh !== null ? `${Math.round(row.speedKmh)} km/h` : "速さ —"}
                    {" ・ "}
                    {row.contact && row.contact.heightM !== null ? `打点 ${row.contact.heightM.toFixed(2)} m` : "打点高 —"}
                  </span>
                  <span className="block text-[11px] text-muted-foreground">{outcomeBasis(row.outcome)}</span>
                </span>
                {/* On a phone the result takes its own line under the shot, so the names keep their width. */}
                <span className="col-start-2 flex items-center gap-1.5 sm:col-start-auto">
                  <span className="hidden size-2 shrink-0 rounded-full sm:block" style={{ background: selected ? color : "transparent" }} aria-hidden />
                  <OutcomeResult outcome={row.outcome} className="flex-row items-center sm:flex-col sm:items-end" />
                </span>
              </button>
              {href ? (
                <Link
                  href={href}
                  className="flex items-center gap-1 border-l px-3 text-xs font-medium text-primary hover:bg-muted/60"
                  aria-label={`ポイント${point}の映像を見る`}
                >
                  <Film className="size-3.5" aria-hidden />
                  <span className="hidden sm:inline">映像</span>
                </Link>
              ) : (
                <span className="flex items-center border-l px-3 text-[11px] text-muted-foreground" title="保存済みのポイントに結び付いていません">
                  —
                </span>
              )}
            </li>
          );
        })}
      </ol>
      {visible.length < shots.length && (
        <button
          onClick={() => setShown((n) => n + PAGE * 2)}
          className="self-start rounded-lg px-3 py-1.5 text-sm font-medium text-primary hover:bg-muted"
        >
          さらに表示（残り{shots.length - visible.length}本）
        </button>
      )}
    </div>
  );
}
