"use client";

import { Film } from "lucide-react";
import { useState } from "react";

import { Button } from "@/components/ui/button";
import type { AnalysisPage, PointView } from "@/lib/analysis/page-model";
import type { PlayerCard } from "@/lib/analysis/players";
import { cn } from "@/lib/utils";
import type { OpenDrawer } from "./drawer-state";
import { playerEnding } from "./game-flow";
import { AnalysisSection } from "./section";

const FIRST = 10;

function Outcome({ point, player }: { point: PointView; player: PlayerCard }) {
  if (point.winnerSide === null || player.side === null) return <span className="text-muted-foreground">勝敗不明</span>;
  const won = point.winnerSide === player.side;
  return <span className={cn("font-medium", won ? "text-foreground" : "text-muted-foreground")}>{won ? "得点" : "失点"}</span>;
}

/** The points the player served or hit in; each opens the video drawer. */
export function PointsSection({ page, player, open }: { page: AnalysisPage; player: PlayerCard; open: OpenDrawer }) {
  const [all, setAll] = useState(false);
  const byId = new Map(page.points.map((point) => [point.id, point]));
  const ids = page.byPlayer[player.id].pointIds;
  const shown = all ? ids : ids.slice(0, FIRST);
  const list = { title: `${player.name}が打ったポイント`, items: ids.map((pointId) => ({ pointId, shotId: null })) };
  return (
    <AnalysisSection id="points" title="ポイントと映像" aside={`${ids.length}ポイント`}>
      {ids.length === 0 ? (
        <p className="rounded-2xl border border-dashed bg-card p-4 text-sm text-muted-foreground">{player.name}が打ったポイントはありません。</p>
      ) : (
        <div className="flex flex-col gap-2">
          <ol className="grid gap-1.5 md:grid-cols-2" aria-label={`${player.name}が打ったポイント`}>
            {shown.map((id) => {
              const point = byId.get(id)!;
              const ending = playerEnding(point, player.id);
              return (
                <li key={id}>
                  <button
                    type="button"
                    onClick={() => open({ kind: "point", pointId: id, shotId: null, list })}
                    className="flex min-h-11 w-full items-center gap-3 rounded-xl border bg-card px-3 py-2 text-left text-sm outline-none transition-colors hover:border-primary/30 focus-visible:ring-3 focus-visible:ring-ring/50 motion-reduce:transition-none"
                  >
                    <span className="font-numeric w-7 shrink-0 font-semibold text-muted-foreground">{point.index}</span>
                    <span className="flex min-w-0 flex-1 flex-col">
                      <span className="flex items-center gap-2">
                        <Outcome point={point} player={player} />
                        <span className="truncate text-xs text-muted-foreground">{point.causeLabel}</span>
                        {ending && (
                          <span className={cn("shrink-0 rounded-full px-1.5 text-[10px]", ending === "error" ? "bg-muted text-foreground" : "bg-foreground text-background")}>
                            {ending === "error" ? "自分のミス" : "自分の決定打"}
                          </span>
                        )}
                      </span>
                      <span className="truncate text-xs text-muted-foreground">{point.context}{point.rallyLength !== null && ` · ${point.rallyLength}球`}</span>
                    </span>
                    {point.videoAvailable && <Film className="size-4 shrink-0 text-muted-foreground" aria-label="映像あり" />}
                  </button>
                </li>
              );
            })}
          </ol>
          {ids.length > FIRST && (
            <Button variant="ghost" className="min-h-11 w-fit" aria-expanded={all} onClick={() => setAll((value) => !value)}>
              {all ? "最初の10ポイントだけ表示" : `すべて表示（${ids.length}ポイント）`}
            </Button>
          )}
        </div>
      )}
    </AnalysisSection>
  );
}
