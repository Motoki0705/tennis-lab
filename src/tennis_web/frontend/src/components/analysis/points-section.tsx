"use client";

import { Film, Play } from "lucide-react";
import { useState } from "react";

import { Button } from "@/components/ui/button";
import type { PointView } from "@/lib/analysis/page-model";
import type { PlayerCard } from "@/lib/analysis/players";
import { cn } from "@/lib/utils";

import { playerEnding } from "./game-flow";
import type { SectionProps } from "./match-analysis";
import { AnalysisSection, EmptyNote, SURFACE } from "./section";

const FIRST = 8;

function Outcome({ point, player }: { point: PointView; player: PlayerCard }) {
  const won = point.winnerSide === null || player.side === null ? null : point.winnerSide === player.side;
  return (
    <span className={cn("grid h-6 w-11 shrink-0 place-items-center rounded-md text-[11px] font-medium",
      won === null ? "bg-white/5 text-muted-foreground" : won ? "bg-shot-success/25 text-foreground" : "bg-shot-miss/25 text-foreground")}>
      {won === null ? "不明" : won ? "得点" : "失点"}
    </span>
  );
}

/** The points the player served or hit in; each is played on the stage, with its video beside it. */
export function PointsSection({ page, player, open }: SectionProps) {
  const [all, setAll] = useState(false);
  const byId = new Map(page.points.map((point) => [point.id, point]));
  const ids = page.byPlayer[player.id].pointIds;
  const shown = all ? ids : ids.slice(0, FIRST);
  const list = { title: `${player.name}が打ったポイント`, items: ids.map((pointId) => ({ pointId, shotId: null })) };
  return (
    <AnalysisSection id="points" title="ポイントと映像" estimated={ids.some((id) => byId.get(id)!.estimated)} aside={`${ids.length}ポイント`}>
      {ids.length === 0 ? (
        <EmptyNote>{player.name}が打ったポイントはありません。</EmptyNote>
      ) : (
        <>
          <ol className={cn(SURFACE, "divide-y overflow-hidden")} aria-label={`${player.name}が打ったポイント`}>
            {shown.map((id) => {
              const point = byId.get(id)!;
              const ending = playerEnding(point, player.id);
              return (
                <li key={id}>
                  <button type="button" onClick={() => open({ kind: "point", pointId: id, shotId: null, list })}
                    className="group flex min-h-14 w-full items-center gap-3 px-3.5 py-2 text-left outline-none transition-colors hover:bg-white/5 focus-visible:ring-3 focus-visible:ring-ring/60 focus-visible:ring-inset motion-reduce:transition-none">
                    <span className="font-numeric w-6 shrink-0 text-sm font-semibold text-muted-foreground">{point.index}</span>
                    <Outcome point={point} player={player} />
                    <span className="flex min-w-0 flex-1 flex-col leading-snug">
                      <span className="truncate text-[13px]">
                        {point.causeLabel}
                        {ending && <span className="font-medium text-primary">{ending === "error" ? "（自分のミス）" : "（自分の決定打）"}</span>}
                      </span>
                      <span className="truncate text-[11px] text-muted-foreground">{point.context}{point.rallyLength !== null && ` · ${point.rallyLength}球`}</span>
                    </span>
                    {point.videoAvailable && <Film className="size-4 shrink-0 text-muted-foreground" aria-label="映像あり" />}
                    <Play className="size-3.5 shrink-0 fill-current text-muted-foreground group-hover:text-primary" aria-hidden />
                  </button>
                </li>
              );
            })}
          </ol>
          {ids.length > FIRST && (
            <Button variant="ghost" className="min-h-11 w-fit text-muted-foreground" aria-expanded={all} onClick={() => setAll((value) => !value)}>
              {all ? `最初の${FIRST}ポイントだけ表示` : `すべて表示（${ids.length}ポイント）`}
            </Button>
          )}
        </>
      )}
    </AnalysisSection>
  );
}
