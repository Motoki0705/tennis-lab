"use client";

import { SideChip } from "@/components/match/side-chip";
import type { PointView } from "@/lib/analysis/page-model";
import type { PlayerCard } from "@/lib/analysis/players";
import { SIDE_COLOR } from "@/lib/format";
import { cn } from "@/lib/utils";

import type { SectionProps } from "./match-analysis";
import { AnalysisSection, SURFACE } from "./section";

const RINGED = "grid place-items-center rounded-full text-[9px] leading-none font-bold text-white ring-2 ring-foreground ring-offset-1 ring-offset-card";

/** How the selected player ended a point: by their own error, by a winner, or not at all. */
export function playerEnding(point: PointView, playerId: string): "error" | "winner" | null {
  if (point.finish === null || point.finish.by !== playerId) return null;
  return point.finish.kind === "error" ? "error" : point.finish.kind === "winner" ? "winner" : null;
}

function describe(point: PointView, player: PlayerCard): string {
  const winner = point.winnerSide ? `ペア${point.winnerSide}の得点` : "勝敗不明";
  const ending = playerEnding(point, player.id);
  const own = ending === "error" ? `・${player.name}のミス` : ending === "winner" ? `・${player.name}の決定打` : "";
  return `ポイント${point.index}: ${winner}（${point.causeLabel}${own}）`;
}

function PointDot({ point, player, onOpen }: { point: PointView; player: PlayerCard; onOpen: () => void }) {
  const ending = playerEnding(point, player.id);
  const label = describe(point, player);
  return (
    <button
      type="button"
      onClick={onOpen}
      aria-label={label}
      title={label}
      data-ending={ending ?? undefined}
      data-point-dot={point.id}
      // Drawn at 28px; the pseudo-element makes the press area 44px. Neighbours overlap, and the later dot wins.
      className="relative grid size-7 place-items-center rounded-full outline-none after:absolute after:-inset-2 after:rounded-full focus-visible:ring-3 focus-visible:ring-ring/50"
    >
      <span
        className={cn(
          "transition-transform hover:scale-125 motion-reduce:transition-none",
          ending === null ? "size-3.5 rounded-full" : cn(RINGED, "size-4.5"),
          point.winnerSide === null && "border-[1.5px] border-dashed border-muted-foreground/70",
        )}
        style={point.winnerSide ? { background: SIDE_COLOR[point.winnerSide] } : undefined}
      >
        {ending === "error" ? "×" : ending === "winner" ? "◎" : null}
      </span>
    </button>
  );
}

/** One column per game, one dot per point, and a last column for points of no listed game; the selected player's own endings are ringed. */
export function GameFlow({ page, player, open }: SectionProps) {
  const points = new Map(page.points.map((point) => [point.id, point]));
  const all = page.points.map(({ id }) => ({ pointId: id, shotId: null }));
  const dots = (ids: readonly string[]) => ids.map((id) => (
    <PointDot key={id} point={points.get(id)!} player={player}
      onOpen={() => open({ kind: "point", pointId: id, shotId: null, list: { title: "試合のすべてのポイント", items: all } })} />
  ));
  return (
    <AnalysisSection id="flow" title="試合の流れ">
      <div className={cn(SURFACE, "py-3")}>
        <ol className="flex gap-1.5 overflow-x-auto px-3 pb-1 [scrollbar-width:thin]">
          {page.flow.map((game) => (
            <li key={game.index} className="relative flex w-[4.25rem] shrink-0 flex-col items-center gap-1.5 overflow-hidden rounded-xl bg-white/4 pt-2 pb-2.5">
              <span className="flex items-center gap-1 text-[11px] text-muted-foreground">
                {game.isFinalGame ? "ファイナル" : `第${game.index + 1}G`}
                {game.server && <SideChip side={game.server} className="size-3.5 rounded-[4px] text-[9px]" />}
              </span>
              <div className="grid grid-cols-2 place-items-center">{dots(game.pointIds)}</div>
              <span className="font-numeric mt-auto text-sm font-semibold">{game.gamesAfter ? `${game.gamesAfter.A}-${game.gamesAfter.B}` : "?"}</span>
              <span aria-hidden className="absolute inset-x-0 bottom-0 h-0.75" style={{ background: game.winner ? SIDE_COLOR[game.winner] : undefined }} />
            </li>
          ))}
          {page.unplacedPointIds.length > 0 && (
            <li className="flex min-w-[4.25rem] shrink-0 flex-col items-center gap-1.5 rounded-xl border border-dashed pt-2 pb-2.5" data-testid="flow-unplaced">
              <span className="text-[11px] text-muted-foreground">確定できない</span>
              <div className="grid grid-flow-col grid-rows-5 place-items-center">{dots(page.unplacedPointIds)}</div>
            </li>
          )}
        </ol>
        <ul className="mt-2.5 flex flex-wrap gap-x-3.5 gap-y-1.5 px-4 text-[11px] text-muted-foreground" aria-label="点の見方">
          <li className="flex items-center gap-1.5"><span className="size-2.5 rounded-full bg-side-a" /> ペアAの得点</li>
          <li className="flex items-center gap-1.5"><span className="size-2.5 rounded-full bg-side-b" /> ペアBの得点</li>
          {page.points.some((point) => point.winnerSide === null) && (
            <li className="flex items-center gap-1.5"><span className="size-2.5 rounded-full border-[1.5px] border-dashed border-muted-foreground/70" /> 勝敗不明</li>
          )}
          <li className="flex items-center gap-1.5"><span className={cn(RINGED, "size-4 bg-muted-foreground/60")}>×</span>{player.name}のミス</li>
          <li className="flex items-center gap-1.5"><span className={cn(RINGED, "size-4 bg-muted-foreground/60")}>◎</span>{player.name}の決定打</li>
          <li>ゲーム名の横は、サーブしたペア</li>
        </ul>
      </div>
    </AnalysisSection>
  );
}
