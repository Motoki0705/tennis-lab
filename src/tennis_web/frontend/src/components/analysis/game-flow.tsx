"use client";

import { SideChip } from "@/components/match/side-chip";
import type { AnalysisPage, PointView } from "@/lib/analysis/page-model";
import type { PlayerCard } from "@/lib/analysis/players";
import { SIDE_COLOR } from "@/lib/format";
import { cn } from "@/lib/utils";
import type { OpenDrawer } from "./drawer-state";
import { AnalysisSection } from "./section";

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
          "grid size-4 place-items-center rounded-full text-[9px] font-bold leading-none text-white transition-transform hover:scale-125 motion-reduce:transition-none",
          point.winnerSide === null && "border-[1.5px] border-dashed border-muted-foreground/60",
          ending !== null && "size-5 ring-2 ring-foreground ring-offset-1 ring-offset-card",
        )}
        style={point.winnerSide ? { background: SIDE_COLOR[point.winnerSide] } : undefined}
      >
        {ending === "error" ? "×" : ending === "winner" ? "◎" : null}
      </span>
    </button>
  );
}

/** One column per game, one dot per point, and a last column for points of no listed game; the selected player's own endings are ringed. */
export function GameFlow({ page, player, open }: { page: AnalysisPage; player: PlayerCard; open: OpenDrawer }) {
  const points = new Map(page.points.map((point) => [point.id, point]));
  const all = page.points.map(({ id }) => ({ pointId: id, shotId: null }));
  const dots = (ids: readonly string[]) => ids.map((id) => (
    <PointDot key={id} point={points.get(id)!} player={player}
      onOpen={() => open({ kind: "point", pointId: id, shotId: null, list: { title: "試合のすべてのポイント", items: all } })} />
  ));
  return (
    <AnalysisSection id="flow" title="試合の流れ">
      <div className="rounded-2xl border bg-card p-3 sm:p-4">
        <div className="overflow-x-auto px-1 pb-1">
          <ol className="flex min-w-max gap-1.5">
            {page.flow.map((game) => (
              <li
                key={game.index}
                className={cn(
                  "flex w-[4.5rem] flex-col items-center gap-1.5 rounded-xl border px-1 py-2",
                  game.winner === "A" && "border-side-a/30 bg-side-a-soft/60",
                  game.winner === "B" && "border-side-b/30 bg-side-b-soft/60",
                )}
              >
                <span className="text-[11px] text-muted-foreground">{game.isFinalGame ? "ファイナル" : `第${game.index + 1}G`}</span>
                {game.server && (
                  <span className="flex items-center gap-1 text-[10px] text-muted-foreground">
                    サーブ <SideChip side={game.server} className="size-3.5 text-[9px]" />
                  </span>
                )}
                <div className="grid grid-cols-2 place-items-center">{dots(game.pointIds)}</div>
                <span className="mt-auto font-numeric text-sm font-semibold">{game.gamesAfter ? `${game.gamesAfter.A}-${game.gamesAfter.B}` : "?"}</span>
              </li>
            ))}
            {page.unplacedPointIds.length > 0 && (
              <li className="flex min-w-[4.5rem] flex-col items-center gap-1.5 rounded-xl border border-dashed px-1 py-2" data-testid="flow-unplaced">
                <span className="text-[11px] text-muted-foreground">確定できない</span>
                <div className="grid grid-flow-col grid-rows-5 place-items-center">{dots(page.unplacedPointIds)}</div>
              </li>
            )}
          </ol>
        </div>
        <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 border-t pt-2 text-xs text-muted-foreground">
          <span className="flex items-center gap-1.5"><span className="size-3 rounded-full bg-side-a" /> ペアAの得点</span>
          <span className="flex items-center gap-1.5"><span className="size-3 rounded-full bg-side-b" /> ペアBの得点</span>
          {page.points.some((point) => point.winnerSide === null) && (
            <span className="flex items-center gap-1.5"><span className="size-3 rounded-full border-[1.5px] border-dashed border-muted-foreground/60" /> 勝敗不明</span>
          )}
          <span className="flex items-center gap-1.5">
            <span className="grid size-4 place-items-center rounded-full bg-muted-foreground text-[9px] font-bold text-white ring-2 ring-foreground ring-offset-1">×</span>
            {player.name}のミスで終了
          </span>
          <span className="flex items-center gap-1.5">
            <span className="grid size-4 place-items-center rounded-full bg-muted-foreground text-[9px] font-bold text-white ring-2 ring-foreground ring-offset-1">◎</span>
            {player.name}の決定打
          </span>
        </div>
      </div>
    </AnalysisSection>
  );
}
