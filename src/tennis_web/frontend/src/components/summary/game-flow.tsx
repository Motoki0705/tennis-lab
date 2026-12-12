import { MatchLink } from "@/components/match/match-link";

import { SideChip } from "@/components/match/side-chip";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import type { MatchDetail, Point } from "@/lib/contract/types";
import { CAUSE_LABEL, pointCall, WINNER_SOURCE_LABEL } from "@/lib/format";
import { cn } from "@/lib/utils";

function PointDot({ matchId, point }: { matchId: string; point: Point }) {
  const w = point.winner;
  const source = w ? WINNER_SOURCE_LABEL[w.source] : null;
  const label = w
    ? `ペア${w.side}の得点（${CAUSE_LABEL[point.terminalCause]}${source ? `・${source}` : ""}）`
    : "勝敗不明";
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <MatchLink
          href={`/matches/${matchId}/points?point=${point.id}`}
          prefetch={false}
          aria-label={`ポイント${point.index}: ${label}`}
          className="grid size-6 place-items-center rounded-full focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:outline-none"
        >
          <span
            className={cn(
              "block size-3.5 rounded-full transition-transform hover:scale-125",
              !w && "border-[1.5px] border-dashed border-muted-foreground/60",
              w?.status === "estimated" && "border-2 bg-card",
            )}
            style={
              w
                ? w.status === "confirmed"
                  ? { background: w.side === "A" ? "var(--side-a)" : "var(--side-b)" }
                  : { borderColor: w.side === "A" ? "var(--side-a)" : "var(--side-b)" }
                : undefined
            }
          />
        </MatchLink>
      </TooltipTrigger>
      <TooltipContent>
        <p className="font-medium">ポイント {point.index}</p>
        <p>{label}</p>
        {point.scoreBefore && <p className="opacity-80">開始時 {pointCall(point.scoreBefore, point.server?.side ?? null)}</p>}
      </TooltipContent>
    </Tooltip>
  );
}

export function GameFlow({ match }: { match: MatchDetail }) {
  const columns = match.games.map((g) => ({
    ...g,
    pts: match.points.filter((p) => p.gameIndex === g.index),
  }));

  return (
    <section className="flex flex-col gap-4" aria-labelledby="flow-heading">
      <div>
        <h2 id="flow-heading" className="text-lg font-semibold">
          試合の流れ
        </h2>
        <p className="text-sm text-muted-foreground">1列が1ゲーム、丸が1ポイントです。丸を押すとそのポイントの映像へ移動します。</p>
      </div>
      <div className="rounded-2xl border bg-card p-4 sm:p-5">
        <div className="overflow-x-auto pb-1">
          <ol className="flex min-w-max gap-2">
            {columns.map((c) => (
              <li
                key={c.index}
                className={cn(
                  "flex w-[4.75rem] flex-col items-center gap-2 rounded-xl border px-1.5 py-2.5",
                  c.winner === "A" && "border-side-a/30 bg-side-a-soft/60",
                  c.winner === "B" && "border-side-b/30 bg-side-b-soft/60",
                )}
              >
                <span className="text-[11px] text-muted-foreground">{c.isFinalGame ? "ファイナル" : `第${c.index + 1}G`}</span>
                {c.server && (
                  <span className="flex items-center gap-1 text-[10px] text-muted-foreground">
                    サーブ <SideChip side={c.server} className="size-3.5 text-[9px]" />
                  </span>
                )}
                <div className="grid grid-cols-2 place-items-center gap-0.5">
                  {c.pts.map((p) => (
                    <PointDot key={p.id} matchId={match.id} point={p} />
                  ))}
                </div>
                <span className="mt-auto font-numeric text-sm font-semibold">
                  {c.gamesAfter ? `${c.gamesAfter.A}-${c.gamesAfter.B}` : "?"}
                </span>
              </li>
            ))}
          </ol>
        </div>
        {!match.isDemo && match.coverage.pointsWithConfirmedWinner > 0 && (
          <details className="mt-2 text-xs text-muted-foreground">
            <summary className="cursor-pointer">勝敗の根拠</summary>
            <p>採点台帳で人手確定した勝敗 {match.coverage.pointsWithConfirmedWinner}点</p>
          </details>
        )}
        <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1.5 border-t pt-3 text-xs text-muted-foreground">
          <span className="flex items-center gap-1.5">
            <span className="size-3 rounded-full bg-side-a" /> ペアAの得点
          </span>
          <span className="flex items-center gap-1.5">
            <span className="size-3 rounded-full bg-side-b" /> ペアBの得点
          </span>
          <span className="flex items-center gap-1.5">
            <span className="size-3 rounded-full border-2 border-foreground/50 bg-card" /> 推定（白抜き）
          </span>
          <span className="flex items-center gap-1.5">
            <span className="size-3 rounded-full border-[1.5px] border-dashed border-muted-foreground/60" /> 勝敗不明
          </span>
        </div>
      </div>
    </section>
  );
}
