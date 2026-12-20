import { CalendarDays, MapPin, Trophy } from "lucide-react";

import { SideChip } from "@/components/match/side-chip";
import { Badge } from "@/components/ui/badge";
import type { AnalysisPage } from "@/lib/analysis/page-model";
import type { PlayerCard } from "@/lib/analysis/players";
import type { SideId } from "@/lib/contract/types";
import { formatDate } from "@/lib/format";
import { cn } from "@/lib/utils";

const HIGHLIGHT: Record<SideId, string> = { A: "bg-side-a-soft ring-2 ring-side-a/60", B: "bg-side-b-soft ring-2 ring-side-b/60" };

/** Title, date, score and the two pairs; the selected player's pair is highlighted. */
export function MatchHeader({ page, selected }: { page: AnalysisPage; selected: PlayerCard | null }) {
  const { match } = page;
  return (
    <header className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <h1 className="text-base font-semibold text-foreground">{match.title}</h1>
        <span className="inline-flex items-center gap-1"><CalendarDays className="size-3.5" aria-hidden />{formatDate(match.playedOn)}</span>
        {match.venue && <span className="inline-flex items-center gap-1"><MapPin className="size-3.5" aria-hidden />{match.venue}</span>}
        {match.isDemo && <Badge variant="outline">デモデータ</Badge>}
      </div>
      <div className="grid grid-cols-[1fr_auto_1fr] items-stretch gap-2 sm:gap-4">
        {match.sides.map((side, i) => {
          const won = match.result.winner === side.id;
          const players = page.players.filter((player) => player.side === side.id);
          const own = selected?.side === side.id;
          return (
            <div
              key={side.id}
              data-selected-pair={own ? "" : undefined}
              className={cn(
                "flex items-center gap-3 rounded-2xl border bg-card px-3 py-3 sm:px-4",
                i === 1 && "col-start-3 flex-row-reverse text-right",
                own && HIGHLIGHT[side.id],
              )}
            >
              <span className={cn("font-numeric text-4xl sm:text-5xl", won ? "font-bold" : "text-muted-foreground")}>
                {match.result.games?.[side.id] ?? "–"}
              </span>
              <div className={cn("flex min-w-0 flex-col gap-0.5", i === 1 && "items-end")}>
                <span className="flex items-center gap-1.5">
                  <SideChip side={side.id} />
                  {won && <Trophy className="size-3.5" aria-label="勝ち" />}
                </span>
                {players.map((player) => (
                  <span key={player.id} className={cn("truncate text-xs sm:text-sm", player.id === selected?.id ? "font-semibold" : "text-muted-foreground")}>
                    {player.name}
                  </span>
                ))}
              </div>
            </div>
          );
        })}
        <span aria-hidden className="col-start-2 row-start-1 self-center text-2xl text-muted-foreground/60">–</span>
      </div>
      {page.strictOnly && (
        <p role="note" className="text-xs text-muted-foreground">
          この試合は推定で補った集計がないため、記録で確かめられた値だけで集計しています。
        </p>
      )}
    </header>
  );
}
