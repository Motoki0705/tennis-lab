import Link from "next/link";
import { ArrowLeft, CalendarDays, MapPin, Trophy } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import type { MatchSummary } from "@/lib/contract/types";
import { formatDate } from "@/lib/format";
import { cn } from "@/lib/utils";
import { DataStatusPopover } from "./data-status";
import { SideChip } from "./side-chip";

export function MatchHeader({ match }: { match: MatchSummary }) {
  return (
    <section className="flex flex-col gap-4">
      <Link href="/matches" className="inline-flex w-fit items-center gap-1 text-sm text-muted-foreground hover:text-foreground">
        <ArrowLeft className="size-4" aria-hidden />
        試合一覧
      </Link>
      <div className="overflow-hidden rounded-2xl border bg-card shadow-xs">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 border-b bg-muted/40 px-5 py-2.5 text-xs text-muted-foreground">
          <span className="font-medium text-foreground">{match.title}</span>
          <span className="inline-flex items-center gap-1">
            <CalendarDays className="size-3.5" aria-hidden />
            {formatDate(match.playedOn)}
          </span>
          <span className="inline-flex items-center gap-1">
            <MapPin className="size-3.5" aria-hidden />
            {match.venue}
          </span>
          <span className="ml-auto flex items-center gap-2">
            {match.isDemo && <Badge variant="outline">デモデータ</Badge>}
            <DataStatusPopover match={match} />
          </span>
        </div>
        <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-3 px-5 py-5 sm:gap-6 sm:py-6">
          {match.sides.map((s, i) => {
            const won = match.result.winner === s.id;
            const score = (
              <span className={cn("font-numeric text-4xl sm:text-5xl", won ? "font-bold" : "text-muted-foreground")}>
                {match.result.games?.[s.id] ?? "–"}
              </span>
            );
            const name = (
              <div className={cn("flex min-w-0 flex-col gap-1", i === 1 && "items-end text-right")}>
                <div className="flex items-center gap-2">
                  {i === 0 && <SideChip side={s.id} />}
                  <span className={cn("truncate text-base font-semibold sm:text-lg", !won && "text-muted-foreground")}>
                    {s.label}
                  </span>
                  {i === 1 && <SideChip side={s.id} />}
                </div>
                <span className="truncate text-xs text-muted-foreground">
                  {s.players.map((p) => p.displayName).join("・")}
                </span>
                {won && (
                  <span className="inline-flex items-center gap-1 text-xs font-medium">
                    <Trophy className="size-3.5" aria-hidden />
                    勝ち
                  </span>
                )}
              </div>
            );
            return i === 0 ? (
              <div key={s.id} className="flex items-center justify-between gap-3">
                {name}
                {score}
              </div>
            ) : (
              <div key={s.id} className="col-start-3 flex items-center justify-between gap-3">
                {score}
                {name}
              </div>
            );
          })}
          <span aria-hidden className="col-start-2 row-start-1 text-2xl text-muted-foreground/60">
            –
          </span>
        </div>
      </div>
    </section>
  );
}
