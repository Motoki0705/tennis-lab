import { ChevronRight } from "lucide-react";
import Link from "next/link";

import { SideChip } from "@/components/match/side-chip";
import { Skeleton } from "@/components/ui/skeleton";
import type { MatchCard } from "@/lib/navigation/match-groups";
import { cn } from "@/lib/utils";

/** The matches to choose from as cards, the newest one across the whole width. */
export function MatchCards({ matches }: { matches: readonly MatchCard[] }) {
  if (matches.length === 0) return <p className="rounded-2xl border bg-card/80 p-5 text-sm text-muted-foreground">閲覧できる試合はまだありません。</p>;
  return (
    <ul aria-label="試合" className="grid gap-3 md:grid-cols-2 lg:gap-4">
      {matches.map((match, i) => (
        <li key={match.id} className={cn(i === 0 && "md:col-span-2")}>
          <Card match={match} newest={i === 0} />
        </li>
      ))}
    </ul>
  );
}

function Card({ match, newest }: { match: MatchCard; newest: boolean }) {
  return (
    <Link
      href={match.href}
      className={cn(
        "group flex h-full flex-col gap-4 rounded-3xl border bg-card/80 p-4 outline-none backdrop-blur-md transition-colors hover:border-primary/50 hover:bg-card focus-visible:ring-3 focus-visible:ring-ring/60 sm:p-5",
        newest && "md:flex-row md:items-center md:gap-8 md:p-7",
      )}
    >
      <span className="flex min-w-0 flex-1 items-center gap-3">
        <span className="flex min-w-0 flex-1 flex-col gap-1">
          <span className="text-xs text-muted-foreground">{match.when}{match.venue && ` · ${match.venue}`}</span>
          <span className={cn("text-lg leading-snug font-bold", newest && "md:text-2xl")}>{match.title}</span>
        </span>
        <ChevronRight className={cn("size-5 shrink-0 text-muted-foreground transition-transform group-hover:translate-x-0.5 group-hover:text-primary motion-reduce:transition-none", newest && "md:hidden")} aria-hidden />
      </span>
      <span className={cn("flex flex-col gap-1.5", newest && "md:w-80 md:shrink-0")}>
        {match.pairs.map(({ side, names, games, won }) => (
          <span key={side} className="flex items-center gap-2.5">
            <SideChip side={side} />
            <span className={cn("min-w-0 flex-1 truncate text-sm", won ? "font-semibold" : "text-foreground/85", names === undefined && "text-muted-foreground")}>{names ?? "選手名は未登録"}</span>
            {won && <span className="shrink-0 rounded-full bg-primary/15 px-2 py-0.5 text-[11px] font-semibold text-primary">勝ち</span>}
            <span className={cn("font-numeric w-7 shrink-0 text-right text-2xl leading-none font-semibold", !won && "text-muted-foreground")}>
              <span className="sr-only">ゲーム数 {games === null && "不明"}</span>{games ?? <span aria-hidden>–</span>}
            </span>
          </span>
        ))}
      </span>
    </Link>
  );
}

export function MatchCardsLoading() {
  return (
    <div className="grid gap-3 md:grid-cols-2 lg:gap-4" aria-hidden>
      <Skeleton className="h-40 rounded-3xl md:col-span-2" />
      <Skeleton className="h-40 rounded-3xl" />
      <Skeleton className="h-40 rounded-3xl" />
    </div>
  );
}
