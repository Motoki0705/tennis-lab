"use client";

import Link from "next/link";
import { ChevronRight, Trophy } from "lucide-react";
import { motion } from "motion/react";

import type { MatchSummary } from "@/lib/contract/types";
import { formatDate } from "@/lib/format";
import { cn } from "@/lib/utils";
import { SideChip } from "./side-chip";

export function MatchCard({ match, order }: { match: MatchSummary; order: number }) {
  const known = match.coverage.pointsWithWinner / Math.max(match.coverage.pointsTotal, 1);
  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3, delay: order * 0.05, ease: "easeOut" }}
    >
      <Link
        href={`/matches/${match.id}`}
        className="group flex h-full flex-col gap-4 rounded-xl border bg-card p-5 shadow-xs transition hover:-translate-y-0.5 hover:border-primary/30 hover:shadow-md focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:outline-none"
      >
        <div className="flex items-start justify-between gap-2">
          <div>
            <p className="text-xs text-muted-foreground">{formatDate(match.playedOn)}</p>
            <h2 className="mt-0.5 font-semibold">{match.title}</h2>
          </div>
          <ChevronRight className="mt-1 size-4 text-muted-foreground transition group-hover:translate-x-0.5 group-hover:text-foreground" aria-hidden />
        </div>
        <div className="flex flex-col gap-2">
          {match.sides.map((s) => {
            const won = match.result.winner === s.id;
            return (
              <div key={s.id} className="flex items-center gap-3">
                <SideChip side={s.id} />
                <div className={cn("min-w-0 flex-1 truncate text-sm", won ? "font-semibold" : "text-muted-foreground")}>
                  {s.label}
                  <span className="ml-2 text-xs font-normal text-muted-foreground">
                    {s.players.map((p) => p.displayName).join("・")}
                  </span>
                </div>
                {won && <Trophy className="size-3.5 text-foreground" aria-label="勝ち" />}
                <span className={cn("font-numeric w-6 text-right text-xl", won ? "font-bold" : "text-muted-foreground")}>
                  {match.result.games?.[s.id] ?? "–"}
                </span>
              </div>
            );
          })}
        </div>
        <div className="mt-auto flex flex-col gap-1.5">
          <div className="flex items-center justify-between text-xs text-muted-foreground">
            <span>勝敗がわかったポイント</span>
            <span className="font-numeric">
              {match.coverage.pointsWithWinner} / {match.coverage.pointsTotal}
            </span>
          </div>
          <div className="h-1.5 overflow-hidden rounded-full bg-muted" aria-hidden>
            <div className="h-full rounded-full bg-primary/70" style={{ width: `${known * 100}%` }} />
          </div>
        </div>
      </Link>
    </motion.div>
  );
}
