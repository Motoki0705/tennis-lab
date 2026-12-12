"use client";

import { MatchLink } from "@/components/match/match-link";
import { useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { ArrowRight, Dumbbell, Sparkles, Target } from "lucide-react";

import { SideChip } from "@/components/match/side-chip";
import type { Insight, InsightTone, MatchSide, SideId } from "@/lib/contract/types";
import { cn } from "@/lib/utils";

const TONE_META: Record<InsightTone, { label: string; icon: typeof Sparkles; className: string }> = {
  strength: { label: "強み", icon: Sparkles, className: "bg-emerald-50 text-emerald-800 ring-emerald-200" },
  issue: { label: "課題", icon: Target, className: "bg-rose-50 text-rose-800 ring-rose-200" },
  practice: { label: "次の練習", icon: Dumbbell, className: "bg-sky-50 text-sky-800 ring-sky-200" },
};
const TONE_ORDER: InsightTone[] = ["strength", "issue", "practice"];

const SUPPORT_LABEL = { strong: "根拠は十分", moderate: "根拠はある程度", weak: "根拠は少なめ" } as const;
const SUPPORT_LEVEL = { strong: 3, moderate: 2, weak: 1 } as const;

export function Insights({
  matchId,
  sides,
  insights,
}: {
  matchId: string;
  sides: [MatchSide, MatchSide];
  insights: Insight[];
}) {
  const [side, setSide] = useState<SideId>("A");
  const shown = insights
    .filter((i) => i.side === side)
    .sort((a, b) => TONE_ORDER.indexOf(a.tone) - TONE_ORDER.indexOf(b.tone));

  return (
    <section className="flex flex-col gap-4" aria-labelledby="insights-heading">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 id="insights-heading" className="text-lg font-semibold">
            この試合から見えたこと
          </h2>
          <p className="text-sm text-muted-foreground">データから読み取れた傾向です。気になるものは根拠のプレーを確かめられます。</p>
        </div>
        <div role="radiogroup" aria-label="表示するペア" className="flex gap-1 rounded-xl bg-muted p-1">
          {sides.map((s) => (
            <button
              key={s.id}
              role="radio"
              aria-checked={side === s.id}
              onClick={() => setSide(s.id)}
              className={cn(
                "flex items-center gap-2 rounded-lg px-3 py-1.5 text-sm transition",
                side === s.id ? "bg-card font-medium shadow-sm" : "text-muted-foreground hover:text-foreground",
              )}
            >
              <SideChip side={s.id} className="size-4 text-[10px]" />
              {s.label}
            </button>
          ))}
        </div>
      </div>
      <ul className="grid gap-3 md:grid-cols-2 lg:grid-cols-3">
        <AnimatePresence mode="popLayout" initial={false}>
          {shown.map((insight, i) => {
            const tone = TONE_META[insight.tone];
            const Icon = tone.icon;
            const href = insight.evidence.link
              ? `/matches/${matchId}/${insight.evidence.link.view}?${new URLSearchParams(insight.evidence.link.query)}`
              : null;
            return (
              <motion.li
                key={insight.id}
                layout
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0, transition: { delay: i * 0.04 } }}
                exit={{ opacity: 0, scale: 0.98 }}
                className="flex flex-col gap-3 rounded-2xl border bg-card p-5"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className={cn("inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium ring-1 ring-inset", tone.className)}>
                    <Icon className="size-3.5" aria-hidden />
                    {tone.label}
                  </span>
                  <span className="flex items-center gap-1.5 text-[11px] text-muted-foreground" title={SUPPORT_LABEL[insight.support]}>
                    <span className="flex gap-0.5" aria-hidden>
                      {[1, 2, 3].map((n) => (
                        <span
                          key={n}
                          className={cn("h-2.5 w-1 rounded-full", n <= SUPPORT_LEVEL[insight.support] ? "bg-foreground/60" : "bg-foreground/15")}
                        />
                      ))}
                    </span>
                    {SUPPORT_LABEL[insight.support]}
                  </span>
                </div>
                <h3 className="font-semibold leading-snug">{insight.title}</h3>
                <p className="text-sm leading-relaxed text-muted-foreground">{insight.body}</p>
                {href && (
                  <MatchLink href={href} className="mt-auto inline-flex w-fit items-center gap-1 text-sm font-medium text-primary hover:underline">
                    {insight.evidence.link?.view === "court" ? "コートで確かめる" : "該当ポイントを見る"}
                    <ArrowRight className="size-3.5" aria-hidden />
                  </MatchLink>
                )}
              </motion.li>
            );
          })}
        </AnimatePresence>
      </ul>
    </section>
  );
}
