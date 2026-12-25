"use client";

import { ArrowDown, Dumbbell, ListVideo, Sparkles, Target } from "lucide-react";

import type { InsightTone, PlayerInsight } from "@/lib/analysis/insights";
import type { PlayerCard } from "@/lib/analysis/players";
import { ANALYSIS_SECTIONS, type SectionId, sectionAnchor } from "@/lib/analysis/sections";
import { cn } from "@/lib/utils";

import type { OpenDrawer } from "./drawer-state";
import { SURFACE } from "./section";

const TONE: Record<InsightTone, { label: string; icon: typeof Sparkles; className: string }> = {
  strength: { label: "強み", icon: Sparkles, className: "bg-shot-success/20 text-[#7ce3cd]" },
  issue: { label: "課題", icon: Target, className: "bg-shot-miss/22 text-[#c9beff]" },
  practice: { label: "次の練習", icon: Dumbbell, className: "bg-primary/14 text-primary" },
};

const SECTION_LABEL = Object.fromEntries(ANALYSIS_SECTIONS.map(({ id, label }) => [id, label])) as Record<SectionId, string>;
const ACTION = "inline-flex h-10 items-center gap-1.5 rounded-xl px-2.5 text-xs text-muted-foreground outline-none hover:bg-white/8 hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/60";

/** 「今日の3つ」 of the selected player (`lib/analysis/insights.ts`). Renders nothing without a card. */
export function Insights({ insights, player, open, jump }: {
  insights: readonly PlayerInsight[];
  player: PlayerCard;
  open: OpenDrawer;
  jump: (id: SectionId) => void;
}) {
  if (insights.length === 0) return null;
  return (
    <section aria-labelledby="insights-heading" className="@container flex flex-col gap-3" data-testid="insights">
      <h2 id="insights-heading" className="text-xl leading-tight font-bold">今日の{insights.length}つ</h2>
      <ul className="grid gap-2 @2xl:grid-cols-3">
        {insights.map((insight) => {
          const tone = TONE[insight.tone];
          const Icon = tone.icon;
          const items = insight.items;
          return (
            <li key={insight.tone} className={cn(SURFACE, "grid grid-cols-[2.5rem_minmax(0,1fr)] gap-x-3 px-4 pt-4 pb-1.5")} data-insight={insight.rule}>
              <span className={cn("grid size-10 place-items-center rounded-xl", tone.className)}><Icon className="size-5" aria-hidden /></span>
              <div className="flex min-w-0 flex-col gap-1">
                <span className="text-[11px] leading-none text-muted-foreground">{tone.label}</span>
                <h3 className="text-[15px] leading-snug font-semibold">{insight.title}</h3>
                <p className="font-numeric text-sm text-foreground/80">{insight.figure}</p>
                <div className="-ml-2.5 flex flex-wrap">
                  <a href={`#${sectionAnchor(insight.section)}`} className={ACTION}
                    onClick={(event) => {
                      event.preventDefault();
                      jump(insight.section);
                    }}>
                    <ArrowDown className="size-3.5" aria-hidden />{SECTION_LABEL[insight.section]}
                  </a>
                  {items && items.length > 0 && (
                    <button type="button" className={ACTION}
                      onClick={() => open({ kind: "list", list: { title: `${player.name}・${insight.title}（${items.length}）`, items } })}>
                      <ListVideo className="size-3.5" aria-hidden />ポイントで見る（{items.length}）
                    </button>
                  )}
                </div>
              </div>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
