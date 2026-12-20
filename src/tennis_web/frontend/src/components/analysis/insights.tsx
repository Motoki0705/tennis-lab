"use client";

import { ArrowDown, Dumbbell, Play, Sparkles, Target } from "lucide-react";

import type { InsightTone, PlayerInsight } from "@/lib/analysis/insights";
import type { PlayerCard } from "@/lib/analysis/players";
import { ANALYSIS_SECTIONS, sectionAnchor, type ImplementedSectionId } from "@/lib/analysis/sections";
import { cn } from "@/lib/utils";
import type { OpenDrawer } from "./drawer-state";

const TONE: Record<InsightTone, { label: string; icon: typeof Sparkles; className: string }> = {
  strength: { label: "強み", icon: Sparkles, className: "bg-emerald-50 text-emerald-800 ring-emerald-200" },
  issue: { label: "課題", icon: Target, className: "bg-rose-50 text-rose-800 ring-rose-200" },
  practice: { label: "次の練習", icon: Dumbbell, className: "bg-sky-50 text-sky-800 ring-sky-200" },
};

const SECTION_LABEL = Object.fromEntries(ANALYSIS_SECTIONS.map(({ id, label }) => [id, label])) as Record<ImplementedSectionId, string>;

/** 「今日の3つ」 of the selected player (`lib/analysis/insights.ts`). Renders nothing without a card. */
export function Insights({ insights, player, open, jump }: {
  insights: readonly PlayerInsight[];
  player: PlayerCard;
  open: OpenDrawer;
  jump: (id: ImplementedSectionId) => void;
}) {
  if (insights.length === 0) return null;
  return (
    <section aria-labelledby="insights-heading" className="flex flex-col gap-3" data-testid="insights">
      <h2 id="insights-heading" className="text-lg font-semibold">今日の{insights.length}つ</h2>
      <ul className="grid gap-3 md:grid-cols-3">
        {insights.map((insight) => {
          const tone = TONE[insight.tone];
          const Icon = tone.icon;
          const items = insight.items;
          return (
            <li key={insight.tone} className="flex flex-col gap-2 rounded-2xl border bg-card p-4" data-insight={insight.rule}>
              <span className={cn("inline-flex w-fit items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium ring-1 ring-inset", tone.className)}>
                <Icon className="size-3.5" aria-hidden />
                {tone.label}
              </span>
              <h3 className="font-semibold leading-snug">{insight.title}</h3>
              <p className="font-numeric text-xl font-semibold">{insight.figure}</p>
              <div className="mt-auto flex flex-wrap gap-x-4 gap-y-1 text-xs">
                <a
                  href={`#${sectionAnchor(insight.section)}`}
                  className="inline-flex min-h-11 items-center gap-1 text-muted-foreground underline-offset-2 hover:text-foreground hover:underline"
                  onClick={(event) => {
                    event.preventDefault();
                    jump(insight.section);
                  }}
                >
                  <ArrowDown className="size-3.5" aria-hidden />
                  {SECTION_LABEL[insight.section]}
                </a>
                {items && items.length > 0 && (
                  <button
                    type="button"
                    className="inline-flex min-h-11 items-center gap-1 text-muted-foreground underline-offset-2 hover:text-foreground hover:underline"
                    onClick={() => open({ kind: "list", list: { title: `${player.name}・${insight.title}（${items.length}）`, items } })}
                  >
                    <Play className="size-3.5" aria-hidden />
                    映像で見る（{items.length}）
                  </button>
                )}
              </div>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
