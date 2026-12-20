import { Dumbbell, Sparkles, Target } from "lucide-react";

import type { PlayerCard } from "@/lib/analysis/players";
import type { Insight, InsightTone } from "@/lib/contract/types";
import { cn } from "@/lib/utils";

const TONE: Record<InsightTone, { label: string; icon: typeof Sparkles; className: string }> = {
  strength: { label: "強み", icon: Sparkles, className: "bg-emerald-50 text-emerald-800 ring-emerald-200" },
  issue: { label: "課題", icon: Target, className: "bg-rose-50 text-rose-800 ring-rose-200" },
  practice: { label: "次の練習", icon: Dumbbell, className: "bg-sky-50 text-sky-800 ring-sky-200" },
};
const TONE_ORDER: readonly InsightTone[] = ["strength", "issue", "practice"];
const SUPPORT_ORDER = { strong: 0, moderate: 1, weak: 2 } as const;

/**
 * Up to three insights for the selected player, strongest support first
 * within strength, issue and practice. The contract states an insight's pair
 * (`side`), not its player, so a pair's insights apply to both its players.
 */
export function playerInsights(insights: readonly Insight[], player: PlayerCard): Insight[] {
  return insights
    .filter((insight) => insight.side === player.side)
    .sort((a, b) => TONE_ORDER.indexOf(a.tone) - TONE_ORDER.indexOf(b.tone) || SUPPORT_ORDER[a.support] - SUPPORT_ORDER[b.support])
    .slice(0, 3);
}

/** "今日の3つ". Renders nothing when the player has no insight. */
export function Insights({ insights, player }: { insights: readonly Insight[]; player: PlayerCard }) {
  const shown = playerInsights(insights, player);
  if (shown.length === 0) return null;
  return (
    <section aria-labelledby="insights-heading" className="flex flex-col gap-3">
      <h2 id="insights-heading" className="text-lg font-semibold">今日の{shown.length}つ</h2>
      <ul className="grid gap-3 md:grid-cols-3">
        {shown.map((insight) => {
          const tone = TONE[insight.tone];
          const Icon = tone.icon;
          return (
            <li key={insight.id} className="flex flex-col gap-2 rounded-2xl border bg-card p-4">
              <span className={cn("inline-flex w-fit items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium ring-1 ring-inset", tone.className)}>
                <Icon className="size-3.5" aria-hidden />
                {tone.label}
              </span>
              <h3 className="font-semibold leading-snug">{insight.title}</h3>
              <p className="text-sm leading-relaxed text-muted-foreground">{insight.body}</p>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
