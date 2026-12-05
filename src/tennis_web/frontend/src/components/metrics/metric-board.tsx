import { CircleHelp } from "lucide-react";

import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { comparisonMetrics } from "@/lib/contract/metric-comparison";
import type { MatchDetail, MetricGroup } from "@/lib/contract/types";
import { SideChip } from "@/components/match/side-chip";
import { MetricSideValue } from "./metric-value";
import { ValueKindLegend } from "./value-kind";

const GROUP_LABEL: Record<MetricGroup, string> = {
  scoring: "得点",
  serve: "サーブ",
  return: "レシーブ",
  rally: "ラリー",
};

export function MetricBoard({ match }: { match: MatchDetail }) {
  const rows = comparisonMetrics(match);
  const groups = (Object.keys(GROUP_LABEL) as MetricGroup[])
    .map((group) => ({ group, rows: rows.filter(({ definition }) => definition.group === group) }))
    .filter((g) => g.rows.length > 0);
  return (
    <section className="flex flex-col gap-4" aria-labelledby="metrics-heading">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 id="metrics-heading" className="text-lg font-semibold">
            数字で比べる
          </h2>
          <p className="text-sm text-muted-foreground">左がペアA、右がペアBです。</p>
        </div>
        <ValueKindLegend />
      </div>
      <div className="overflow-hidden rounded-2xl border bg-card">
        <div className="grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)] gap-4 border-b bg-card px-4 py-2.5 sm:grid-cols-[12rem_minmax(0,1fr)_minmax(0,1fr)] sm:px-5">
          <span className="hidden sm:block" />
          {match.sides.map((s) => (
            <span key={s.id} className="flex items-center gap-2 text-sm font-medium">
              <SideChip side={s.id} />
              {s.label}
            </span>
          ))}
        </div>
        {groups.map(({ group, rows }) => (
          <div key={group}>
            <h3 className="bg-muted/50 px-4 py-1.5 text-xs font-medium tracking-wide text-muted-foreground sm:px-5">
              {GROUP_LABEL[group]}
            </h3>
            <ul className="divide-y">
              {rows.map(({ definition: def, values, usesReviewedWinners }) => (
                <li
                  key={def.id}
                  className="grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)] gap-x-4 gap-y-2 px-4 py-3.5 sm:grid-cols-[12rem_minmax(0,1fr)_minmax(0,1fr)] sm:px-5"
                >
                  <div className="col-span-2 flex items-start gap-1 sm:col-span-1">
                    <div className="flex min-w-0 flex-col gap-1">
                      <span className="text-sm font-medium">{def.label}</span>
                      {usesReviewedWinners && <span className="text-[11px] text-muted-foreground">勝敗は人手確定</span>}
                    </div>
                    <Tooltip>
                      <TooltipTrigger className="mt-0.5 text-muted-foreground hover:text-foreground" aria-label={`${def.label}の説明`}>
                        <CircleHelp className="size-3.5" />
                      </TooltipTrigger>
                      <TooltipContent className="max-w-64">{def.description}</TooltipContent>
                    </Tooltip>
                  </div>
                  <MetricSideValue def={def} value={values.A} side="A" />
                  <MetricSideValue def={def} value={values.B} side="B" />
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>
    </section>
  );
}
