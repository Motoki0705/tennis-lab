import { ChevronDown } from "lucide-react";

import { SideChip } from "@/components/match/side-chip";
import { comparisonMetrics } from "@/lib/contract/metric-comparison";
import { metricPresentation } from "@/lib/contract/statistics-copy";
import type { MatchDetail, MetricGroup } from "@/lib/contract/types";
import { cn } from "@/lib/utils";
import { MetricEvidenceDetails, MetricSideValue } from "./metric-value";

const GROUP_LABEL: Record<MetricGroup, string> = {
  scoring: "得点",
  serve: "サーブ",
  return: "レシーブ",
  rally: "ラリー",
};

const COMPARISON_GRID = "grid grid-cols-2 items-center gap-x-4 px-4 sm:grid-cols-[minmax(0,2fr)_minmax(0,3fr)_minmax(0,3fr)_1rem] sm:px-5";

export function MetricBoard({ match }: { match: MatchDetail }) {
  const rows = comparisonMetrics(match);
  const groups = (Object.keys(GROUP_LABEL) as MetricGroup[])
    .map((group) => ({ group, rows: rows.filter(({ definition }) => definition.group === group) }))
    .filter((g) => g.rows.length > 0);
  return (
    <section className="flex scroll-mt-16 flex-col gap-4" aria-labelledby="metrics-heading">
      <h2 id="metrics-heading" className="text-lg font-semibold">数字で比べる</h2>
      <div className="overflow-hidden rounded-2xl border bg-card">
        <div className={cn(COMPARISON_GRID, "border-b px-4 py-3")}>
          <span className="hidden sm:block" />
          {match.sides.map((side) => (
            <span key={side.id} className="flex min-w-0 items-center gap-2 text-sm font-medium">
              <SideChip side={side.id} className="shrink-0" />
              <span className="wrap-anywhere">{side.label}</span>
            </span>
          ))}
        </div>
        {groups.map(({ group, rows }) => (
          <div key={group}>
            <h3 className="bg-muted px-4 py-2 text-xs font-semibold text-foreground sm:px-5">
              {GROUP_LABEL[group]}
            </h3>
            <ul className="divide-y">
              {rows.map(({ definition, cells }) => {
                const { label, description } = metricPresentation(definition.id);
                return (
                  <li key={definition.id}>
                    <details className="group/metric">
                      <summary className={cn(COMPARISON_GRID, "min-h-11 cursor-pointer list-none gap-y-2 py-3 hover:bg-muted/50 focus-visible:outline-2 focus-visible:outline-offset-[-2px] [&::-webkit-details-marker]:hidden")}>
                        <span className="col-span-2 flex items-center justify-between gap-2 text-sm font-semibold sm:col-span-1">
                          {label}
                          <ChevronDown aria-hidden className="size-4 shrink-0 text-muted-foreground transition-transform group-open/metric:rotate-180 motion-reduce:transition-none sm:hidden" />
                        </span>
                        <MetricSideValue def={definition} cell={cells.A} side="A" />
                        <MetricSideValue def={definition} cell={cells.B} side="B" />
                        <ChevronDown aria-hidden className="hidden size-4 text-muted-foreground transition-transform group-open/metric:rotate-180 motion-reduce:transition-none sm:block" />
                      </summary>
                      <div className="space-y-3 border-t bg-muted/35 px-4 py-3 sm:px-5">
                        <p className="text-sm">{description}</p>
                        <div className="grid grid-cols-2 gap-x-4">
                          {match.sides.map((side) => {
                            const { value, evidence } = cells[side.id];
                            return (
                              <div key={side.id} className="min-w-0 space-y-1">
                                <p className="flex items-center gap-1.5 text-xs font-medium">
                                  <SideChip side={side.id} className="size-4 text-[10px]" />
                                  ペア{side.id}
                                </p>
                                <MetricEvidenceDetails unit={definition.unit} value={value} evidence={evidence} />
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    </details>
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </div>
    </section>
  );
}
