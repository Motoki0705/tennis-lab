"use client";

import { useState } from "react";

import { MetricDetails, MetricSideValue } from "@/components/metrics/metric-value";
import { metricConditionLabel } from "@/lib/contract/metric-labels";
import { metricSubject, type MetricSubject } from "@/lib/contract/metric-subject";
import { metricPresentation } from "@/lib/contract/statistics-copy";
import type { MetricCell, MetricDefinition, SideId } from "@/lib/contract/types";

export function CourtMetrics({ definitions, cells, subject, side }: {
  definitions: MetricDefinition[];
  cells: MetricCell[];
  subject: MetricSubject;
  side: SideId | null;
}) {
  const [metricId, setMetricId] = useState<string | null>(null);
  const scope = subject === "A" || subject === "B" ? "side" : "player";
  const available = definitions.filter((definition) => definition.scope === scope);
  const definition = available.find(({ id }) => id === metricId) ?? available[0];
  if (!definition) return null;
  const shown = cells.filter((cell) => cell.metricId === definition.id && metricSubject(cell) === subject);
  return (
    <details className="rounded-2xl border bg-card p-4">
      <summary className="cursor-pointer text-sm font-medium">条件別の得点・ミス率</summary>
      <label className="mt-3 flex flex-col gap-1.5 text-xs font-medium text-muted-foreground">
        指標
        <select className="min-h-9 max-w-full rounded-lg border bg-card px-2 text-sm text-foreground"
          value={definition.id} onChange={(event) => setMetricId(event.target.value)}>
          {available.map(({ id }) => <option key={id} value={id}>{metricPresentation(id).label}</option>)}
        </select>
      </label>
      <ul className="mt-2 divide-y" aria-label={metricPresentation(definition.id).label}>
        {shown.map((cell) => (
          <li key={cell.condition} className="grid grid-cols-2 items-start gap-2 py-2 text-xs">
            <span>{metricConditionLabel(cell)}</span>
            <div className="min-w-0">
              <MetricSideValue def={definition} cell={cell} side={side} />
              <MetricDetails unit={definition.unit} value={cell.value} evidence={cell.evidence} />
            </div>
          </li>
        ))}
      </ul>
    </details>
  );
}
