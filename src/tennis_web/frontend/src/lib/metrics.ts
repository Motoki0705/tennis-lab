import type { MetricCell, MetricValue, SideId } from "@/lib/contract/types";

export function wholeMatchTeamValues(metrics: readonly MetricCell[]) {
  const values = new Map<string, Partial<Record<SideId, MetricValue>>>();
  for (const { metricId, side, value, evidence } of metrics) {
    if (side === null || (evidence !== null && Object.keys(evidence.filters).length > 0)) continue;
    const pair = values.get(metricId) ?? {};
    if (pair[side] !== undefined) throw new Error(`Multiple whole-match values for ${metricId}/${side}`);
    pair[side] = value;
    values.set(metricId, pair);
  }
  return values;
}
