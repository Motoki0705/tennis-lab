import type { MatchDetail, MetricCell, MetricDefinition, MetricValue, SideId } from "./types";

type ComparisonRow = { definition: MetricDefinition; values: Record<SideId, MetricValue>; usesReviewedWinners: boolean };

function cellKey(metricId: string, side: SideId | null, condition: string | null): string {
  return JSON.stringify([metricId, side, condition]);
}

export function comparisonMetrics({ metricDefinitions, metrics }: Pick<MatchDetail, "metricDefinitions" | "metrics">): ComparisonRow[] {
  const definitions = new Map(metricDefinitions.map((definition) => [definition.id, definition]));
  const cells = new Map<string, MetricCell>();
  for (const cell of metrics) {
    const key = cellKey(cell.metricId, cell.side, cell.condition);
    if (cells.has(key)) throw new Error(`Duplicate metric cell ${key}`);
    const definition = definitions.get(cell.metricId);
    if (!definition || (definition.scope === "side") !== (cell.side !== null)) {
      throw new Error(`Invalid metric scope for ${key}`);
    }
    cells.set(key, cell);
  }

  const rows: ComparisonRow[] = [];
  for (const definition of metricDefinitions) {
    if (definition.scope !== "side") continue;
    const a = cells.get(cellKey(definition.id, "A", null));
    const b = cells.get(cellKey(definition.id, "B", null));
    if (!a && !b) continue;
    if (!a || !b) throw new Error(`Metric ${definition.id} needs both comparison sides`);
    rows.push({
      definition,
      values: { A: a.value, B: b.value },
      usesReviewedWinners: a.evidence?.winnerSource === "projects_json" || b.evidence?.winnerSource === "projects_json",
    });
  }
  return rows;
}
