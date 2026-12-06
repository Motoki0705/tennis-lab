import type { MatchDetail, MetricCell, MetricDefinition, SideId } from "./types";
import { metricCellKey } from "./metric-subject";

type ComparisonRow = { definition: MetricDefinition; cells: Record<SideId, MetricCell> };

export function comparisonMetrics({ metricDefinitions, metrics }: Pick<MatchDetail, "metricDefinitions" | "metrics">): ComparisonRow[] {
  const definitions = new Set(metricDefinitions.map((definition) => JSON.stringify([definition.id, definition.scope])));
  const cells = new Map<string, MetricCell>();
  for (const cell of metrics) {
    const key = metricCellKey(cell);
    if (cells.has(key)) throw new Error(`Duplicate metric cell ${key}`);
    const scope = cell.side !== null ? "side" : cell.playerId !== null ? "player" : "match";
    if ((cell.side !== null && cell.playerId !== null) || !definitions.has(JSON.stringify([cell.metricId, scope]))) {
      throw new Error(`Invalid metric scope for ${key}`);
    }
    cells.set(key, cell);
  }

  const rows: ComparisonRow[] = [];
  for (const definition of metricDefinitions) {
    if (definition.scope !== "side") continue;
    const a = cells.get(JSON.stringify([definition.id, "A", null, null]));
    const b = cells.get(JSON.stringify([definition.id, "B", null, null]));
    if (!a && !b) continue;
    if (!a || !b) throw new Error(`Metric ${definition.id} needs both comparison sides`);
    rows.push({
      definition,
      cells: { A: a, B: b },
    });
  }
  return rows;
}
