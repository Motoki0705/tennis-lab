import type { MatchDetail, MetricCell, MetricDefinition } from "@/lib/contract/types";
import { metricConditionLabel } from "@/lib/contract/metric-labels";
import { playerSide } from "@/lib/contract/metric-subject";
import { metricPresentation } from "@/lib/contract/statistics-copy";

import { MetricDetails, MetricSideValue } from "./metric-value";

export function PlayerMetrics({ match }: { match: MatchDetail }) {
  const definitions = new Map(match.metricDefinitions.filter((def) => def.scope === "player").map((def) => [def.id, def]));
  const rows = new Map<string, { definition: MetricDefinition; condition: string | null; cells: Map<string, MetricCell> }>();
  for (const cell of match.metrics) {
    if (cell.playerId === null || (cell.condition !== null &&
      cell.metricId !== "shot.type_share" && cell.metricId !== "point.terminal_cause_count")) continue;
    const definition = definitions.get(cell.metricId);
    if (!definition) throw new Error(`Missing player metric definition for ${cell.metricId}.`);
    const key = JSON.stringify([cell.metricId, cell.condition]);
    const row = rows.get(key) ?? { definition, condition: metricConditionLabel(cell), cells: new Map() };
    row.cells.set(cell.playerId, cell);
    rows.set(key, row);
  }
  if (!rows.size) return null;
  return (
    <details className="min-w-0 rounded-2xl border bg-card">
      <summary className="min-h-11 cursor-pointer px-4 py-3 text-base font-semibold">選手別に比べる</summary>
      <div className="overflow-x-auto">
        <table aria-label="選手別の統計" className="w-full text-left text-sm">
          <thead className="border-y bg-muted/40">
            <tr>
              <th scope="col" className="px-4 py-2">指標</th>
              {match.players.map(({ id, displayName }) => (
                <th key={id} scope="col" className="min-w-24 px-3 py-2">{displayName}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {[...rows].map(([key, { definition, condition, cells }]) => (
              <tr key={key} className="border-b align-top last:border-b-0">
                <th scope="row" className="min-w-32 px-4 py-3 font-medium">
                  {metricPresentation(definition.id).label}
                  {condition && <span className="block text-xs font-normal text-muted-foreground">{condition}</span>}
                </th>
                {match.players.map(({ id }) => {
                  const cell = cells.get(id);
                  return <td key={id} className="px-3 py-3">
                    {cell ? (
                      <>
                        <MetricSideValue def={definition} cell={cell} side={playerSide(match.sides, id)} />
                        <MetricDetails unit={definition.unit} value={cell.value} evidence={cell.evidence} />
                      </>
                    ) : "—"}
                  </td>;
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}
