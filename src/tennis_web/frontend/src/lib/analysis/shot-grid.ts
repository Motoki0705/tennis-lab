/**
 * The stroke × contact-zone grid of one player. Each cell is the saved
 * `shot.miss_rate` player cell for `stroke=…&zone=…` (its practical counts,
 * the same reading `checkRowsAgainstCells` matches to the rows), and lists
 * the rows behind it with `rowsUnder`, misses first, so a tap can open them.
 */
import { playerSubject } from "@/lib/contract/metric-subject";
import {
  ANALYSIS_STROKES, CONTACT_ZONES, practicalOutcomeGroup, rowsUnder, shotConditionKey, type ShotMetricTable,
} from "@/lib/contract/shot-analysis";
import type { AnalysisStroke, ContactZone, ShotAnalysisRow } from "@/lib/contract/types";

export interface GridShot {
  shotId: string;
  pointId: string | null;
  miss: boolean;
}

export interface GridCell {
  stroke: AnalysisStroke;
  zone: ContactZone;
  /** Shots with a practical result. */
  n: number;
  /** Misses among them. */
  m: number;
  estimated: boolean;
  shots: GridShot[];
}

/** Names a cell, e.g. when the person chooses it. */
export const cellKey = ({ stroke, zone }: Pick<GridCell, "stroke" | "zone">) => `${stroke}:${zone}`;

/** Rows ordered from the net to behind the baseline; columns in stroke order. */
export interface ShotGrid {
  rows: { zone: ContactZone; cells: GridCell[] }[];
  estimated: boolean;
  /** Shots counted in any cell. */
  total: number;
}

export function shotGrid(table: ShotMetricTable, rows: readonly ShotAnalysisRow[], playerId: string): ShotGrid {
  const subject = playerSubject(playerId);
  const cellsOf = table[subject];
  if (cellsOf === undefined) throw new Error(`The shot analysis has no cells for player ${playerId}.`);
  const all = [...rows];
  const gridRows = CONTACT_ZONES.map((zone) => ({
    zone,
    cells: ANALYSIS_STROKES.map((stroke): GridCell => {
      const { practical } = cellsOf[shotConditionKey({ stroke, zone })].miss.evidence;
      const counted = rowsUnder(all, subject, { stroke, zone }).filter((row) => practicalOutcomeGroup(row.practicalOutcome) !== "unresolved");
      const shots = counted
        .map((row) => ({ shotId: row.id, pointId: row.pointId, miss: practicalOutcomeGroup(row.practicalOutcome) === "miss" }))
        .sort((a, b) => Number(b.miss) - Number(a.miss));
      if (shots.length !== practical.denominator || shots.filter((s) => s.miss).length !== practical.numerator) {
        throw new Error(`The ${stroke} shots of ${playerId} in ${zone} disagree with their miss rate.`);
      }
      return { stroke, zone, n: practical.denominator, m: practical.numerator, estimated: practical.estimatedCount > 0, shots };
    }),
  }));
  const cells = gridRows.flatMap(({ cells }) => cells);
  return { rows: gridRows, estimated: cells.some((cell) => cell.n > 0 && cell.estimated), total: cells.reduce((sum, cell) => sum + cell.n, 0) };
}

/**
 * The grid without the strokes and zones where the player has no counted
 * shot, in the same order. Only a grid with a counted shot is trimmed.
 */
export function trimGrid(grid: ShotGrid): ShotGrid {
  if (grid.total === 0) throw new Error("An empty grid has nothing to show.");
  const strokes = new Set(grid.rows.flatMap(({ cells }) => cells.filter(({ n }) => n > 0).map(({ stroke }) => stroke)));
  const rows = grid.rows
    .filter(({ cells }) => cells.some(({ n }) => n > 0))
    .map(({ zone, cells }) => ({ zone, cells: cells.filter(({ stroke }) => strokes.has(stroke)) }));
  return { ...grid, rows };
}
