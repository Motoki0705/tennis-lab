/**
 * A player's serves from `/serves`, counted per court side. The attribution,
 * side, result and point outcome are each row's `practicalPopulation`, the
 * reading the saved serve cells use; rows without one are not part of it.
 * Lets are left out.
 *
 * - 1st serve in: the serves the server counts in the player's saved `serve.first_in_rate`
 *   (`firstServe`), so the sides add up to the key number. The row's `serveNumber` does not decide
 *   it: the rate also needs a usable number, a known result and serves that agree within the point.
 * - Points won: points the player served on that side (one per point) whose outcome is known.
 *   A point's side is the side any of its serves gives; two different sides stop the page.
 */
import { facingUp } from "@/lib/court/geometry";
import type { ServeAnalysisRow, ServeSide } from "@/lib/contract/types";
import type { Share } from "./small-sample";

export const SERVE_SIDE_LABEL: Record<ServeSide, string> = { deuce: "デュース", ad: "アド" };

export interface ServeLanding {
  /** Facing up: the server hits towards +y. */
  x: number;
  y: number;
  result: "in" | "fault";
  serveNumber: 1 | 2 | null;
  pointId: string | null;
  shotId: string | null;
}

export interface ServeSummary {
  sides: Record<ServeSide, { firstIn: Share; won: Share }>;
  /** Serves and served points whose court side is unknown: with the two sides they add up to the key numbers. */
  unknownSide: { firstIn: Share; won: Share };
  landings: ServeLanding[];
  /** Serves the player hit (lets included), for the empty state. */
  attempts: number;
  estimated: boolean;
}

export function serveSummary(rows: readonly ServeAnalysisRow[], playerId: string): ServeSummary {
  const own = rows.filter((row) => row.practicalPopulation?.playerId === playerId);
  const sides = { deuce: { firstIn: { n: 0, m: 0 }, won: { n: 0, m: 0 } }, ad: { firstIn: { n: 0, m: 0 }, won: { n: 0, m: 0 } } };
  const unknownSide = { firstIn: { n: 0, m: 0 }, won: { n: 0, m: 0 } };
  const points = new Map<string, { side: ServeSide | null; won: boolean }>();
  const landings: ServeLanding[] = [];
  let estimated = false;
  for (const { practicalPopulation: population, outcome } of rows) {
    if (population?.firstServe?.playerId !== playerId) continue;
    const counts = population.serveSide === null ? unknownSide.firstIn : sides[population.serveSide].firstIn;
    counts.n++;
    counts.m += Number(population.firstServe.result === "in");
    estimated ||= population.resultSources.length > 0 || outcome.kind === "reference";
  }
  for (const row of own) {
    const population = row.practicalPopulation!;
    const result = population.result;
    if (result === "let") continue;
    if (population.pointOutcome !== null && row.pointId !== null) {
      const known = points.get(row.pointId);
      const entry = { side: population.serveSide, won: population.pointOutcome === "won" };
      // A serve whose contact gives no side (e.g. its contact X is missing) leaves the point's side to its other serves.
      const sidesDiffer = known !== undefined && known.side !== null && entry.side !== null && known.side !== entry.side;
      if (known && (sidesDiffer || known.won !== entry.won)) {
        throw new Error(`The serves of point ${row.pointId} disagree on its side or outcome.`);
      }
      points.set(row.pointId, { side: entry.side ?? known?.side ?? null, won: entry.won });
      estimated ||= population.resultSources.includes("inferred_winner");
    }
    if (row.landing !== null && result !== null && population.serverTeam !== null) {
      const { x, y } = facingUp(population.serverTeam, row.landing.x, row.landing.y);
      landings.push({ x, y, result, serveNumber: row.serveNumber, pointId: row.pointId, shotId: row.shotId });
      estimated ||= row.landing.source === "estimated";
    }
  }
  for (const { side, won } of points.values()) {
    const counts = side === null ? unknownSide.won : sides[side].won;
    counts.n++;
    counts.m += Number(won);
  }
  return { sides, unknownSide, landings, attempts: own.length, estimated };
}
