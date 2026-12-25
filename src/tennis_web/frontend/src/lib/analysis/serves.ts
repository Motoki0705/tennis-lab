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
import type { ServeAnalysisRow, ServeSide } from "@/lib/contract/types";
import type { Share } from "./small-sample";

export const SERVE_SIDE_LABEL: Record<ServeSide, string> = { deuce: "デュース", ad: "アド" };

/** How the serve numbers read one serve (`practicalPopulation`). Lets have none. */
export interface ServeView {
  playerId: string | null;
  side: ServeSide | null;
  /** The serve is one of a player's 1st serve rate, and was in. */
  first: { playerId: string; in: boolean } | null;
  /** The server won the point; null when nobody knows. */
  won: boolean | null;
}

export function serveView(population: NonNullable<ServeAnalysisRow["practicalPopulation"]>): ServeView | null {
  const { playerId, serveSide, firstServe, pointOutcome, result } = population;
  if (result === "let") return null;
  return {
    playerId, side: serveSide,
    first: firstServe && { playerId: firstServe.playerId, in: firstServe.result === "in" },
    won: pointOutcome && pointOutcome === "won",
  };
}

export interface ServeSummary {
  sides: Record<ServeSide, { firstIn: Share; won: Share }>;
  /** Serves and served points whose court side is unknown: with the two sides they add up to the key numbers. */
  unknownSide: { firstIn: Share; won: Share };
  /** Serves the player hit (lets included), for the empty state. */
  attempts: number;
  /** The same by court side, without the lets. */
  hits: Record<ServeSide | "unknown", number>;
  estimated: boolean;
}

export function serveSummary(rows: readonly ServeAnalysisRow[], playerId: string): ServeSummary {
  const own = rows.filter((row) => row.practicalPopulation?.playerId === playerId);
  const sides = { deuce: { firstIn: { n: 0, m: 0 }, won: { n: 0, m: 0 } }, ad: { firstIn: { n: 0, m: 0 }, won: { n: 0, m: 0 } } };
  const unknownSide = { firstIn: { n: 0, m: 0 }, won: { n: 0, m: 0 } };
  const hits = { deuce: 0, ad: 0, unknown: 0 };
  const points = new Map<string, { side: ServeSide | null; won: boolean }>();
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
    if (population.result === "let") continue;
    hits[population.serveSide ?? "unknown"]++;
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
  }
  for (const { side, won } of points.values()) {
    const counts = side === null ? unknownSide.won : sides[side].won;
    counts.n++;
    counts.m += Number(won);
  }
  return { sides, unknownSide, attempts: own.length, hits, estimated };
}
