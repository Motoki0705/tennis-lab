/**
 * Serves for the comparison view: deuce/ad court side by point won/lost.
 * The side and the outcome come from the backend (`serveSide` and
 * `pointOutcome` of PR #3632 for #3610); the view never derives them from the
 * coordinates or the score.
 */
import type { PointLink } from "./point-link";
import type { BounceMark, TrajectorySample } from "./trajectories";

export type ServeSide = "deuce" | "ad";
export type ServeOutcome = "won" | "lost";

export const SERVE_SIDE_LABEL: Record<ServeSide, string> = { deuce: "デュース", ad: "アド" };
export const SERVE_OUTCOME_LABEL: Record<ServeOutcome, string> = { won: "得点", lost: "失点" };

export interface ServeItem {
  id: string;
  /** `null` when the backend could not resolve the court side. */
  serveSide: ServeSide | null;
  /** The server's point result. `null` when the winner is not confirmed. */
  outcome: ServeOutcome | null;
  /** 1st or 2nd serve; `null` when unknown. */
  serveNumber: 1 | 2 | null;
  segments: readonly (readonly TrajectorySample[])[];
  bounce: BounceMark | null;
  point: PointLink | null;
  label: string;
  details?: readonly { label: string; value: string }[];
}

export const SERVE_GRID: readonly { serveSide: ServeSide; outcome: ServeOutcome }[] = [
  { serveSide: "deuce", outcome: "won" },
  { serveSide: "deuce", outcome: "lost" },
  { serveSide: "ad", outcome: "won" },
  { serveSide: "ad", outcome: "lost" },
];

export type ServeCellKey = `${ServeSide}-${ServeOutcome}`;

export function serveCellKey(serveSide: ServeSide, outcome: ServeOutcome): ServeCellKey {
  return `${serveSide}-${outcome}`;
}

export interface ServeGroups {
  cells: Record<ServeCellKey, ServeItem[]>;
  /** Serves left out of the grid because the court side is unknown. */
  sideUnknown: number;
  /** Serves with a known side but an unconfirmed outcome. */
  outcomeUnknown: number;
}

/** Splits serves into the 2 × 2 grid; every serve lands in exactly one count. */
export function groupServes(serves: readonly ServeItem[]): ServeGroups {
  const cells = Object.fromEntries(SERVE_GRID.map((c) => [serveCellKey(c.serveSide, c.outcome), []])) as unknown as Record<
    ServeCellKey,
    ServeItem[]
  >;
  let sideUnknown = 0;
  let outcomeUnknown = 0;
  for (const serve of serves) {
    if (serve.serveSide === null) sideUnknown += 1;
    else if (serve.outcome === null) outcomeUnknown += 1;
    else cells[serveCellKey(serve.serveSide, serve.outcome)].push(serve);
  }
  return { cells, sideUnknown, outcomeUnknown };
}
