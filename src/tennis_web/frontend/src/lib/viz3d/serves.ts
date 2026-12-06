/**
 * Serves for the comparison view: deuce/ad court side by point won/lost.
 * The side and the outcome come from the backend (`serveSide` and
 * `pointOutcome` of PR #3632 for #3610); the view never derives them from the
 * coordinates or the score.
 */
import { countByReason, type MissingCount } from "./missing";
import { OUTCOME_CATEGORIES } from "./outcome";
import type { PointLink } from "./point-link";
import {
  type BounceMark,
  DEFAULT_TRAJECTORY_LIMIT,
  prepareTrajectories,
  problemCounts,
  type TrajectoryItem,
  type TrajectorySample,
} from "./trajectories";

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
  /** A missing path reported by the data source, separate from invalid samples. */
  trajectoryMissingReason?: string | null;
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

/** A serve as a trajectory item: coloured by the point result, unresolved when not confirmed. */
export function serveToTrajectory(serve: ServeItem): TrajectoryItem {
  return {
    id: serve.id,
    segments: serve.segments,
    category: serve.outcome ?? "unresolved",
    bounce: serve.bounce,
    point: serve.point,
    label: serve.label,
    details: [
      { label: "サイド", value: serve.serveSide ? SERVE_SIDE_LABEL[serve.serveSide] : "不明" },
      { label: "ポイント", value: serve.outcome ? SERVE_OUTCOME_LABEL[serve.outcome] : "未確定" },
      ...(serve.details ?? []),
    ],
  };
}

export type ServeDisplay = "grid" | "overlay";

export interface ServeLayoutOptions {
  display: ServeDisplay;
  serveNumber: "all" | 1 | 2;
  /** Court side filter; only the overlay uses it (the grid shows both sides). */
  serveSide: "all" | ServeSide;
  limit?: number;
}

export interface ServeLayout {
  /** Four cells in `SERVE_GRID` order, or one overlay panel. */
  panels: { key: string; items: TrajectoryItem[] }[];
  missing: MissingCount[];
  /** The serves not drawn because of their samples, by problem (their total is `counts.invalid`). */
  problems: MissingCount[];
  /** Single-sample pieces of the drawn serves, which have no line. */
  isolatedPoints: number;
  /** Every input serve is in exactly one of these counts. */
  counts: {
    total: number;
    drawn: number;
    /** Hidden by the serve number or side filter. */
    hiddenByFilter: number;
    /** Grid only: no court side, or no confirmed point result. */
    sideUnknown: number;
    outcomeUnknown: number;
    missing: number;
    invalid: number;
    overLimit: number;
  };
}

/**
 * What the serve view draws, for both displays: filter, then (grid) the 2 × 2
 * cells, then validation and the drawing limit through `prepareTrajectories`.
 * Every serve that is not drawn is counted.
 */
export function layoutServes(serves: readonly ServeItem[], options: ServeLayoutOptions): ServeLayout {
  const shown = serves.filter(
    (s) =>
      (options.serveNumber === "all" || s.serveNumber === options.serveNumber) &&
      (options.display === "grid" || options.serveSide === "all" || s.serveSide === options.serveSide),
  );
  const grid = options.display === "grid" ? groupServes(shown) : null;
  const candidates = grid ? shown.filter((s) => s.serveSide !== null && s.outcome !== null) : shown;
  const missing = candidates.flatMap((s) => s.trajectoryMissingReason ? [s.trajectoryMissingReason] : []);
  const drawable = candidates.filter((s) => !s.trajectoryMissingReason);
  const prepared = prepareTrajectories(drawable.map(serveToTrajectory), OUTCOME_CATEGORIES, options.limit ?? DEFAULT_TRAJECTORY_LIMIT);
  const cellOf = new Map(candidates.map((s) => [s.id, s.serveSide && s.outcome ? serveCellKey(s.serveSide, s.outcome) : null]));
  const panels = grid
    ? SERVE_GRID.map((c) => {
        const key = serveCellKey(c.serveSide, c.outcome);
        return { key, items: prepared.drawn.filter((i) => cellOf.get(i.id) === key) };
      })
    : [{ key: "overlay", items: prepared.drawn }];
  return {
    panels,
    missing: countByReason(missing),
    problems: problemCounts(prepared.invalid),
    isolatedPoints: prepared.isolatedPoints,
    counts: {
      total: serves.length,
      drawn: prepared.drawn.length,
      hiddenByFilter: serves.length - shown.length,
      sideUnknown: grid?.sideUnknown ?? 0,
      outcomeUnknown: grid?.outcomeUnknown ?? 0,
      missing: missing.length,
      invalid: prepared.invalid.length,
      overLimit: prepared.overLimit,
    },
  };
}
