/**
 * Who ended a point and how, read from the point list of the match detail.
 *
 * A point ends with an error when its terminal cause is a net, an out or a
 * double fault. The erring player is the hitter of the last shot (the server
 * for a double fault), on the losing side. A winner or an unreturned ball is
 * credited to the hitter of the last shot on the winning side. Points whose
 * winner or cause is unknown have no finish.
 */
import type { Point, SideId, TerminalCause } from "@/lib/contract/types";

/** Causes in which the losing side made the error, as the loss breakdown groups them. */
export const OWN_ERROR_KINDS = ["net_error", "out_long", "out_wide", "out_both", "double_fault"] as const satisfies readonly TerminalCause[];
export type OwnErrorKind = (typeof OWN_ERROR_KINDS)[number];

export const OWN_ERROR_LABEL: Record<OwnErrorKind, string> = {
  net_error: "ネット",
  out_long: "ロング",
  out_wide: "サイド",
  out_both: "ロング＋サイド",
  double_fault: "ダブルフォルト",
};

/** Categorical fills in a fixed order, shared by every section that colours an error by its kind. */
export const OWN_ERROR_FILL: Record<OwnErrorKind, string> = {
  net_error: "var(--loss-1)",
  out_long: "var(--loss-2)",
  out_wide: "var(--loss-3)",
  out_both: "var(--loss-4)",
  double_fault: "var(--loss-5)",
};

export function isOwnErrorKind(cause: TerminalCause): cause is OwnErrorKind {
  return (OWN_ERROR_KINDS as readonly string[]).includes(cause);
}

const WINNING_CAUSES: readonly TerminalCause[] = ["winner", "unreturned"];

export interface PointFinish {
  winner: SideId;
  loser: SideId;
  cause: TerminalCause;
  /** "error": the loser's own net, out or double fault. "winner": a winner or unreturned ball. "other": anything else. */
  kind: "error" | "winner" | "other";
  /** The player who made the error or hit the winner; null when the shot's hitter is not identified. */
  by: string | null;
  /** The winner or the hitter was estimated rather than confirmed. */
  estimated: boolean;
}

/** The finish of a point, or null when its winner or terminal cause is unknown. */
export function pointFinish(point: Point): PointFinish | null {
  if (point.winner === null || point.terminalCause === "unknown") return null;
  const winner = point.winner.side;
  const loser: SideId = winner === "A" ? "B" : "A";
  const cause = point.terminalCause;
  const winnerEstimated = point.winner.status === "estimated";
  if (cause === "double_fault") {
    const server = point.server;
    const by = server !== null && server.side === loser ? server.playerId : null;
    return { winner, loser, cause, kind: "error", by, estimated: winnerEstimated };
  }
  const last = point.shots.at(-1);
  const hitterOf = (side: SideId) => (last && last.hitter.side === side ? last.hitter.playerId : null);
  const hitterEstimated = last?.hitter.status === "estimated";
  if (isOwnErrorKind(cause)) {
    const by = hitterOf(loser);
    return { winner, loser, cause, kind: "error", by, estimated: winnerEstimated || (by !== null && hitterEstimated) };
  }
  if (WINNING_CAUSES.includes(cause)) {
    const by = hitterOf(winner);
    return { winner, loser, cause, kind: "winner", by, estimated: winnerEstimated || (by !== null && hitterEstimated) };
  }
  return { winner, loser, cause, kind: "other", by: null, estimated: winnerEstimated };
}

/** The points a player lost by their own error, by kind, and the lost points of the pair they come from. */
export interface OwnErrors {
  /**
   * Points the player's pair lost whose ending is attributable: a known
   * cause, and for an error a known erring player. Null without a side.
   */
  lostPoints: string[] | null;
  /** Points lost by the player's own error, by kind, in point order. */
  byKind: Record<OwnErrorKind, string[]>;
  /**
   * Points of the match whose ending is not attributable (no finish, or an
   * error without its player), and those of them the pair is known to have
   * lost (null without a side). The breakdowns leave them out; 「データについて」 counts them.
   */
  unattributed: { all: number; lost: number | null };
  /** Some counted point has an estimated winner or hitter. */
  estimated: boolean;
}

export function ownErrors(points: readonly Point[], playerId: string, side: SideId | null): OwnErrors {
  const byKind = Object.fromEntries(OWN_ERROR_KINDS.map((kind) => [kind, [] as string[]])) as Record<OwnErrorKind, string[]>;
  const lostPoints: string[] = [];
  const unattributed = { all: 0, lost: side === null ? null : 0 };
  let estimated = false;
  for (const point of points) {
    const finish = pointFinish(point);
    if (finish === null || (finish.kind === "error" && finish.by === null)) {
      unattributed.all++;
      if (unattributed.lost !== null && point.winner !== null && point.winner.side !== side) unattributed.lost++;
    }
    if (finish === null) continue;
    const mine = finish.kind === "error" && finish.by === playerId;
    if (mine) {
      byKind[finish.cause as OwnErrorKind].push(point.id);
      estimated ||= finish.estimated;
    }
    if (side !== null && finish.loser === side && (finish.kind !== "error" || finish.by !== null)) {
      lostPoints.push(point.id);
      estimated ||= finish.estimated;
    }
  }
  return { lostPoints: side === null ? null : lostPoints, byKind, unattributed, estimated };
}
