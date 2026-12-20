/**
 * The four key numbers of a player. Three come from the saved player cells of
 * the match detail; the API has no player cell for the fourth, so it is
 * counted from the point list (see `point-finish.ts`).
 *
 * | number | source |
 * |---|---|
 * | 1stサーブの確率 | `serve.first_in_rate`, player cell: first serves in / first serves with a known result |
 * | サーブ時の得点率 | `serve.point_win_rate`, player cell: points won / points the player served |
 * | レシーブミス率 | `return.in_play_rate`, player cell, complemented: serves in the player could not return (aces included) / serves in to the player |
 * | 失点のうち自分のミスの割合 | points: lost by the player's own net, out or double fault / points the pair lost with an attributable ending |
 *
 * The demo writes the first two under its own IDs, mapped by `demoAliases`.
 */
import { apiMetricId } from "@/lib/contract/statistics-copy";
import type { MatchDetail, MetricCell, SideId } from "@/lib/contract/types";
import { OWN_ERROR_KINDS, ownErrors } from "./point-finish";
import type { CountUnit, Share } from "./small-sample";

export const KEY_NUMBER_IDS = ["first_serve_in", "serve_points_won", "return_miss", "own_error_share"] as const;
export type KeyNumberId = (typeof KEY_NUMBER_IDS)[number];

export interface KeyNumberSpec {
  id: KeyNumberId;
  label: string;
  /** One sentence on what is counted. */
  description: string;
  unit: CountUnit;
  higherIsBetter: boolean;
}

export const KEY_NUMBERS: readonly KeyNumberSpec[] = [
  { id: "first_serve_in", label: "1stサーブの確率", description: "1stサーブのうち入った割合", unit: "本", higherIsBetter: true },
  { id: "serve_points_won", label: "サーブ時の得点率", description: "自分がサーブしたポイントのうち取った割合", unit: "点", higherIsBetter: true },
  { id: "return_miss", label: "レシーブミス率", description: "入ったサーブのうち返せなかった割合（エースを含む）", unit: "本", higherIsBetter: false },
  { id: "own_error_share", label: "失点のうち自分のミス", description: "ペアの失点のうち、自分のネット・アウト・ダブルフォルトで終わった割合", unit: "点", higherIsBetter: false },
];

export interface KeyNumberValue extends Share {
  /** The value used an estimated input. */
  estimated: boolean;
}

/** The unconditioned player cell of an API metric (or its demo alias); null when the match has none. */
export function playerCell(match: Pick<MatchDetail, "metrics">, metricId: string, playerId: string): MetricCell | null {
  const found = match.metrics.filter((cell) =>
    apiMetricId(cell.metricId) === metricId && cell.playerId === playerId && cell.side === null && cell.condition === null);
  if (found.length > 1) throw new Error(`Player ${playerId} has ${found.length} cells of ${metricId}.`);
  return found[0] ?? null;
}

/**
 * The share a rate cell holds, or its complement. A cell without a value, or
 * with nothing counted, gives null. A rate whose counts do not give its value
 * is a contract error.
 */
export function cellShare(cell: MetricCell | null, complement = false): KeyNumberValue | null {
  if (cell === null || cell.value.kind === "unavailable") return null;
  const { value, numerator, denominator } = cell.value;
  if (denominator === null || numerator === null) throw new Error(`Rate ${cell.metricId} of ${cell.playerId} has no counts.`);
  if (denominator === 0) return null;
  if (Math.abs(numerator / denominator - value) > 1e-9) {
    throw new Error(`Rate ${cell.metricId} of ${cell.playerId} is ${value}, its counts give ${numerator}/${denominator}.`);
  }
  const evidence = cell.evidence;
  const estimated = cell.value.kind === "reference"
    || (evidence !== null && (evidence.estimatedInputCount > 0 || (evidence.practical?.estimatedCount ?? 0) > 0));
  return { n: denominator, m: complement ? denominator - numerator : numerator, estimated };
}

export function keyNumbers(
  match: Pick<MatchDetail, "metrics" | "points">, playerId: string, side: SideId | null,
): Record<KeyNumberId, KeyNumberValue | null> {
  const errors = ownErrors(match.points, playerId, side);
  const ownIds = new Set(OWN_ERROR_KINDS.flatMap((kind) => errors.byKind[kind]));
  const lost = errors.lostPoints;
  const own = lost?.filter((id) => ownIds.has(id)).length ?? 0;
  return {
    first_serve_in: cellShare(playerCell(match, "serve.first_in_rate", playerId)),
    serve_points_won: cellShare(playerCell(match, "serve.point_win_rate", playerId)),
    return_miss: cellShare(playerCell(match, "return.in_play_rate", playerId), true),
    own_error_share: lost === null || lost.length === 0 ? null : { n: lost.length, m: own, estimated: errors.estimated },
  };
}
