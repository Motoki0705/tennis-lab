/**
 * The score of a soft tennis game: a regular game goes to 4 points and the
 * final game to 7, both won by two.
 */
import type { PointScore, SideId } from "@/lib/contract/types";

export const POINTS_TO_WIN = { regular: 4, final: 7 } as const;

/**
 * The call before a point, e.g. "2-1" or "デュース": deuce starts one point below
 * the game, at 3–3 in a regular game and 6–6 in the final game. When it is not
 * known which of the two the game is (`finalGame` null), the counts themselves.
 */
export function pointCall(score: PointScore, serverSide: SideId | null, finalGame: boolean | null): string {
  const { A: a, B: b } = score.points;
  const deuce = finalGame === null ? null : (finalGame ? POINTS_TO_WIN.final : POINTS_TO_WIN.regular) - 1;
  if (deuce === null || a < deuce || b < deuce) return `${a}-${b}`;
  if (a === b) return "デュース";
  const lead: SideId = a > b ? "A" : "B";
  return serverSide === null ? `アドバンテージ${lead}` : lead === serverSide ? "アドバンテージサーバー" : "アドバンテージレシーバー";
}
