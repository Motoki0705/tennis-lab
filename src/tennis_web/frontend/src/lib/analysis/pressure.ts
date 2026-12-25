/**
 * Important points and rally lengths for one player.
 *
 * The matches are soft tennis (`sport: "soft_tennis"`): a regular game goes
 * to 4 points and the final game to 7, both won by two (deuce from 3–3, or
 * 6–6 in the final game). A point is 重要 when, before it, either side wins
 * the game by winning it (a game point, advantage included) or the score is
 * deuce. Counts may be normalised after deuce (e.g. 4–3 for any advantage);
 * the rule reads them the same way. A point without a score before it, or
 * whose game is unknown, has no importance and is only counted.
 *
 * Rally length: `rallyLength`, the racket contacts from the last legal serve
 * to the end of the point (a double fault is 0), in three buckets. Up to 3
 * is decided by the serve, the return or the third ball; 4–6 is an early
 * rally; 7 and more is a long rally. A point without a rally length is only
 * counted.
 */
import type { Game, Point, PointScore, SideId } from "@/lib/contract/types";
import { POINTS_TO_WIN } from "./game-score";
import { pointFinish } from "./point-finish";
import type { Share } from "./small-sample";

/** Before this point, could either side win the game with it, or is it deuce? */
export function isImportantScore(points: PointScore["points"], finalGame: boolean): boolean {
  const target = finalGame ? POINTS_TO_WIN.final : POINTS_TO_WIN.regular;
  const { A: a, B: b } = points;
  if (a === b && a >= target - 1) return true;
  const wins = (own: number, other: number) => own + 1 >= target && own + 1 - other >= 2;
  return wins(a, b) || wins(b, a);
}

export const IMPORTANCES = ["important", "normal"] as const;
export type Importance = (typeof IMPORTANCES)[number];
export const IMPORTANCE_LABEL: Record<Importance, string> = { important: "重要ポイント", normal: "それ以外" };

export function pointImportance(point: Pick<Point, "scoreBefore" | "gameIndex">, games: ReadonlyMap<number, Pick<Game, "isFinalGame">>): Importance | null {
  if (point.scoreBefore === null || point.gameIndex === null) return null;
  const game = games.get(point.gameIndex);
  if (!game) return null;
  return isImportantScore(point.scoreBefore.points, game.isFinalGame) ? "important" : "normal";
}

export const RALLY_BUCKETS = [
  { id: "short", label: "3球まで", min: 0, max: 3 },
  { id: "middle", label: "4〜6球", min: 4, max: 6 },
  { id: "long", label: "7球以上", min: 7, max: Infinity },
] as const;
export type RallyBucket = (typeof RALLY_BUCKETS)[number]["id"];

export function rallyBucket(rallyLength: number | null): RallyBucket | null {
  if (rallyLength === null) return null;
  if (!Number.isInteger(rallyLength) || rallyLength < 0) throw new Error(`Invalid rally length ${rallyLength}.`);
  return RALLY_BUCKETS.find(({ min, max }) => rallyLength >= min && rallyLength <= max)!.id;
}

export interface Pressure {
  /** Points that ended with the player's own error, among points with an attributable ending. */
  ownErrors: Record<Importance, Share & { pointIds: string[] }>;
  /** Points without a score before them or a known game. */
  unknownImportance: number;
  rally: Record<RallyBucket, { won: Share; ownErrors: string[]; pointIds: string[] }>;
  /** Points without a rally length. */
  unknownRally: number;
  /** A counted point has an estimated winner or erring player. */
  estimated: boolean;
}

export function pressure(points: readonly Point[], games: readonly Game[], playerId: string, side: SideId | null): Pressure {
  const gameByIndex = new Map(games.map((game) => [game.index, game]));
  const ownErrors = { important: { n: 0, m: 0, pointIds: [] as string[] }, normal: { n: 0, m: 0, pointIds: [] as string[] } };
  const rally = Object.fromEntries(RALLY_BUCKETS.map(({ id }) => [id, { won: { n: 0, m: 0 }, ownErrors: [] as string[], pointIds: [] as string[] }])) as Pressure["rally"];
  let unknownImportance = 0;
  let unknownRally = 0;
  let estimated = false;
  for (const point of points) {
    const finish = pointFinish(point);
    const own = finish !== null && finish.kind === "error" && finish.by === playerId;
    const importance = pointImportance(point, gameByIndex);
    if (importance === null) unknownImportance++;
    // Counted when the ending is known, and for an error, so is the erring player.
    else if (finish !== null && (finish.kind !== "error" || finish.by !== null)) {
      estimated ||= finish.estimated;
      ownErrors[importance].n++;
      if (own) {
        ownErrors[importance].m++;
        ownErrors[importance].pointIds.push(point.id);
      }
    }
    const bucket = rallyBucket(point.rallyLength);
    if (bucket === null) {
      unknownRally++;
      continue;
    }
    rally[bucket].pointIds.push(point.id);
    if (side !== null && point.winner !== null) {
      estimated ||= point.winner.status === "estimated";
      rally[bucket].won.n++;
      rally[bucket].won.m += Number(point.winner.side === side);
    }
    if (own) rally[bucket].ownErrors.push(point.id);
  }
  return { ownErrors, unknownImportance, rally, unknownRally, estimated };
}
