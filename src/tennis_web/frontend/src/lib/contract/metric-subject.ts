import type { MatchSide, MetricCell, PlayerRef, SideId } from "./types";

export type MetricSubject = SideId | `player:${string}`;

export const TEAM_SUBJECTS = ["A", "B"] as const;

export function playerSubject(playerId: string): MetricSubject {
  return `player:${playerId}`;
}

export function subjectPlayer(subject: MetricSubject): string | null {
  return subject === "A" || subject === "B" ? null : subject.slice("player:".length);
}

export function metricSubject({ side, playerId }: Pick<MetricCell, "side" | "playerId">): MetricSubject | null {
  if (side !== null && playerId !== null) throw new Error("A metric cell has both a side and a player.");
  return playerId === null ? side : playerSubject(playerId);
}

export function metricCellKey({ metricId, side, playerId, condition }: MetricCell): string {
  return JSON.stringify([metricId, side, playerId, condition]);
}

export function matchesSubject(subject: MetricSubject, side: SideId | null, playerId: string | null): boolean {
  return subject === "A" || subject === "B" ? side === subject : playerId !== null && subject === playerSubject(playerId);
}

export function playerSide(sides: readonly MatchSide[], playerId: string | null): SideId | null {
  const matches = sides.filter((side) => side.players.some((player) => player.id === playerId));
  return matches.length === 1 ? matches[0].id : null;
}

export function shotSubject(sides: readonly MatchSide[], players: readonly PlayerRef[], playerId: string | null, team: SideId) {
  const player = players.find(({ id }) => id === playerId);
  return {
    player,
    subject: player ? playerSubject(player.id) : team,
    side: player ? playerSide(sides, player.id) : team,
  };
}
