/**
 * The four players of a match as the switcher shows them, and which one the
 * page opens with. Every section shows the numbers of one selected player.
 *
 * Opening rule: an explicit `?player=` wins. Without it, the display name the
 * person chose last time (kept in this browser) selects the player with the
 * same registered name, if exactly one player of the match has it. Otherwise
 * the page asks who to show; it never picks someone on its own.
 */
import { playerSide } from "@/lib/contract/metric-subject";
import type { MatchSide, PlayerRef, PlayerRole, SideId } from "@/lib/contract/types";

/** localStorage key of the display name chosen last. */
export const REMEMBERED_PLAYER_KEY = "tennis-lab.analysis.player-name";

export interface PlayerCard {
  id: string;
  /** Scoring side, or null when the roster does not place the player on exactly one side. */
  side: SideId | null;
  /** 1 or 2 within the side, in roster order; null without a side. */
  slot: 1 | 2 | null;
  /** The name shown to players. A placeholder name is replaced by the pair and position. */
  name: string;
  /** The API has no registered name for this player (its display name is an internal ID). */
  isPlaceholder: boolean;
  role: PlayerRole | null;
  /** One or two characters for the avatar. */
  initial: string;
}

const ROLE_LABEL: Record<PlayerRole, string> = { front: "前衛", back: "後衛" };

/** First character as a person reads it (a surrogate pair or combined mark stays whole). */
function firstGrapheme(text: string): string {
  const segmenter = new Intl.Segmenter("ja", { granularity: "grapheme" });
  for (const { segment } of segmenter.segment(text.trim())) return segment;
  return "";
}

/**
 * Switcher entries in the order pair A, then pair B, each in roster order;
 * players without a side come last. A placeholder name (the API's player ID)
 * is never shown: such a player is named after the pair and position, e.g.
 * "ペアAの前衛", or "ペアAの選手2" when the position is unknown.
 */
export function playerCards(players: readonly PlayerRef[], sides: readonly MatchSide[]): PlayerCard[] {
  const ids = new Set<string>();
  const cards = players.map((player): PlayerCard => {
    if (ids.has(player.id)) throw new Error(`Player ${player.id} is listed twice.`);
    ids.add(player.id);
    const side = playerSide(sides, player.id);
    const index = side === null ? -1 : sides.find(({ id }) => id === side)!.players.findIndex(({ id }) => id === player.id);
    const slot = index === 0 ? 1 : index === 1 ? 2 : null;
    if (side !== null && slot === null) throw new Error(`Player ${player.id} is not one of the two players of side ${side}.`);
    if (!player.nameIsPlaceholder) {
      if (!player.displayName.trim()) throw new Error(`Player ${player.id} has an empty registered name.`);
      return { id: player.id, side, slot, name: player.displayName, isPlaceholder: false, role: player.role, initial: firstGrapheme(player.displayName) };
    }
    const position = player.role ? ROLE_LABEL[player.role] : slot ? `選手${slot}` : "選手";
    return {
      id: player.id, side, slot,
      name: side ? `ペア${side}の${position}` : `ペア不明の${position}`,
      isPlaceholder: true, role: player.role,
      initial: side && slot ? `${side}${slot}` : "?",
    };
  });
  const order = (card: PlayerCard) => (card.side === null ? 4 : (card.side === "A" ? 0 : 2) + (card.slot ?? 1) - 1);
  return cards.sort((a, b) => order(a) - order(b));
}

export type Relation = "self" | "partner" | "opponent" | "unknown";

/** How `other` relates to the selected player. */
export function relation(selected: PlayerCard, other: PlayerCard): Relation {
  if (selected.id === other.id) return "self";
  if (selected.side === null || other.side === null) return "unknown";
  return selected.side === other.side ? "partner" : "opponent";
}

export const RELATION_LABEL: Record<Relation, string> = {
  self: "表示中",
  partner: "パートナー",
  opponent: "相手",
  unknown: "ペア不明",
};

/** The name to remember for the next match. Placeholder names identify nobody across matches. */
export function nameToRemember(card: PlayerCard): string | null {
  return card.isPlaceholder ? null : card.name;
}

/** The player whose registered name is the remembered one, when exactly one player of the match has it. */
export function rememberedPlayer(cards: readonly PlayerCard[], rememberedName: string | null): string | null {
  if (rememberedName === null) return null;
  const found = cards.filter((card) => !card.isPlaceholder && card.name === rememberedName);
  return found.length === 1 ? found[0].id : null;
}

/**
 * Which player the page shows.
 * - `remembered` is undefined while the browser storage has not been read
 *   (server render and hydration): the page waits instead of flashing the chooser.
 * - An unknown `?player=` asks for a choice and says why.
 */
export type Selection =
  | { state: "selected"; playerId: string; source: "url" | "remembered" }
  | { state: "choosing"; reason: "no-choice" | "unknown-player" }
  | { state: "resolving" };

export function resolveSelection(
  cards: readonly PlayerCard[], urlPlayer: string | null, remembered: string | null | undefined,
): Selection {
  if (urlPlayer !== null) {
    return cards.some(({ id }) => id === urlPlayer)
      ? { state: "selected", playerId: urlPlayer, source: "url" }
      : { state: "choosing", reason: "unknown-player" };
  }
  if (remembered === undefined) return { state: "resolving" };
  const playerId = rememberedPlayer(cards, remembered);
  return playerId === null ? { state: "choosing", reason: "no-choice" } : { state: "selected", playerId, source: "remembered" };
}

/** The current query with some parameters set (string) or removed (null), as "?a=1" or "". */
export function queryWith(search: string, updates: Readonly<Record<string, string | null>>): string {
  const params = new URLSearchParams(search);
  for (const [key, value] of Object.entries(updates)) {
    if (value === null) params.delete(key);
    else params.set(key, value);
  }
  const query = params.toString();
  return query ? `?${query}` : "";
}
