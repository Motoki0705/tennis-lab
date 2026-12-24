import type { MatchSummary, SideId } from "@/lib/contract/types";
import { formatDate, formatImportedOn, formatMonthDay } from "@/lib/format";

/** The analysis page of a match. */
export function matchPath(matchId: string): string {
  return `/matches/${encodeURIComponent(matchId)}`;
}

type OrderedMatch = Pick<MatchSummary, "id" | "playedOn" | "importedAt">;

export type MatchGroup<T> = { key: string; label: string; matches: T[] };

export type SidebarMatchItem = { id: string; title: string; href: string; dateLabel: string; roster?: string };
export type SidebarMatchGroup = MatchGroup<SidebarMatchItem>;

const PLAYED_ON = /^(\d{4})-(\d{2})-\d{2}$/;
const IMPORTED_AT = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$/;

function importedTime(match: OrderedMatch): number {
  const time = IMPORTED_AT.test(match.importedAt) ? Date.parse(match.importedAt) : Number.NaN;
  if (Number.isNaN(time)) throw new Error(`Match ${match.id} has importedAt ${JSON.stringify(match.importedAt)}, not an ISO date-time with offset.`);
  return time;
}

function playedMonth(match: OrderedMatch): { key: string; label: string } | null {
  if (match.playedOn === null) return null;
  const parsed = PLAYED_ON.exec(match.playedOn);
  if (!parsed) throw new Error(`Match ${match.id} has playedOn ${JSON.stringify(match.playedOn)}, not YYYY-MM-DD.`);
  return { key: `${parsed[1]}-${parsed[2]}`, label: `${parsed[1]}年${Number(parsed[2])}月` };
}

/**
 * Newest first: by the day played, then by when the match was imported, then
 * by id so the order is unique. Matches without a day played come last.
 */
function compareNewestFirst(a: OrderedMatch, b: OrderedMatch): number {
  if (a.playedOn !== b.playedOn) {
    if (a.playedOn === null) return 1;
    if (b.playedOn === null) return -1;
    return b.playedOn < a.playedOn ? -1 : 1;
  }
  const imported = importedTime(b) - importedTime(a);
  if (imported !== 0) return imported;
  return b.id.localeCompare(a.id, "en", { numeric: true }) || (b.id < a.id ? -1 : b.id > a.id ? 1 : 0);
}

/** Matches in sidebar order, grouped by the month played and an undated group last. */
export function groupMatchesByMonth<T extends OrderedMatch>(matches: readonly T[]): MatchGroup<T>[] {
  for (const match of matches) {
    playedMonth(match);
    importedTime(match);
  }
  const groups = new Map<string, MatchGroup<T>>();
  for (const match of [...matches].sort(compareNewestFirst)) {
    const { key, label } = playedMonth(match) ?? { key: "undated", label: "日付不明" };
    const group = groups.get(key) ?? { key, label, matches: [] };
    group.matches.push(match);
    groups.set(key, group);
  }
  return [...groups.values()];
}

/** Registered names, with the players without one only counted: their display name is an internal ID. */
function rosterText(players: MatchSummary["players"]): string | undefined {
  const names = players.filter((player) => !player.nameIsPlaceholder).map((player) => player.displayName);
  if (names.length === 0) return undefined;
  const others = players.length - names.length;
  return [...names, ...(others > 0 ? [`ほか${others}人`] : [])].join("・");
}

/** Sidebar entries: the day played, or the day it was added when that is unknown. */
export function sidebarMatchGroups(matches: readonly (Pick<MatchSummary, "id" | "title" | "playedOn" | "importedAt"> &
  Partial<Pick<MatchSummary, "players">>)[]): SidebarMatchGroup[] {
  return groupMatchesByMonth(matches).map((group) => ({
    key: group.key,
    label: group.label,
    matches: group.matches.map((m) => ({
      id: m.id,
      title: m.title,
      href: matchPath(m.id),
      roster: m.players && rosterText(m.players),
      dateLabel: m.playedOn === null ? formatImportedOn(m.importedAt) : formatMonthDay(m.playedOn),
    })),
  }));
}

export interface MatchCard {
  id: string;
  title: string;
  href: string;
  /** The day played, or the day it was added when that is unknown. */
  when: string;
  venue: string | null;
  /** The pairs as on a scoreboard; `names` is undefined while no player of the pair has a registered name. */
  pairs: { side: SideId; names?: string; games: number | null; won: boolean }[];
}

/** The matches to choose from, newest first. */
export function matchCards(matches: readonly MatchSummary[]): MatchCard[] {
  return groupMatchesByMonth(matches).flatMap(({ matches: month }) => month).map((match) => ({
    id: match.id,
    title: match.title,
    href: matchPath(match.id),
    when: match.playedOn === null ? formatImportedOn(match.importedAt) : formatDate(match.playedOn),
    venue: match.venue,
    pairs: match.sides.map(({ id, players }) => ({
      side: id, names: rosterText(players), games: match.result.games?.[id] ?? null, won: match.result.winner === id,
    })),
  }));
}
