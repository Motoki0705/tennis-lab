import type { MatchSummary } from "@/lib/contract/types";

export type MatchGroup<T> = { key: string; label: string; matches: T[] };

const PLAYED_ON = /^(\d{4})-(\d{2})-\d{2}$/;

/**
 * Newest matches first, grouped by the month they were played. Matches
 * without a date come last under their own heading.
 */
export function groupMatchesByMonth<T extends Pick<MatchSummary, "id" | "playedOn">>(matches: readonly T[]): MatchGroup<T>[] {
  const groups = new Map<string, MatchGroup<T>>();
  const sorted = [...matches].sort((a, b) => {
    if (a.playedOn === b.playedOn) return 0;
    if (a.playedOn === null) return 1;
    if (b.playedOn === null) return -1;
    return b.playedOn.localeCompare(a.playedOn);
  });
  for (const match of sorted) {
    let key = "undated";
    let label = "日付不明";
    if (match.playedOn !== null) {
      const parsed = PLAYED_ON.exec(match.playedOn);
      if (!parsed) throw new Error(`Match ${match.id} has playedOn ${JSON.stringify(match.playedOn)}, not YYYY-MM-DD.`);
      key = `${parsed[1]}-${parsed[2]}`;
      label = `${parsed[1]}年${Number(parsed[2])}月`;
    }
    const group = groups.get(key) ?? { key, label, matches: [] };
    group.matches.push(match);
    groups.set(key, group);
  }
  return [...groups.values()];
}
