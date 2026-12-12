import { monthKey, monthLabel } from "./format";
import type { KnowledgeNode } from "./types";

/** The day a node is listed under: its experiment date, else its registration day. */
export function listedDay(node: Pick<KnowledgeNode, "date" | "recordedAt">): string {
  return node.date ?? node.recordedAt;
}

export interface MonthSection<T> {
  /** `YYYY-MM`, or `unknown` for days that are not ISO dates. */
  key: string;
  label: string;
  items: T[];
}

/**
 * Consecutive runs of one month, in the given order. The list is already
 * sorted by day, so a month only splits when the order says so (for example a
 * page boundary); each run gets its own header.
 */
export function monthSections<T extends Pick<KnowledgeNode, "date" | "recordedAt">>(
  items: readonly T[],
): MonthSection<T>[] {
  const sections: MonthSection<T>[] = [];
  for (const item of items) {
    const key = monthKey(listedDay(item)) ?? "unknown";
    const last = sections.at(-1);
    if (last && last.key === key) last.items.push(item);
    else
      sections.push({
        key,
        label: key === "unknown" ? "日付不明" : monthLabel(key),
        items: [item],
      });
  }
  return sections;
}

/** Words of a query as matched by the list search (lower-case, whitespace split). */
export function queryWords(query: string): string[] {
  return query.toLowerCase().trim().split(/\s+/).filter(Boolean);
}

/**
 * Split text into plain and matched parts for highlighting. Matching is
 * case-insensitive like the search itself; overlapping words merge.
 */
export function highlightParts(text: string, words: readonly string[]): { text: string; match: boolean }[] {
  if (!words.length || !text) return [{ text, match: false }];
  const lower = text.toLowerCase();
  const marks = new Array<boolean>(text.length).fill(false);
  for (const word of words) {
    let from = 0;
    for (;;) {
      const at = lower.indexOf(word, from);
      if (at < 0) break;
      marks.fill(true, at, at + word.length);
      from = at + 1;
    }
  }
  const parts: { text: string; match: boolean }[] = [];
  for (let i = 0; i < text.length; i++) {
    const last = parts.at(-1);
    if (last && last.match === marks[i]) last.text += text[i];
    else parts.push({ text: text[i], match: marks[i] });
  }
  return parts;
}
