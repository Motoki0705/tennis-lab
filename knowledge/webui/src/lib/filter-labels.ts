import type { AnyFilterKey } from "./explorer";
import type { NoteWriter } from "./types";

/** Display names for the conditions; URL keys and stored values stay raw. */
export const FILTER_LABELS: Record<AnyFilterKey, string> = {
  task: "タスク",
  query: "検索語",
  status: "状態",
  provider: "記録者",
  tag: "タグ",
  issue: "Issue",
  paper: "関連論文",
  readingStatus: "読書状態",
  paperWriter: "メモの書き手",
  paperQuery: "検索語",
  readFrom: "読んだ日（開始）",
  readTo: "読んだ日（終了）",
  paperRelated: "関係",
};

const READING_STATUS_LABELS: ReadonlyMap<string, string> = new Map([
  ["all", "すべて"],
  ["read", "読了"],
  ["unverified", "未確認"],
]);

export const NOTE_WRITER_LABELS: ReadonlyMap<string, string> = new Map<NoteWriter, string>([
  ["user", "ユーザー"],
  ["user-edited", "AI が整えたユーザーのメモ"],
  ["ai", "AI の記述"],
]);

/** Unknown paper states are shown verbatim instead of being mapped. */
export function readingStatusLabel(state: string): string {
  return READING_STATUS_LABELS.get(state) ?? state;
}

/**
 * Statuses defined by the knowledge node format, in workflow order. A Map, not
 * an object: values come from URLs and frontmatter, and names such as
 * `__proto__` or `constructor` must not resolve to inherited properties.
 */
const STATUS_LABELS: ReadonlyMap<string, string> = new Map([
  ["done", "完了"],
  ["failed", "失敗"],
  ["running", "実行中"],
  ["planned", "計画中"],
]);
const STATUS_ORDER = Array.from(STATUS_LABELS.keys());

/** Unknown statuses are shown verbatim instead of being mapped to a known one. */
export function statusLabel(status: string): string {
  return STATUS_LABELS.get(status) ?? status;
}

/** Known statuses in workflow order, then any other value by code unit. */
export function orderStatuses(statuses: Iterable<string>): string[] {
  const rank = (s: string) => {
    const i = STATUS_ORDER.indexOf(s);
    return i < 0 ? STATUS_ORDER.length : i;
  };
  return Array.from(new Set(statuses)).sort(
    (a, b) => rank(a) - rank(b) || (a < b ? -1 : a > b ? 1 : 0),
  );
}

export function taskLabel(task: string): string {
  return task.replaceAll("_", " ");
}

const ISSUE_NUMBER = /^\d+$/;
/**
 * Issue numbers, newest (largest) first. A value that is not a number (only
 * possible from a hand-edited URL) is kept as-is and listed after the numbers,
 * so the order stays total.
 */
export function compareIssueNumbers(a: string, b: string): number {
  const numericA = ISSUE_NUMBER.test(a);
  const numericB = ISSUE_NUMBER.test(b);
  if (numericA !== numericB) return numericA ? -1 : 1;
  const byNumber = numericA ? Number(b) - Number(a) : 0;
  return byNumber || (a < b ? -1 : a > b ? 1 : 0);
}
