import type { FilterKey } from "./explorer";

/** Display names for the conditions; URL keys and stored values stay raw. */
export const FILTER_LABELS: Record<FilterKey, string> = {
  task: "タスク",
  query: "検索語",
  status: "状態",
  provider: "記録者",
  tag: "タグ",
  issue: "Issue",
  paper: "関連論文",
};

/** Statuses defined by the knowledge node format, in workflow order. */
const STATUS_LABELS: Record<string, string> = {
  done: "完了",
  failed: "失敗",
  running: "実行中",
  planned: "計画中",
};
const STATUS_ORDER = Object.keys(STATUS_LABELS);

/** Unknown statuses are shown verbatim instead of being mapped to a known one. */
export function statusLabel(status: string): string {
  return STATUS_LABELS[status] ?? status;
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

/** Issue numbers, newest (largest) first. */
export function compareIssueNumbers(a: string, b: string): number {
  return Number(b) - Number(a) || (a < b ? -1 : a > b ? 1 : 0);
}
