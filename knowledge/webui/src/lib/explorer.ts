import type { KnowledgeNode, Paper, ReadingStatus } from "./types";

export interface Filters {
  task: string;
  query: string;
  status: string;
  provider: string;
  tag: string;
  issue: string;
  paper: string;
  readingStatus: string;
  order: string;
}
export const EMPTY_FILTERS: Filters = {
  task: "",
  query: "",
  status: "",
  provider: "",
  tag: "",
  issue: "",
  paper: "",
  readingStatus: "",
  order: "newest",
};
/** Conditions that narrow the node set; `order` only sorts it. */
export const FILTER_KEYS = [
  "task",
  "query",
  "status",
  "provider",
  "tag",
  "issue",
  "paper",
] as const;
export type FilterKey = (typeof FILTER_KEYS)[number];
/** Conditions that narrow the Papers list. */
export const PAPER_FILTER_KEYS = ["task", "query", "readingStatus"] as const;
export type PaperFilterKey = (typeof PAPER_FILTER_KEYS)[number];
export type AnyFilterKey = FilterKey | PaperFilterKey;
export const READING_STATUS_ORDER: readonly ReadingStatus[] = ["read", "unverified"];
/** Exact-match conditions whose candidate values come from node metadata. */
export type FacetKey = "status" | "provider" | "tag" | "issue" | "paper";

/** Distinct values a node offers for an exact-match condition. */
export function facetValuesOf(node: KnowledgeNode, key: FacetKey): string[] {
  switch (key) {
    case "tag":
      return Array.from(new Set(node.tags));
    case "paper":
      return Array.from(new Set(node.papers));
    case "issue":
      return Array.from(
        new Set(
          [node.issue]
            .flat()
            .filter((x) => x != null)
            .map(String),
        ),
      );
    case "status":
      return node.status ? [node.status] : [];
    case "provider":
      return node.provider ? [node.provider] : [];
  }
}

// Nodes are immutable once loaded, so the lowered search text is built once per node.
const searchTextCache = new WeakMap<KnowledgeNode, string>();
function searchTextOf(n: KnowledgeNode): string {
  let text = searchTextCache.get(n);
  if (text === undefined) {
    text = [
      n.id,
      n.title,
      n.searchText,
      ...n.tags,
      JSON.stringify(n.config ?? {}),
      JSON.stringify(n.metrics ?? {}),
    ]
      .join(" ")
      .toLowerCase();
    searchTextCache.set(n, text);
  }
  return text;
}

export function filterNodes(
  nodes: KnowledgeNode[],
  filters: Filters,
): KnowledgeNode[] {
  const words = filters.query.toLowerCase().trim().split(/\s+/).filter(Boolean);
  const facets: FacetKey[] = ["status", "provider", "tag", "issue", "paper"];
  return nodes
    .filter(
      (n) =>
        (!filters.task || n.task === filters.task) &&
        facets.every(
          (key) => !filters[key] || facetValuesOf(n, key).includes(filters[key]),
        ) &&
        (!words.length ||
          words.every((word) => searchTextOf(n).includes(word))),
    )
    .sort((a, b) => {
      const order =
        (a.date ?? a.recordedAt).localeCompare(b.date ?? b.recordedAt) ||
        a.task.localeCompare(b.task) ||
        a.sequence - b.sequence;
      return filters.order === "oldest" ? order : -order;
    });
}

export interface FacetCount {
  value: string;
  /** Nodes carrying the value, not occurrences of it. */
  count: number;
}
/** Code-unit order keeps ties identical across browsers and locales. */
export function compareFacetCounts(a: FacetCount, b: FacetCount): number {
  return b.count - a.count || (a.value < b.value ? -1 : a.value > b.value ? 1 : 0);
}
/**
 * Candidate values for one condition: every other condition (task, query and
 * the remaining facets) is applied, and only the condition's own selection is
 * dropped, so each count is the result size of choosing that value instead.
 */
export function facetCounts(
  nodes: KnowledgeNode[],
  filters: Filters,
  key: FacetKey,
): FacetCount[] {
  const counts = new Map<string, number>();
  for (const node of filterNodes(nodes, { ...filters, [key]: "" }))
    for (const value of facetValuesOf(node, key))
      counts.set(value, (counts.get(value) ?? 0) + 1);
  return Array.from(counts, ([value, count]) => ({ value, count })).sort(
    compareFacetCounts,
  );
}

/** Conditions currently narrowing the set, in display order. */
export function activeFilterKeys(filters: Filters): FilterKey[] {
  return FILTER_KEYS.filter((key) => filters[key] !== "");
}
/** Result size after dropping each active condition alone (for 0-result guidance). */
export function relaxedCounts(
  nodes: KnowledgeNode[],
  filters: Filters,
): { key: FilterKey; count: number }[] {
  return activeFilterKeys(filters).map((key) => ({
    key,
    count: filterNodes(nodes, { ...filters, [key]: "" }).length,
  }));
}
export function metricsCsv(nodes: KnowledgeNode[]): string {
  const keys = Array.from(
    new Set(nodes.flatMap((n) => Object.keys(n.metrics ?? {}))),
  ).sort();
  const cell = (value: unknown) => {
    let text = formatValue(value, "");
    if (/^[=+@\-\t\r]/.test(text)) text = `'${text}`;
    return `"${text.replace(/"/g, '""')}"`;
  };
  return [
    ["id", "task", "date", "config", ...keys],
    ...nodes.map((n) => [
      n.id,
      n.task,
      n.date ?? "",
      JSON.stringify(n.config ?? {}),
      ...keys.map((k) => n.metrics?.[k] ?? ""),
    ]),
  ]
    .map((row) => row.map(cell).join(","))
    .join("\r\n");
}

export function filterPapers(
  papers: Paper[],
  filters: Pick<Filters, "task" | "query" | "readingStatus">,
): Paper[] {
  const query = filters.query.toLowerCase();
  return papers.filter(
    (p) =>
      (!filters.task || Object.hasOwn(p.adoptions, filters.task)) &&
      (!filters.readingStatus || p.readingStatus === filters.readingStatus) &&
      `${p.title} ${p.authors.join(" ")} ${p.id}`.toLowerCase().includes(query),
  );
}

export function readingStatusCounts(
  papers: Paper[],
  filters: Pick<Filters, "task" | "query">,
): { total: number; counts: Record<ReadingStatus, number> } {
  const base = filterPapers(papers, {
    task: filters.task,
    query: filters.query,
    readingStatus: "",
  });
  const counts: Record<ReadingStatus, number> = { read: 0, unverified: 0 };
  for (const paper of base) counts[paper.readingStatus] += 1;
  return { total: base.length, counts };
}

/** Preserve structured measurements and booleans at every display/export boundary. */
export function formatValue(value: unknown, missing = "—"): string {
  if (value == null) return missing;
  return typeof value === "object" ? JSON.stringify(value) : String(value);
}
