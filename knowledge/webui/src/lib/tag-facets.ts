import { facetCounts, type Filters } from "./explorer";
import {
  classifyTag,
  TAG_GROUPS,
  type TagGroupId,
  type TagKind,
} from "./tag-groups";
import type { KnowledgeNode } from "./types";

/** Candidates shown before "すべて表示" (per section in the grouped view). */
export const TAG_INITIAL_LIMIT = 10;

export interface TagCandidate {
  tag: string;
  /** Nodes that would remain if this tag were the selected tag. */
  count: number;
  kind: TagKind;
}

/**
 * Tag candidates for the current conditions. Task, query, status, provider,
 * Issue and paper are applied; only the tag selection itself is dropped.
 * Ordered by count (descending), then by tag name.
 */
export function tagCandidates(
  nodes: KnowledgeNode[],
  filters: Filters,
  taskNames: ReadonlySet<string>,
): TagCandidate[] {
  return facetCounts(nodes, filters, "tag").map(({ value, count }) => ({
    tag: value,
    count,
    kind: classifyTag(value, taskNames),
  }));
}

/** Task names and Issue references duplicate a dedicated condition. */
export function isLinkedTag(candidate: TagCandidate): boolean {
  return candidate.kind.kind === "task" || candidate.kind.kind === "issue";
}

const separators = /[\s_-]+/g;
/**
 * Name search inside the candidates: case-insensitive, and `-`, `_` and spaces
 * match each other so `meiji 4cam` finds both `meiji_4cam` and `meiji-4cam`.
 * Matching never merges tags; each raw tag remains its own candidate.
 */
export function tagMatches(tag: string, query: string): boolean {
  const needle = query.trim().toLowerCase().replace(separators, " ");
  return !needle || tag.toLowerCase().replace(separators, " ").includes(needle);
}

export interface TagSection {
  id: TagGroupId | "other";
  label: string;
  description: string;
  items: TagCandidate[];
}

/**
 * Grouped view: table groups in table order, then "その他". Linked tags (task
 * names, Issue references) are excluded here and listed separately so they are
 * not emphasized among the basic candidates. Empty sections are omitted and
 * each section keeps the candidates' count order.
 */
export function groupTagCandidates(candidates: TagCandidate[]): TagSection[] {
  const sections: TagSection[] = [
    ...TAG_GROUPS.map((group) => ({
      id: group.id,
      label: group.label,
      description: group.description,
      items: candidates.filter(
        (c) => c.kind.kind === "group" && c.kind.group === group.id,
      ),
    })),
    {
      id: "other" as const,
      label: "その他",
      description: "対応表にないタグ",
      items: candidates.filter((c) => c.kind.kind === "other"),
    },
  ];
  return sections.filter((section) => section.items.length > 0);
}

/**
 * The initial slice of a candidate list. The selected tag is always kept
 * visible: when it falls outside the slice it is appended after it.
 */
export function visibleTagCandidates(
  items: TagCandidate[],
  {
    limit,
    expanded,
    selected,
  }: { limit: number; expanded: boolean; selected: string },
): { shown: TagCandidate[]; hidden: number } {
  if (expanded || items.length <= limit) return { shown: items, hidden: 0 };
  const shown = items.slice(0, limit);
  const pinned = items.slice(limit).find((c) => c.tag === selected);
  if (pinned) shown.push(pinned);
  return { shown, hidden: items.length - shown.length };
}

/** Tasks and Issue numbers that at least one loaded node is recorded under. */
export interface LinkedTargets {
  tasks: ReadonlySet<string>;
  issues: ReadonlySet<string>;
}

/**
 * The dedicated condition for a linked tag: the task condition for a task-name
 * tag, the Issue condition for an Issue-reference tag. If the linked tag is the
 * current tag selection it is replaced, otherwise the tag selection is kept.
 * Returns null for unlinked tags and for tasks or Issue numbers no loaded node
 * is recorded under.
 */
export function linkedCondition(
  filters: Filters,
  candidate: TagCandidate,
  known: LinkedTargets,
): Filters | null {
  const tag = filters.tag === candidate.tag ? "" : filters.tag;
  if (candidate.kind.kind === "task" && known.tasks.has(candidate.kind.task))
    return { ...filters, task: candidate.kind.task, tag };
  if (candidate.kind.kind === "issue" && known.issues.has(candidate.kind.issue))
    return { ...filters, issue: candidate.kind.issue, tag };
  return null;
}

/** How the selected tag relates to the library and to the other conditions. */
export function selectedTagState(
  nodes: KnowledgeNode[],
  tag: string,
  resultCount: number,
): "none" | "ok" | "empty" | "unknown" {
  if (!tag) return "none";
  if (!nodes.some((n) => n.tags.includes(tag))) return "unknown";
  return resultCount > 0 ? "ok" : "empty";
}
