/**
 * Display subsets for the citation explorer. These functions decide what is
 * drawn or grouped on screen; they never change which references a search
 * contains or how rankings count them (see citations.ts for the aggregation).
 */
import {
  CITATION_ROLES,
  DECISION_LABELS,
  IDENTIFICATION_LABELS,
  TEXT_LABELS,
} from "./citation-types";
import type {
  CitationLibrary,
  CitationPaper,
  CitationReference,
  CitationRole,
  CitationSearch,
} from "./citation-types";
import { citationRelations } from "./citations";
import type { CitationRelation, ScopedReference } from "./citations";

/** Map node id of a relation's target; each unidentified reference is its own node. */
export function relationTargetId(rel: CitationRelation): string {
  return rel.target?.id ?? `unresolved:${rel.id}`;
}

/**
 * A role filter with at most this many map nodes (root included) is drawn
 * completely. Above it the map starts from the search skeleton, which is also
 * capped at this many papers.
 */
export const MAP_FULL_NODE_LIMIT = 16;
/** Relations revealed per node and per "show more" step in neighbourhood mode. */
export const MAP_NEIGHBOR_STEP = 6;

export interface CitationMapScope {
  /** Draw every relation of the current role filter. */
  all: boolean;
  /**
   * Node id -> number of its highest-priority relations to draw. The root and
   * the selection default to one step; other ids absent from the filter are ignored.
   */
  revealed: Readonly<Record<string, number>>;
}

/**
 * Scope after "show more" on a drawn node: exactly `step` more of the node's
 * own relations (fewer when fewer are hidden), the next ones by priority.
 * Revealing a node that is not on a drawn path may also draw that path.
 */
export function revealMore(
  relations: CitationRelation[],
  search: Pick<CitationSearch, "root_id" | "roles" | "generations">,
  selectedId: string,
  scope: CitationMapScope,
  id: string,
  step: number = MAP_NEIGHBOR_STEP,
): CitationMapScope {
  const base = citationMapView(relations, search, selectedId, scope);
  if (!(id in base.degree))
    throw new Error(`revealMore: ${id} is not drawn on the citation map`);
  const goal = base.hidden[id] - Math.min(step, base.hidden[id]);
  // One more top-priority slot draws at most one more of the node's relations,
  // so the smallest sufficient count adds exactly the goal. Relations drawn for
  // other reasons may sit anywhere in the order, hence the search from 1.
  for (let count = 1; count <= base.degree[id]; count++) {
    const next = { ...scope, revealed: { ...scope.revealed, [id]: count } };
    if (citationMapView(relations, search, selectedId, next).hidden[id] <= goal)
      return next;
  }
  return {
    ...scope,
    revealed: { ...scope.revealed, [id]: base.degree[id] },
  };
}
export const INITIAL_MAP_SCOPE: CitationMapScope = { all: false, revealed: {} };

export interface CitationMapSource {
  id: string;
  title: string;
  /** Relations this expanded paper cites under the current role filter. */
  relations: number;
  /** Relations incident to this paper that are not drawn. */
  hidden: number;
  drawn: boolean;
}

/** Map nodes split into identified papers and unidentified references. */
export interface CitationMapNodeCounts {
  /** Identified papers, the root included. */
  papers: number;
  /** Unidentified references; each is its own node. */
  unresolved: number;
}

export interface CitationMapView {
  /** The role filter has more nodes than MAP_FULL_NODE_LIMIT. */
  large: boolean;
  /**
   * Every relation of the role filter is drawn, whether by "show all", by
   * revealing step by step, or because the filter is small.
   */
  full: boolean;
  /** Drawn relations, in input order. */
  relations: CitationRelation[];
  /** Drawn node ids: root first, then by first appearance in `relations`. */
  nodeIds: string[];
  /** `nodeIds` split by kind. */
  drawnNodes: CitationMapNodeCounts;
  /** Drawn node id -> incident relations of the role filter that are not drawn. */
  hidden: Record<string, number>;
  /** Drawn node id -> all incident relations of the role filter. */
  degree: Record<string, number>;
  /** Papers that cite something under the role filter, in search expansion order. */
  sources: CitationMapSource[];
  /** Relation ids on a shortest citation path from the root to the selection. */
  path: string[];
  /** The whole role filter; `nodes` is `papers + unresolved`. */
  total: { relations: number; nodes: number } & CitationMapNodeCounts;
}

/** Shortest directed citation path (relation ids) or [] when unreachable. */
function shortestPath(
  relations: CitationRelation[],
  from: string,
  to: string,
): string[] {
  if (from === to) return [];
  const out = new Map<string, CitationRelation[]>();
  for (const rel of relations) {
    const list = out.get(rel.source.id);
    if (list) list.push(rel);
    else out.set(rel.source.id, [rel]);
  }
  const via = new Map<string, CitationRelation>();
  const queue = [from];
  const seen = new Set(queue);
  while (queue.length) {
    const id = queue.shift()!;
    for (const rel of out.get(id) ?? []) {
      const next = relationTargetId(rel);
      if (seen.has(next)) continue;
      seen.add(next);
      via.set(next, rel);
      if (next === to) {
        const path: string[] = [];
        for (let at = to; at !== from; at = via.get(at)!.source.id)
          path.unshift(via.get(at)!.id);
        return path;
      }
      queue.push(next);
    }
  }
  return [];
}

/**
 * Choose the drawn subset of role-filtered relations. Small filters are drawn
 * completely. Large ones start from the search skeleton (relations between
 * papers the search reached, by generation, up to `fullNodes` papers) plus the
 * root's highest-priority relations, then add the neighbourhoods of revealed
 * and selected papers, each with a path that connects it to the root.
 */
export function citationMapView(
  relations: CitationRelation[],
  search: Pick<CitationSearch, "root_id" | "roles" | "generations">,
  selectedId: string,
  scope: CitationMapScope,
  limits: { fullNodes: number; step: number } = {
    fullNodes: MAP_FULL_NODE_LIMIT,
    step: MAP_NEIGHBOR_STEP,
  },
): CitationMapView {
  const rootId = search.root_id;
  const incident = new Map<string, CitationRelation[]>();
  const outDegree = new Map<string, number>();
  const inDegree = new Map<string, number>();
  const titles = new Map<string, string>();
  const unresolvedIds = new Set<string>();
  const link = (id: string, rel: CitationRelation) => {
    const list = incident.get(id);
    if (list) list.push(rel);
    else incident.set(id, [rel]);
  };
  for (const rel of relations) {
    const source = rel.source.id;
    const target = relationTargetId(rel);
    link(source, rel);
    if (target !== source) link(target, rel);
    outDegree.set(source, (outDegree.get(source) ?? 0) + 1);
    inDegree.set(target, (inDegree.get(target) ?? 0) + 1);
    titles.set(source, rel.source.title);
    titles.set(target, rel.target?.title ?? rel.references[0].citation);
    if (!rel.target) unresolvedIds.add(target);
  }
  const allNodes = new Set([rootId, ...incident.keys()]);
  const total = {
    relations: relations.length,
    nodes: allNodes.size,
    papers: allNodes.size - unresolvedIds.size,
    unresolved: unresolvedIds.size,
  };
  const large = total.nodes > limits.fullNodes;
  const selected = selectedId && allNodes.has(selectedId) ? selectedId : "";
  const path = selected ? shortestPath(relations, rootId, selected) : [];
  const drawn = new Set<string>();
  if (!large || scope.all) for (const rel of relations) drawn.add(rel.id);
  else {
    const generation = new Map<string, number>();
    for (const g of search.generations)
      for (const id of g.paper_ids) generation.set(id, g.depth);
    const skeleton = relations
      .filter(
        (rel) =>
          rel.target &&
          generation.has(rel.source.id) &&
          generation.has(rel.target.id),
      )
      .sort(
        (a, b) =>
          generation.get(a.source.id)! - generation.get(b.source.id)! ||
          generation.get(a.target!.id)! - generation.get(b.target!.id)!,
      );
    const skeletonNodes = new Set([rootId]);
    for (const rel of skeleton) {
      const added = [rel.source.id, rel.target!.id].filter(
        (id) => !skeletonNodes.has(id),
      );
      if (skeletonNodes.size + added.length > limits.fullNodes) continue;
      for (const id of added) skeletonNodes.add(id);
      drawn.add(rel.id);
    }
    const tracked = new Set(search.roles);
    const other = (rel: CitationRelation, id: string) =>
      rel.source.id === id ? relationTargetId(rel) : rel.source.id;
    // Papers that were themselves expanded, then the searched roles, then
    // targets cited by several sources, then identified before unidentified.
    const rank = (rel: CitationRelation, id: string) => {
      const o = other(rel, id);
      return [
        (outDegree.get(o) ?? 0) > 0 ? 0 : 1,
        rel.roles.some((r) => tracked.has(r)) ? 0 : 1,
        -(inDegree.get(o) ?? 0),
        rel.target ? 0 : 1,
      ];
    };
    const reveal = (id: string, count: number) => {
      const ordered = [...(incident.get(id) ?? [])].sort((a, b) => {
        const ka = rank(a, id);
        const kb = rank(b, id);
        for (let i = 0; i < ka.length; i++)
          if (ka[i] !== kb[i]) return ka[i] - kb[i];
        return (
          titles.get(other(a, id))!.localeCompare(titles.get(other(b, id))!) ||
          a.id.localeCompare(b.id)
        );
      });
      for (const rel of ordered.slice(0, count)) drawn.add(rel.id);
    };
    const focus: Record<string, number> = { ...scope.revealed };
    if (selected && !(selected in focus)) focus[selected] = limits.step;
    reveal(rootId, focus[rootId] ?? limits.step);
    for (const [id, count] of Object.entries(focus)) {
      if (id === rootId || !allNodes.has(id)) continue;
      for (const relId of shortestPath(relations, rootId, id)) drawn.add(relId);
      reveal(id, count);
    }
    for (const relId of path) drawn.add(relId);
  }
  const shown = relations.filter((rel) => drawn.has(rel.id));
  const nodeIds = [
    ...new Set([
      rootId,
      ...shown.flatMap((rel) => [rel.source.id, relationTargetId(rel)]),
      ...(selected ? [selected] : []),
    ]),
  ];
  const hidden: Record<string, number> = {};
  const degree: Record<string, number> = {};
  for (const id of nodeIds) {
    const all = incident.get(id) ?? [];
    degree[id] = all.length;
    hidden[id] = all.filter((r) => !drawn.has(r.id)).length;
  }
  const drawnIds = new Set(nodeIds);
  const sources = [...new Set(relations.map((rel) => rel.source.id))].map(
    (id) => ({
      id,
      title: titles.get(id)!,
      relations: outDegree.get(id)!,
      hidden: (incident.get(id) ?? []).filter((r) => !drawn.has(r.id)).length,
      drawn: drawnIds.has(id),
    }),
  );
  const drawnUnresolved = nodeIds.filter((id) => unresolvedIds.has(id)).length;
  return {
    large,
    full: shown.length === relations.length,
    relations: shown,
    nodeIds,
    drawnNodes: {
      papers: nodeIds.length - drawnUnresolved,
      unresolved: drawnUnresolved,
    },
    hidden,
    degree,
    sources,
    path,
    total,
  };
}

export interface CitationMapStatus {
  /**
   * small: the filter is drawn completely without staging; all: a large
   * filter with every relation drawn; partial: part of a large filter.
   */
  state: "small" | "all" | "partial";
  label: string;
  /** Offer the action that draws every relation. */
  offerAll: boolean;
  /** Offer the return to the initial skeleton. */
  offerReset: boolean;
}

/** What the map's scope bar says and offers for a view and its scope. */
export function citationMapStatus(
  view: CitationMapView,
  scope: CitationMapScope,
): CitationMapStatus {
  if (!view.large)
    return {
      state: "small",
      label: "すべての関係を表示中",
      offerAll: false,
      offerReset: false,
    };
  const changed = scope.all || Object.keys(scope.revealed).length > 0;
  return view.full
    ? {
        state: "all",
        label: "全関係を表示中",
        offerAll: false,
        offerReset: changed,
      }
    : {
        state: "partial",
        label: "探索の骨格と周辺を表示中",
        offerAll: true,
        offerReset: changed,
      };
}

/** Relation counts per role filter; "" is every role. Same rows as the map. */
export function roleRelationCounts(
  rows: ScopedReference[],
): { role: CitationRole | ""; relations: number }[] {
  return (["", ...CITATION_ROLES] as const).map((role) => ({
    role,
    relations: citationRelations(rows, role).length,
  }));
}

export interface CitationIssueRow {
  key: string;
  source: CitationPaper;
  /** null when the whole paper is the problem (its text fetch failed). */
  reference: CitationReference | null;
  /** Problem labels, e.g. ["未同定", "役割判定不能"]. */
  problems: string[];
  /** problems joined; the "kind" used for grouping. */
  kind: string;
}

/**
 * Resolve every recorded search issue to its paper/reference and problem
 * labels. Validated libraries guarantee consistency, so a mismatch throws.
 */
export function citationIssueRows(
  library: CitationLibrary,
  search: CitationSearch,
): CitationIssueRow[] {
  const byId = new Map(library.papers.map((p) => [p.id, p]));
  return search.issues.map((issue) => {
    const key = `${issue.paper_id}/${issue.ref_id}`;
    const source = byId.get(issue.paper_id);
    if (!source)
      throw new Error(`${search.id}: issue ${key} names an unknown paper`);
    if (issue.ref_id === null) {
      if (source.text_status !== "failed")
        throw new Error(`${search.id}: issue ${key} has no failed text`);
      const problems = [TEXT_LABELS.failed];
      return { key, source, reference: null, problems, kind: problems[0] };
    }
    const reference = source.references.find((r) => r.ref_id === issue.ref_id);
    if (!reference)
      throw new Error(`${search.id}: issue ${key} names an unknown reference`);
    const problems: string[] = [
      ...(reference.identification_status === "resolved"
        ? []
        : [IDENTIFICATION_LABELS[reference.identification_status]]),
      ...(reference.decision_status === "classified"
        ? []
        : [DECISION_LABELS[reference.decision_status]]),
    ];
    if (!problems.length)
      throw new Error(`${search.id}: issue ${key} has no problem state`);
    return { key, source, reference, problems, kind: problems.join(" · ") };
  });
}

export type IssueGrouping = "source" | "kind";
export interface CitationIssueGroup {
  id: string;
  label: string;
  rows: CitationIssueRow[];
  /** Counts inside the group: kinds for a source group, sources for a kind group. */
  breakdown: [string, number][];
}

function countBy<T>(items: T[], key: (item: T) => string): [string, number][] {
  const counts = new Map<string, number>();
  for (const item of items)
    counts.set(key(item), (counts.get(key(item)) ?? 0) + 1);
  return [...counts.entries()].sort(
    (a, b) => b[1] - a[1] || a[0].localeCompare(b[0]),
  );
}

/**
 * Partition issues by citing paper (search expansion order) or by problem kind
 * (most frequent first). Every issue lands in exactly one group.
 */
export function groupCitationIssues(
  rows: CitationIssueRow[],
  search: CitationSearch,
  by: IssueGrouping,
): CitationIssueGroup[] {
  const groups = new Map<string, CitationIssueRow[]>();
  for (const row of rows) {
    const id = by === "source" ? row.source.id : row.kind;
    const list = groups.get(id);
    if (list) list.push(row);
    else groups.set(id, [row]);
  }
  if (by === "kind")
    return countBy(rows, (r) => r.kind).map(([kind]) => ({
      id: kind,
      label: kind,
      rows: groups.get(kind)!,
      breakdown: countBy(groups.get(kind)!, (r) => r.source.title),
    }));
  const order = search.generations.flatMap((g) => g.expanded_ids);
  const position = (id: string) => {
    const index = order.indexOf(id);
    return index < 0 ? order.length : index;
  };
  return [...groups.entries()]
    .sort((a, b) => position(a[0]) - position(b[0]))
    .map(([id, list]) => ({
      id,
      label: list[0].source.title,
      rows: list,
      breakdown: countBy(list, (r) => r.kind),
    }));
}
