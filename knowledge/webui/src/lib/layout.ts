import dagre from "dagre";

import type { KnowledgeNode } from "./types";

export const NODE_W = 260;
export const RUN_H = 150;
// Space reserved at the top of a group box for its header label.
export const GROUP_HEADER = 48;
// Inner padding between a group box edge and the member nodes it encloses.
export const GROUP_PAD = 20;
// Space between separately laid out clusters of the top-level graph.
export const CLUSTER_GAP = 120;
// Width to height ratio the packed clusters aim for (a landscape screen).
const PACK_ASPECT = 16 / 9;

/** The parts of a node the layout reads; small enough to send to a worker. */
export type LayoutNode = Pick<KnowledgeNode, "id" | "type" | "members">;
export type LayoutEdge = { source: string; target: string };
type Size = { w: number; h: number };
type Pos = { x: number; y: number };

/**
 * Where one node goes. A run inside a group has `parent` and a position
 * relative to the group box; every other position is absolute. Groups carry
 * their box size and come before the runs they contain.
 */
export type Placement = {
  id: string;
  kind: "run" | "group";
  position: Pos;
  parent?: string;
  size?: Size;
};

/**
 * Run a dagre top-to-bottom layout over the given ids and return positions
 * (top-left, normalized so the content starts at the origin) plus the overall
 * content size.
 */
function dagreLayout(
  ids: string[],
  sizes: Map<string, Size>,
  edges: LayoutEdge[],
): { pos: Map<string, Pos>; width: number; height: number } {
  const g = new dagre.graphlib.Graph();
  g.setDefaultEdgeLabel(() => ({}));
  g.setGraph({ rankdir: "TB", nodesep: 50, ranksep: 80, marginx: 8, marginy: 8 });

  for (const id of ids) {
    const s = sizes.get(id)!;
    g.setNode(id, { width: s.w, height: s.h });
  }
  for (const e of edges) {
    if (sizes.has(e.source) && sizes.has(e.target)) g.setEdge(e.source, e.target);
  }
  dagre.layout(g);

  const raw = new Map<string, Pos>();
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const id of ids) {
    const n = g.node(id);
    const s = sizes.get(id)!;
    const x = n.x - s.w / 2;
    const y = n.y - s.h / 2;
    raw.set(id, { x, y });
    minX = Math.min(minX, x);
    minY = Math.min(minY, y);
    maxX = Math.max(maxX, x + s.w);
    maxY = Math.max(maxY, y + s.h);
  }
  if (!Number.isFinite(minX)) {
    return { pos: new Map(), width: 0, height: 0 };
  }
  const pos = new Map<string, Pos>();
  for (const [id, p] of raw) pos.set(id, { x: p.x - minX, y: p.y - minY });
  return { pos, width: maxX - minX, height: maxY - minY };
}

/**
 * Lay out each connected cluster with dagre and pack the clusters into rows,
 * in the order of their first id. One dagre layout over hundreds of unrelated
 * records would put them all in a single rank: slow to order and too wide to
 * read when the whole graph is fitted to the screen.
 */
function packedLayout(ids: string[], sizes: Map<string, Size>, edges: LayoutEdge[]): Map<string, Pos> {
  const index = new Map(ids.map((id, i) => [id, i]));
  const root = ids.map((_, i) => i);
  const find = (i: number): number => {
    while (root[i] !== i) {
      root[i] = root[root[i]];
      i = root[i];
    }
    return i;
  };
  for (const e of edges) {
    const a = index.get(e.source);
    const b = index.get(e.target);
    if (a === undefined || b === undefined) continue;
    const [ra, rb] = [find(a), find(b)];
    // The earlier id stays the root, so a cluster is keyed by its first member.
    if (ra !== rb) root[Math.max(ra, rb)] = Math.min(ra, rb);
  }
  const clusters = new Map<number, string[]>();
  ids.forEach((id, i) => {
    const members = clusters.get(find(i));
    if (members) members.push(id);
    else clusters.set(find(i), [id]);
  });
  const laid = Array.from(clusters.values(), (members) => {
    if (members.length === 1) {
      const size = sizes.get(members[0])!;
      return { pos: new Map([[members[0], { x: 0, y: 0 }]]), width: size.w, height: size.h };
    }
    const inside = new Set(members);
    return dagreLayout(members, sizes, edges.filter((e) => inside.has(e.source) && inside.has(e.target)));
  });
  const area = laid.reduce((sum, c) => sum + (c.width + CLUSTER_GAP) * (c.height + CLUSTER_GAP), 0);
  const rowWidth = Math.max(0, ...laid.map((c) => c.width), Math.sqrt(area * PACK_ASPECT));
  const pos = new Map<string, Pos>();
  let [x, y, rowHeight] = [0, 0, 0];
  for (const cluster of laid) {
    if (x > 0 && x + cluster.width > rowWidth) {
      [x, y, rowHeight] = [0, y + rowHeight + CLUSTER_GAP, 0];
    }
    for (const [id, p] of cluster.pos) pos.set(id, { x: p.x + x, y: p.y + y });
    x += cluster.width + CLUSTER_GAP;
    rowHeight = Math.max(rowHeight, cluster.height);
  }
  return pos;
}

/**
 * Lay out the knowledge graph with groups as enclosing boxes: each run is
 * placed inside the first given group that lists it as a member, and the
 * prerequisite edges order the layout. Group membership is shown by
 * containment, not by edges. Groups themselves stay at the top level, also
 * when another group lists them.
 */
export function layoutGraph(nodes: readonly LayoutNode[], parentEdges: readonly LayoutEdge[]): Placement[] {
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const groups = nodes.filter((n) => n.type === "group");
  const runs = nodes.filter((n) => n.type === "run");

  // run id -> the given group that first claims it as a member.
  const groupOf = new Map<string, string>();
  for (const g of groups) {
    for (const m of g.members) {
      if (byId.get(m)?.type === "run" && !groupOf.has(m)) groupOf.set(m, g.id);
    }
  }

  // 1. Lay out each group's members internally and size its box.
  const groupBox = new Map<string, Size>();
  const childRel = new Map<string, Pos>();
  for (const g of groups) {
    const memberIds = g.members.filter((m) => groupOf.get(m) === g.id);
    if (memberIds.length === 0) {
      groupBox.set(g.id, { w: NODE_W + GROUP_PAD * 2, h: GROUP_HEADER + GROUP_PAD });
      continue;
    }
    const sizes = new Map(memberIds.map((m) => [m, { w: NODE_W, h: RUN_H }]));
    const memberSet = new Set(memberIds);
    const intra = parentEdges.filter((e) => memberSet.has(e.source) && memberSet.has(e.target));
    const { pos, width, height } = dagreLayout(memberIds, sizes, intra);
    for (const m of memberIds) {
      const p = pos.get(m)!;
      childRel.set(m, { x: p.x + GROUP_PAD, y: p.y + GROUP_HEADER });
    }
    groupBox.set(g.id, { w: width + GROUP_PAD * 2, h: GROUP_HEADER + height + GROUP_PAD });
  }

  // 2. Top-level layout over groups + ungrouped runs, clustered in the order
  //    of the given nodes (the list order). Parent edges are mapped to their
  //    containing top-level node; intra-group edges are dropped here.
  const topIds = nodes.filter((n) => !groupOf.has(n.id)).map((n) => n.id);
  const topSizes = new Map<string, Size>();
  for (const id of topIds) topSizes.set(id, groupBox.get(id) ?? { w: NODE_W, h: RUN_H });

  const top = (id: string) => groupOf.get(id) ?? id;
  const topEdges: LayoutEdge[] = [];
  const seen = new Set<string>();
  for (const e of parentEdges) {
    const s = top(e.source);
    const t = top(e.target);
    if (s === t || !topSizes.has(s) || !topSizes.has(t)) continue;
    const key = `${s}->${t}`;
    if (seen.has(key)) continue;
    seen.add(key);
    topEdges.push({ source: s, target: t });
  }
  const topPos = packedLayout(topIds, topSizes, topEdges);

  // 3. Groups precede the runs they contain (React Flow needs parents first).
  const out: Placement[] = groups.map((g) => ({
    id: g.id,
    kind: "group",
    position: topPos.get(g.id)!,
    size: groupBox.get(g.id)!,
  }));
  for (const r of runs) {
    const parent = groupOf.get(r.id);
    out.push(
      parent
        ? { id: r.id, kind: "run", parent, position: childRel.get(r.id)! }
        : { id: r.id, kind: "run", position: topPos.get(r.id)! },
    );
  }
  return out;
}
