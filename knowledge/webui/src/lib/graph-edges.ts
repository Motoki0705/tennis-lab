import type { KnowledgeEdge, KnowledgeNode } from "./types";

/**
 * Edges among the given nodes: prerequisite (parent → child), group
 * membership and optional relations. References to nodes outside the set are
 * skipped, so a filtered set yields only its internal edges.
 */
export function buildEdges(nodes: readonly KnowledgeNode[]): KnowledgeEdge[] {
  const known = new Set(nodes.map((n) => n.id));
  const edges: KnowledgeEdge[] = [];
  for (const n of nodes) {
    for (const p of n.parents) {
      if (known.has(p)) edges.push({ id: `${p}->${n.id}`, source: p, target: n.id, kind: "parent" });
    }
    if (n.type === "group") {
      for (const m of n.members) {
        if (known.has(m)) edges.push({ id: `${n.id}~${m}`, source: n.id, target: m, kind: "member" });
      }
    }
    for (const r of n.relations) {
      if (known.has(r.to))
        edges.push({ id: `${n.id}=>${r.to}`, source: n.id, target: r.to, kind: "relation", label: r.rel });
    }
  }
  return edges;
}
