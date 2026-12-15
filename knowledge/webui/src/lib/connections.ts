import type { KnowledgeNode } from "./types";

export interface ConnectionGroup {
  /** Heading shown above the group. */
  label: string;
  items: { id: string; rel?: string }[];
}

/**
 * Every recorded link of a node, grouped by meaning: what it builds on, the
 * groups it belongs to, its members, relations in both directions and the
 * experiments that build on it. Links are listed as stored (duplicates within
 * a group once); a target missing from the library stays listed so the
 * reader sees the dangling reference.
 */
export function nodeConnections(node: KnowledgeNode, nodes: readonly KnowledgeNode[]): ConnectionGroup[] {
  const unique = (items: { id: string; rel?: string }[]) => {
    const seen = new Set<string>();
    return items.filter((item) => {
      const key = `${item.id}\0${item.rel ?? ""}`;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
  };
  const others = nodes.filter((n) => n.id !== node.id);
  const groups: ConnectionGroup[] = [
    { label: "前提", items: node.parents.map((id) => ({ id })) },
    {
      label: "所属グループ",
      items: others.filter((n) => n.type === "group" && n.members.includes(node.id)).map((n) => ({ id: n.id })),
    },
    { label: "メンバー", items: node.members.map((id) => ({ id })) },
    { label: "関連（この記録から）", items: node.relations.map((r) => ({ id: r.to, rel: r.rel })) },
    {
      label: "関連（ほかの記録から）",
      items: others.flatMap((n) => n.relations.filter((r) => r.to === node.id).map((r) => ({ id: n.id, rel: r.rel }))),
    },
    { label: "後続", items: others.filter((n) => n.parents.includes(node.id)).map((n) => ({ id: n.id })) },
  ];
  return groups.map((g) => ({ ...g, items: unique(g.items) })).filter((g) => g.items.length > 0);
}
