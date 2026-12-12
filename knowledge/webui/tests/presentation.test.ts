import assert from "node:assert/strict";
import test from "node:test";
import { comparisonRows } from "../src/lib/compare";
import { nodeConnections } from "../src/lib/connections";
import { externalIdLinks } from "../src/lib/external-ids";
import {
  compactNumber,
  formatMetric,
  formatUtcTimestamp,
  issueNumbers,
  monthKey,
  monthLabel,
  sequenceLabel,
  shortDay,
  sourceHost,
} from "../src/lib/format";
import { GROUP_HEADER, GROUP_PAD, layoutGraph, NODE_W, RUN_H, type LayoutNode } from "../src/lib/layout";
import { graphMetrics, headlineMetrics } from "../src/lib/metrics";
import { relationKindLabel } from "../src/lib/relation-kinds";
import { blobUrl, commitUrl, issueUrl, knowledgeBlobUrl, pullUrl } from "../src/lib/repo";
import { taskInfo } from "../src/lib/tasks";
import { markdownExcerpt } from "../src/lib/text";
import { highlightParts, listedDay, monthSections, queryWords } from "../src/lib/timeline";
import type { KnowledgeNode, TaskInfo } from "../src/lib/types";

function node(fields: Partial<KnowledgeNode> & Pick<KnowledgeNode, "id">): KnowledgeNode {
  return {
    type: "run",
    title: fields.id,
    task: "alpha",
    sequence: 1,
    recordedAt: "2026-01-01",
    papers: [],
    searchText: "",
    file: `nodes/alpha/${fields.id}.md`,
    parents: [],
    members: [],
    relations: [],
    tags: [],
    ...fields,
  };
}

test("numbers are compact for scanning but never lose integers or read as integers", () => {
  assert.equal(compactNumber(1718), "1,718");
  assert.equal(compactNumber(0.382341), "0.382341");
  // Six significant digits below 1,000.
  assert.equal(compactNumber(0.38234123456), "0.382341");
  // Two decimals from 1,000, so 1502.48 never reads as an integer.
  assert.equal(compactNumber(1502.4812), "1,502.48");
  assert.equal(compactNumber(-1234.5), "-1,234.5");
  assert.equal(compactNumber(Number.NaN), "NaN");
  assert.equal(compactNumber(Number.POSITIVE_INFINITY), "Infinity");
  // Non-numbers keep the exact display used everywhere else.
  assert.equal(formatMetric(true), "true");
  assert.equal(formatMetric({ mean: 0.25 }), '{"mean":0.25}');
  assert.equal(formatMetric(undefined), "—");
});

test("dates, record times, sequences, issues and hosts format predictably", () => {
  assert.equal(monthKey("2026-09-15"), "2026-09");
  assert.equal(monthKey("2026-9-15"), null);
  assert.equal(monthLabel("2026-09"), "2026年9月");
  assert.equal(shortDay("2026-09-15"), "09/15");
  assert.equal(shortDay("unknown"), "unknown");
  assert.equal(formatUtcTimestamp("2026-12-03T09:20:00Z"), "2026-12-03 09:20:00 UTC");
  assert.equal(sequenceLabel(42), "000042");
  assert.deepEqual(issueNumbers(undefined), []);
  assert.deepEqual(issueNumbers(7), [7]);
  assert.deepEqual(issueNumbers([7, 9]), [7, 9]);
  assert.equal(sourceHost("https://www.arxiv.org/abs/1"), "arxiv.org");
  assert.equal(sourceHost("not a url"), "not a url");
});

test("the list groups consecutive days by month and keeps undated records visible", () => {
  const items = [
    node({ id: "run-a", date: "2026-12-02" }),
    node({ id: "run-b", recordedAt: "2026-12-01" }),
    node({ id: "run-c", date: "2026-11-30" }),
    node({ id: "run-d", date: "someday" }),
    node({ id: "run-e", date: "2026-12-05" }),
  ];
  assert.equal(listedDay(items[1]), "2026-12-01");
  assert.deepEqual(
    monthSections(items).map((s) => [s.label, s.items.map((n) => n.id)]),
    [
      ["2026年12月", ["run-a", "run-b"]],
      ["2026年11月", ["run-c"]],
      ["日付不明", ["run-d"]],
      // A month that reappears later in the order gets its own section.
      ["2026年12月", ["run-e"]],
    ],
  );
});

test("search highlighting is case-insensitive, merges overlaps and keeps the text intact", () => {
  assert.deepEqual(queryWords("  GVHMR  accad "), ["gvhmr", "accad"]);
  const parts = highlightParts("ACCAD・GVHMR混合", ["accad", "cad・g"]);
  assert.equal(parts.map((p) => p.text).join(""), "ACCAD・GVHMR混合");
  assert.deepEqual(
    parts.filter((p) => p.match).map((p) => p.text),
    ["ACCAD・G"],
  );
  assert.deepEqual(highlightParts("plain", []), [{ text: "plain", match: false }]);
});

test("note excerpts read as text and keep identifiers", () => {
  const excerpt = markdownExcerpt(
    "## 見出し\n\n**速い打球**でも `ball_detection` の [結果](runs/a.md) を見る。\n\n```py\nprint(1)\n```\n- 箇条書き",
  );
  assert.equal(excerpt, "見出し 速い打球でも ball_detection の 結果 を見る。 箇条書き");
  const long = markdownExcerpt("あ".repeat(200), 10);
  assert.equal(long, `${"あ".repeat(10)}…`);
});

test("comparison rows separate conflicting values from keys only some experiments record", () => {
  const rows = comparisonRows([
    { lr: 0.001, seed: 1, only_a: true },
    { lr: 0.001, seed: 2 },
    undefined,
  ]);
  assert.deepEqual(rows.map((r) => r.key), ["lr", "only_a", "seed"]);
  const [lr, onlyA, seed] = rows;
  // A missing record still makes the row differ, but is not a value conflict.
  assert.deepEqual([lr.differs, lr.conflict], [true, false]);
  assert.deepEqual(lr.values, ["0.001", "0.001", "—"]);
  assert.deepEqual([onlyA.differs, onlyA.conflict], [true, false]);
  assert.deepEqual([seed.differs, seed.conflict], [true, true]);
  // One experiment never differs from itself.
  assert.equal(comparisonRows([{ a: 1 }])[0].differs, false);
  // Keys named like Object.prototype members are ordinary keys.
  const proto = comparisonRows([{ constructor: 1 }, {}]);
  assert.deepEqual(proto[0].raw, [1, undefined]);
});

test("headline measurements follow the recorded order; graph headlines use the fixed priority", () => {
  const metrics = { rows: 10, loss: 0.5, position_error_m: 0.3, canonical_mpjpe: 0.2 };
  assert.deepEqual(headlineMetrics(metrics, 2), [["rows", 10], ["loss", 0.5]]);
  assert.deepEqual(headlineMetrics(undefined, 2), []);
  assert.deepEqual(graphMetrics(metrics), [
    ["position_error_m", 0.3],
    ["loss", 0.5],
    ["canonical_mpjpe_m", 0.2],
  ]);
  // Inherited names are never treated as recorded measurements.
  assert.deepEqual(graphMetrics({}), []);
});

test("node connections cover both directions and keep dangling references", () => {
  const nodes = [
    node({ id: "run-base" }),
    node({ id: "run-x", parents: ["run-base", "run-base"], relations: [{ to: "run-y", rel: "compares" }, { to: "run-gone" }] }),
    node({ id: "run-y", relations: [{ to: "run-x", rel: "replicates" }] }),
    node({ id: "run-child", parents: ["run-x"] }),
    node({ id: "group-g", type: "group", members: ["run-x"] }),
  ];
  const groups = nodeConnections(nodes[1], nodes);
  assert.deepEqual(
    groups.map((g) => [g.label, g.items]),
    [
      ["前提", [{ id: "run-base" }]],
      ["所属グループ", [{ id: "group-g" }]],
      ["関連（この記録から）", [{ id: "run-y", rel: "compares" }, { id: "run-gone", rel: undefined }]],
      ["関連（ほかの記録から）", [{ id: "run-y", rel: "replicates" }]],
      ["後続", [{ id: "run-child" }]],
    ],
  );
  assert.deepEqual(nodeConnections(nodes[0], [nodes[0]]), []);
});

test("relation kinds, external identifiers and repository links are explicit", () => {
  assert.equal(relationKindLabel("addresses_same_question"), "同じ問い");
  assert.equal(relationKindLabel("compares"), "比較");
  assert.equal(relationKindLabel("brand_new_kind"), "brand_new_kind");
  assert.equal(relationKindLabel("constructor"), "constructor");
  assert.deepEqual(
    externalIdLinks({ zotero: "ABC", openalex: "W1", arxiv: "2409.06662", doi: "10.1/x y" }),
    [
      { namespace: "arxiv", label: "arXiv", value: "2409.06662", href: "https://arxiv.org/abs/2409.06662" },
      { namespace: "doi", label: "DOI", value: "10.1/x y", href: "https://doi.org/10.1/x%20y" },
      { namespace: "openalex", label: "OpenAlex", value: "W1", href: "https://openalex.org/W1" },
      { namespace: "zotero", label: "zotero", value: "ABC", href: null },
    ],
  );
  const sha = "a".repeat(40);
  assert.equal(commitUrl(sha, undefined), `https://github.com/Motoki0705/tennis-lab/commit/${sha}`);
  assert.equal(commitUrl(sha, "git@github.com:Motoki0705/tennis-lab.git"), `https://github.com/Motoki0705/tennis-lab/commit/${sha}`);
  assert.equal(commitUrl(sha, "https://github.com/other/repo.git"), null);
  assert.equal(commitUrl("abc123", undefined), null);
  assert.equal(commitUrl(42, undefined), null);
  assert.equal(issueUrl(12), "https://github.com/Motoki0705/tennis-lab/issues/12");
  assert.equal(pullUrl(13), "https://github.com/Motoki0705/tennis-lab/pull/13");
  assert.equal(blobUrl("a b/c#d.md"), "https://github.com/Motoki0705/tennis-lab/blob/main/a%20b/c%23d.md");
  assert.equal(
    knowledgeBlobUrl("nodes/plcs/000001-run-x.md"),
    "https://github.com/Motoki0705/tennis-lab/blob/main/knowledge/nodes/plcs/000001-run-x.md",
  );
});

test("task registry lookups use own entries only", () => {
  const tasks: Record<string, TaskInfo> = { plcs: { id: "plcs", status: "active" } };
  assert.equal(taskInfo(tasks, "plcs")?.status, "active");
  assert.equal(taskInfo(tasks, "constructor"), undefined);
  assert.equal(taskInfo(tasks, "toString"), undefined);
});

test("the graph layout packs unrelated clusters in list order without overlap", () => {
  const nodes: LayoutNode[] = [
    ...Array.from({ length: 12 }, (_, i) => ({ id: `run-solo-${i}`, type: "run" as const, members: [] })),
    { id: "run-a", type: "run", members: [] },
    { id: "run-b", type: "run", members: [] },
  ];
  const placements = layoutGraph(nodes, [{ source: "run-a", target: "run-b" }]);
  const at = new Map(placements.map((p) => [p.id, p.position]));
  const boxes = placements.map((p) => ({ ...p.position, w: NODE_W, h: RUN_H }));
  for (const [i, a] of boxes.entries())
    for (const b of boxes.slice(i + 1))
      assert.ok(a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y, "boxes overlap");
  // Unrelated records wrap into rows instead of one long rank.
  assert.ok(new Set(boxes.map((b) => b.y)).size > 1);
  // Clusters follow the given order: the first record starts the first row.
  assert.deepEqual(at.get("run-solo-0"), { x: 0, y: 0 });
  // A prerequisite still puts the child below its parent.
  assert.ok(at.get("run-b")!.y > at.get("run-a")!.y);
});

test("groups enclose their runs, stay top-level when nested and keep their own prerequisites", () => {
  const nodes: LayoutNode[] = [
    { id: "group-outer", type: "group", members: ["run-in", "group-inner"] },
    { id: "group-inner", type: "group", members: ["run-in", "run-deep"] },
    { id: "run-in", type: "run", members: [] },
    { id: "run-deep", type: "run", members: [] },
    { id: "run-after", type: "run", members: [] },
  ];
  const placements = layoutGraph(nodes, [{ source: "group-outer", target: "run-after" }]);
  const byId = new Map(placements.map((p) => [p.id, p]));
  // Groups come first, so React Flow sees each parent before its children.
  assert.deepEqual(placements.map((p) => p.kind), ["group", "group", "run", "run", "run"]);
  // The first group listing a run contains it; a nested group is not contained.
  assert.equal(byId.get("run-in")!.parent, "group-outer");
  assert.equal(byId.get("run-deep")!.parent, "group-inner");
  assert.equal(byId.get("group-inner")!.parent, undefined);
  // Positions inside a group are relative to its box, below the header.
  assert.deepEqual(byId.get("run-in")!.position, { x: GROUP_PAD, y: GROUP_HEADER });
  const outer = byId.get("group-outer")!;
  assert.deepEqual(outer.size, { w: NODE_W + GROUP_PAD * 2, h: GROUP_HEADER + RUN_H + GROUP_PAD });
  // The group's own prerequisite edge orders the top-level layout.
  assert.ok(byId.get("run-after")!.position.y > outer.position.y);
});
