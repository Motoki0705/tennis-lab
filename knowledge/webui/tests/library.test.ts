import assert from "node:assert/strict";
import test from "node:test";
import path from "node:path";
import { getGraph } from "../src/lib/nodes";
import { renderMarkdown } from "../src/lib/content";
import {
  EMPTY_FILTERS,
  filterNodes,
  filterPapers,
  formatValue,
  metricsCsv,
  paperTierCounts,
} from "../src/lib/explorer";
import type { Paper } from "../src/lib/types";

test("real library loads task nodes, stable ids, papers and linked summary", async () => {
  const graph = await getGraph();
  assert.ok(graph.nodes.length >= 200);
  assert.ok(graph.nodes.filter((n) => n.type === "run").length >= 173);
  assert.ok(new Set(graph.nodes.map((n) => n.task)).size >= 7);
  assert.equal(new Set(graph.nodes.map((n) => n.id)).size, graph.nodes.length);
  // The summary changes with research decisions; only its node links are a contract.
  assert.match(graph.summaryHtml, /href="\/\?node=run-[a-z0-9-]+"/);
  const paper = graph.papers.find((p) => p.id === "paper-2024-gvhmr")!;
  assert.equal(paper.tier, "unverified");
  assert.equal(paper.file, "Papers/unverified/paper-2024-gvhmr/paper.md");
  assert.equal(paper.source, "https://arxiv.org/abs/2409.06662v1");
  assert.deepEqual(paper.externalIds, { arxiv: "2409.06662" });
  assert.match(paper.summary, /Gravity-View/);
  assert.match(paper.reason, /PLCS/);
  assert.match(paper.bodyHtml, /固定split/);
  assert.ok(graph.nodes.filter((n) => n.papers.includes(paper.id)).length >= 3);
  const node = graph.nodes.find(
    (n) => n.id === "run-plcs-accad-gvhmr-meiji-1000-v1-train",
  )!;
  assert.equal(node.date, "2026-09-15");
});

test("filters combine task, query and paper without mixing task sequences", async () => {
  const graph = await getGraph();
  const filtered = filterNodes(graph.nodes, {
    ...EMPTY_FILTERS,
    task: "plcs",
    query: "GVHMR",
    paper: "paper-2024-gvhmr",
    order: "oldest",
  });
  assert.ok(filtered.length >= 3);
  assert.ok(filtered.every((n) => n.task === "plcs"));
  assert.equal(filtered[0].date, "2026-09-14");
  const future = {
    ...filtered[0],
    id: "run-future",
    sequence: 500,
    date: "2020-01-01",
  };
  assert.equal(
    filterNodes([future, ...filtered], { ...EMPTY_FILTERS, order: "oldest" })[0]
      .id,
    future.id,
  );
  assert.equal(
    filterNodes(graph.nodes, { ...EMPTY_FILTERS, task: "missing" }).length,
    0,
  );
});

test("filterPapers and paperTierCounts separate human-approved and unverified papers", () => {
  const sample: Paper[] = [
    {
      id: "paper-2026-human-one",
      tier: "human",
      file: "Papers/human/paper-2026-human-one/paper.md",
      title: "Human Approved Tennis Study",
      year: 2026,
      authors: ["Alice"],
      tasks: ["event_vlm"],
      source: "https://example.org/human-one",
      summary: "Approved summary",
      reason: "Human reason",
      externalIds: {},
      bodyHtml: "",
    },
    {
      id: "paper-2024-legacy-one",
      tier: "unverified",
      file: "Papers/unverified/paper-2024-legacy-one/paper.md",
      title: "Legacy Tennis Study",
      year: 2024,
      authors: ["Bob"],
      tasks: ["event_vlm", "tennis_scene"],
      source: "https://example.org/legacy-one",
      summary: "Legacy summary",
      reason: "Legacy reason",
      externalIds: {},
      bodyHtml: "",
    },
    {
      id: "paper-2023-other-task",
      tier: "unverified",
      file: "Papers/unverified/paper-2023-other-task/paper.md",
      title: "Ball Tracking Study",
      year: 2023,
      authors: ["Carol"],
      tasks: ["ball_detection"],
      source: "https://example.org/other-task",
      summary: "Other summary",
      reason: "Other reason",
      externalIds: {},
      bodyHtml: "",
    },
  ];
  assert.deepEqual(
    paperTierCounts(sample, { task: "event_vlm", query: "" }),
    { total: 2, counts: { human: 1, unverified: 1 } },
  );
  assert.deepEqual(
    filterPapers(sample, { task: "event_vlm", query: "", paperTier: "human" }).map((p) => p.id),
    ["paper-2026-human-one"],
  );
  assert.deepEqual(
    filterPapers(sample, { task: "", query: "tennis", paperTier: "unverified" }).map((p) => p.id),
    ["paper-2024-legacy-one"],
  );
  assert.deepEqual(
    filterPapers(sample, { task: "ball_detection", query: "", paperTier: "human" }),
    [],
  );
});

test("markdown strips scripts and javascript URLs while resolving local graph links", () => {
  const file = path.resolve("../summary.md");
  const target = path.resolve("../nodes/plcs/000001-run-test.md");
  const html = renderMarkdown(
    '<script>alert(1)</script>\n\n[bad](javascript:alert) [good](nodes/plcs/000001-run-test.md) <img src="x" onerror="alert(1)">',
    file,
    new Map([[target, "/?node=run-test"]]),
  );
  assert.ok(
    !html.includes("<script") &&
      !html.includes("javascript:") &&
      !html.includes("onerror"),
  );
  assert.ok(html.includes('href="/?node=run-test"'));
});

test("CSV retains metric union and escapes formula injection", async () => {
  const graph = await getGraph();
  const node = { ...graph.nodes[0], metrics: { x: "=1+1", y: 'a,"b' } };
  const csv = metricsCsv([node]);
  assert.ok(csv.includes('"\'=1+1"'));
  assert.ok(csv.includes('"a,""b"'));
});

test("schema-compatible structured metrics preserve values in display and CSV", async () => {
  const graph = await getGraph();
  const metrics = {
    position_error_m: { mean: 0.25, std: 0.03 },
    slices: [0.1, { error: 0.2 }],
    passed: false,
    missing: null,
  };
  assert.equal(formatValue(metrics.position_error_m), '{"mean":0.25,"std":0.03}');
  assert.equal(formatValue(metrics.slices), '[0.1,{"error":0.2}]');
  assert.equal(formatValue(metrics.passed), "false");
  assert.equal(formatValue(metrics.missing), "—");
  const csv = metricsCsv([{ ...graph.nodes[0], metrics }]);
  assert.ok(csv.includes('"{""mean"":0.25,""std"":0.03}"'));
  assert.ok(csv.includes('"[0.1,{""error"":0.2}]"'));
  assert.ok(csv.includes('"false"'));
  assert.ok(!csv.includes('[object Object]'));
});
