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
  papersByReadingDate,
  readingStatusCounts,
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
  assert.equal(paper.readingStatus, "unverified");
  assert.equal(paper.file, "reading_library/papers/paper-2024-gvhmr.md");
  assert.equal(paper.source, "https://arxiv.org/abs/2409.06662v1");
  assert.deepEqual(paper.externalIds, { arxiv: "2409.06662" });
  assert.match(paper.summaries[0], /Gravity-View/);
  assert.match(paper.adoptions.plcs[0].reason, /PLCS/);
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

test("Papers date order and facets preserve undated cards and input rank", () => {
  const sample: Paper[] = [
    {
      id: "paper-2026-reader-one",
      readingStatus: "read",
      readDate: "2026-11-18",
      file: "reading_library/papers/paper-2026-reader-one.md",
      title: "Read Tennis Study",
      year: 2026,
      authors: ["Alice"],
      source: "https://example.org/read-one",
      summaries: ["Reading summary"],
      adoptions: { event_vlm: [{ author: "user", reason: "Comparison" }] },
      externalIds: {},
      bodyHtml: "",
      reading: [{ status: "read", author: "user", date: "2026-11-18" }],
      notes: [{ id: "note-edited", writer: "user-edited", recordedAt: "2026-11-21T08:00:00Z", paperIds: ["paper-2026-reader-one"], bodyHtml: "<p>Edited note</p>", excerpt: "Edited note" }],
      relations: [],
    },
    {
      id: "paper-2024-legacy-one",
      readingStatus: "read",
      readDate: "2026-12-09",
      file: "reading_library/papers/paper-2024-legacy-one.md",
      title: "Legacy Tennis Study",
      year: 2024,
      authors: ["Bob"],
      source: "https://example.org/legacy-one",
      summaries: ["Legacy summary"],
      adoptions: { event_vlm: [{ author: "ai", reason: "Event benchmark" }] },
      externalIds: {},
      bodyHtml: "",
      reading: [{ status: "read", author: "user", date: "2026-12-09" }],
      notes: [{ id: "note-ai", writer: "ai", recordedAt: "2026-12-11T08:00:00Z", paperIds: ["paper-2024-legacy-one"], bodyHtml: "<p>Summary note</p>", excerpt: "Summary note" }],
      relations: [],
    },
    {
      id: "paper-2023-other-task",
      readingStatus: "unverified",
      readDate: null,
      file: "reading_library/papers/paper-2023-other-task.md",
      title: "Ball Tracking Study",
      year: 2023,
      authors: ["Carol"],
      source: "https://example.org/other-task",
      summaries: ["Other summary"],
      adoptions: {},
      externalIds: {},
      bodyHtml: "",
      reading: [{ status: "unverified", author: "ai" }],
      notes: [],
      relations: [],
    },
  ];
  assert.deepEqual(
    papersByReadingDate(sample).map((p) => p.id),
    ["paper-2024-legacy-one", "paper-2026-reader-one", "paper-2023-other-task"],
  );
  const adopted = filterPapers(sample, { task: "event_vlm", paperWriter: "" });
  assert.deepEqual(readingStatusCounts(adopted), { read: 2, unverified: 0 });
  assert.deepEqual(
    adopted.map((p) => p.id),
    ["paper-2026-reader-one", "paper-2024-legacy-one"],
  );
  assert.deepEqual(
    filterPapers(sample, { task: "event_vlm", paperWriter: "user-edited" }).map((p) => p.id),
    ["paper-2026-reader-one"],
  );
  assert.equal(filterPapers(sample, { task: "", paperWriter: "" }).length, 3);
  assert.deepEqual(
    filterPapers(sample, { task: "", paperWriter: "user" }),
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
