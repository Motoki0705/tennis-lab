import assert from "node:assert/strict";
import { promises as fs } from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

// The knowledge root is read when the modules load, so point it at a
// temporary library before importing them (each test file runs in its own process).
const root = await fs.mkdtemp(path.join(os.tmpdir(), "knowledge-render-"));
process.env.KNOWLEDGE_DIR = root;
const { renderSummary } = await import("../src/lib/content");
const { readTaskRegistry } = await import("../src/lib/task-registry");
const { getGraph, getNodeDetail } = await import("../src/lib/nodes");

function nodeFile(task: string, sequence: number, id: string, fields: Record<string, unknown>, body: string) {
  const lines = Object.entries({ id, type: "run", task, sequence, recorded_at: "2026-12-01", ...fields }).map(
    ([key, value]) => `${key}: ${JSON.stringify(value)}`,
  );
  return {
    file: path.join(root, "nodes", task, `${String(sequence).padStart(6, "0")}-${id}.md`),
    text: `---\n${lines.join("\n")}\n---\n${body}\n`,
  };
}

async function write({ file, text }: { file: string; text: string }) {
  await fs.mkdir(path.dirname(file), { recursive: true });
  await fs.writeFile(file, text);
}

test.after(() => fs.rm(root, { recursive: true, force: true }));

test("the summary gets numbered heading IDs and a matching contents list", () => {
  const { html, toc } = renderSummary(
    "# Title\n\n## First **part**\n\ntext\n\n### Detail\n\n#### Deep\n\n## Second\n\n<h2 id=\"evil\">raw</h2>\n",
    path.join(root, "summary.md"),
    new Map(),
  );
  assert.deepEqual(toc, [
    { id: "sec-1", level: 2, text: "First part" },
    { id: "sec-2", level: 3, text: "Detail" },
    { id: "sec-3", level: 2, text: "Second" },
  ]);
  assert.match(html, /<h2 id="sec-1">First <strong>part<\/strong><\/h2>/);
  assert.match(html, /<h3 id="sec-2">Detail<\/h3>/);
  assert.match(html, /<h1>Title<\/h1>/);
  assert.match(html, /<h4>Deep<\/h4>/);
  // Raw HTML cannot add other heading IDs.
  assert.ok(!html.includes('id="evil"'));
});

test("rendered links leave the library in a new tab and images load lazily", () => {
  const target = path.join(root, "nodes", "alpha", "000001-run-a.md");
  const { html } = renderSummary(
    "[web](https://example.org) [node](nodes/alpha/000001-run-a.md) ![plot](runs/run-a/x.png)",
    path.join(root, "summary.md"),
    new Map([[target, "/?node=run-a"]]),
  );
  assert.match(html, /<a href="https:\/\/example.org" target="_blank" rel="noreferrer">web<\/a>/);
  assert.match(html, /<a href="\/\?node=run-a">node<\/a>/);
  assert.match(html, /<img src="\/api\/assets\/run-a\/x.png" alt="plot" loading="lazy" decoding="async" \/>/);
});

test("the task registry is optional, strict when present and own-keyed", async () => {
  const file = path.join(root, "registry", "tasks.yaml");
  assert.deepEqual(await readTaskRegistry(file), {});
  await fs.mkdir(path.dirname(file), { recursive: true });
  await fs.writeFile(
    file,
    "schema_version: 1\ntasks:\n  plcs:\n    status: active\n    module: src/tasks/plcs\n  ball_refiner:\n    status: retired\n    since: '2026-10-06'\n    successor: ball_refiner_3d\n",
  );
  assert.deepEqual(await readTaskRegistry(file), {
    plcs: { id: "plcs", status: "active", module: "src/tasks/plcs" },
    ball_refiner: { id: "ball_refiner", status: "retired", since: "2026-10-06", successor: "ball_refiner_3d" },
  });
  for (const broken of [
    "schema_version: 2\ntasks: {}\n",
    "schema_version: 1\ntasks:\n  plcs:\n    status: paused\n",
    "schema_version: 1\ntasks:\n  Bad-Name:\n    status: active\n",
    "schema_version: 1\ntasks:\n  plcs:\n    status: active\n    note: ''\n",
  ]) {
    await fs.writeFile(file, broken);
    await assert.rejects(readTaskRegistry(file), /registry\/tasks\.yaml/);
  }
  await fs.rm(path.dirname(file), { recursive: true });
});

test("cached node parses always match the current files, links included", async () => {
  await fs.mkdir(path.join(root, "reading_library", "papers"), { recursive: true });
  await fs.writeFile(path.join(root, "summary.md"), "# Summary\n\n## Topic\n\nsee [b](nodes/alpha/000002-run-b.md)\n");
  const a = nodeFile("alpha", 1, "run-a", { title: "A", repro: { commit: "c".repeat(40) } }, "Link to [b](000002-run-b.md).");
  const b = nodeFile("alpha", 2, "run-b", { title: "B", artifacts: { ckpt: "runs/run-b/best.pt" } }, "Body B");
  await write(a);
  await write(b);

  let graph = await getGraph();
  assert.deepEqual(graph.nodes.map((n) => [n.id, n.title]), [["run-a", "A"], ["run-b", "B"]]);
  assert.ok(!("bodyHtml" in graph.nodes[0]), "the list payload carries no rendered findings");
  assert.deepEqual(graph.summaryToc, [{ id: "sec-1", level: 2, text: "Topic" }]);
  assert.match(graph.summaryHtml, /href="\/\?node=run-b"/);
  let detail = await getNodeDetail("run-a");
  assert.match(detail!.bodyHtml, /href="\/\?node=run-b"/);
  assert.deepEqual(detail!.repro, { commit: "c".repeat(40) });
  assert.deepEqual((await getNodeDetail("run-b"))!.artifacts, { ckpt: "runs/run-b/best.pt" });
  assert.equal(await getNodeDetail("run-missing"), undefined);

  // An edited file shows on the next load.
  await write({ file: a.file, text: a.text.replace('"A"', '"A2"').replace("Link to", "Now links to") });
  graph = await getGraph();
  assert.equal(graph.nodes[0].title, "A2");
  assert.match((await getNodeDetail("run-a"))!.bodyHtml, /Now links to/);

  // Removing the link target re-renders the unchanged file: the link now points at GitHub.
  await fs.rm(b.file);
  graph = await getGraph();
  assert.deepEqual(graph.nodes.map((n) => n.id), ["run-a"]);
  detail = await getNodeDetail("run-a");
  assert.match(detail!.bodyHtml, /href="https:\/\/github\.com\/Motoki0705\/tennis-lab\/blob\/main\/[^"]*000002-run-b\.md"/);
  assert.equal(await getNodeDetail("run-b"), undefined);

  // A new file appears, and its target turns the link back into an in-app link.
  await write(b);
  await getGraph();
  assert.match((await getNodeDetail("run-a"))!.bodyHtml, /href="\/\?node=run-b"/);
});
