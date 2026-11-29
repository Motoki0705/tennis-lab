import assert from "node:assert/strict";
import test from "node:test";
import {
  activeFilterKeys,
  EMPTY_FILTERS,
  facetCounts,
  filterNodes,
  relaxedCounts,
  type Filters,
} from "../src/lib/explorer";
import {
  compareIssueNumbers,
  orderStatuses,
  statusLabel,
} from "../src/lib/filter-labels";
import {
  groupTagCandidates,
  linkedCondition,
  selectedTagState,
  tagCandidates,
  tagMatches,
  visibleTagCandidates,
  type TagCandidate,
} from "../src/lib/tag-facets";
import {
  buildTagGroupIndex,
  buildTaskTagAliasIndex,
  classifyTag,
  TAG_GROUPS,
  TASK_TAG_ALIASES,
} from "../src/lib/tag-groups";
import { getGraph } from "../src/lib/nodes";
import type { KnowledgeNode } from "../src/lib/types";

// Isolated fixture: counts below are derived from these nodes only.
let sequence = 0;
function node(
  fields: Partial<KnowledgeNode> & { task: string },
): KnowledgeNode {
  sequence += 1;
  return {
    id: `run-fixture-${sequence}`,
    type: "run",
    title: `fixture ${sequence}`,
    sequence,
    recordedAt: "2026-01-01",
    papers: [],
    searchText: "",
    file: `nodes/${fields.task}/${sequence}.md`,
    parents: [],
    members: [],
    relations: [],
    tags: [],
    bodyHtml: "",
    ...fields,
  };
}
const NODES = [
  node({
    task: "alpha",
    tags: ["x", "y"],
    status: "done",
    provider: "codex",
    issue: 1,
    papers: ["p1"],
    title: "gvhmr one",
  }),
  node({
    task: "alpha",
    tags: ["x"],
    status: "failed",
    provider: "claude",
    issue: [1, 2],
  }),
  node({
    task: "beta",
    tags: ["x", "z"],
    status: "done",
    provider: "codex",
    issue: 2,
    papers: ["p1"],
    title: "gvhmr two",
  }),
  node({
    task: "beta",
    tags: ["y", "dino"],
    status: "done",
    provider: "codex",
  }),
  node({ task: "alpha", tags: ["no-dino"], status: "done" }),
  node({ task: "alpha", tags: [] }),
];
const TASKS = new Set(["alpha", "beta"]);
const filtersWith = (fields: Partial<Filters>): Filters => ({
  ...EMPTY_FILTERS,
  ...fields,
});
const counts = (filters: Filters) =>
  Object.fromEntries(
    tagCandidates(NODES, filters, TASKS).map((c) => [c.tag, c.count]),
  );

test("tag candidates drop only the tag selection and apply every other condition", () => {
  // The selected tag does not narrow its own candidates.
  assert.deepEqual(counts(filtersWith({ tag: "z" })), counts(EMPTY_FILTERS));
  assert.deepEqual(counts(EMPTY_FILTERS), {
    x: 3,
    y: 2,
    z: 1,
    dino: 1,
    "no-dino": 1,
  });
  // Each remaining condition narrows the population.
  assert.deepEqual(counts(filtersWith({ task: "alpha", tag: "z" })), {
    x: 2,
    y: 1,
    "no-dino": 1,
  });
  assert.deepEqual(counts(filtersWith({ query: "GVHMR" })), {
    x: 2,
    y: 1,
    z: 1,
  });
  assert.deepEqual(counts(filtersWith({ status: "failed" })), { x: 1 });
  assert.deepEqual(counts(filtersWith({ provider: "codex" })), {
    x: 2,
    y: 2,
    z: 1,
    dino: 1,
  });
  assert.deepEqual(counts(filtersWith({ issue: "2" })), { x: 2, z: 1 });
  assert.deepEqual(counts(filtersWith({ paper: "p1" })), { x: 2, y: 1, z: 1 });
});

test("each candidate count is the result size of selecting that tag", () => {
  const cases: Partial<Filters>[] = [
    {},
    { task: "alpha" },
    { task: "beta", tag: "x" },
    { status: "done", paper: "p1" },
    { query: "gvhmr", issue: "1" },
  ];
  for (const fields of cases) {
    const filters = filtersWith(fields);
    for (const c of tagCandidates(NODES, filters, TASKS))
      assert.equal(
        c.count,
        filterNodes(NODES, { ...filters, tag: c.tag }).length,
        `${JSON.stringify(fields)} / ${c.tag}`,
      );
  }
});

test("counts are nodes carrying a value, not occurrences", () => {
  const repeated = [node({ task: "alpha", tags: ["x", "x"], issue: [3, 3] })];
  assert.deepEqual(facetCounts(repeated, EMPTY_FILTERS, "tag"), [
    { value: "x", count: 1 },
  ]);
  assert.deepEqual(facetCounts(repeated, EMPTY_FILTERS, "issue"), [
    { value: "3", count: 1 },
  ]);
});

test("candidates sort by count, then by tag name in code-unit order", () => {
  const nodes = [
    node({ task: "alpha", tags: ["d", "b", "a", "C"] }),
    node({ task: "alpha", tags: ["d", "b", "a", "C"] }),
    node({ task: "alpha", tags: ["d", "e"] }),
  ];
  assert.deepEqual(
    tagCandidates(nodes, EMPTY_FILTERS, TASKS).map((c) => c.tag),
    ["d", "C", "a", "b", "e"],
  );
});

test("issue and other facets ignore nodes without the field", () => {
  assert.equal(
    filterNodes(NODES, filtersWith({ issue: "undefined" })).length,
    0,
  );
  assert.deepEqual(facetCounts(NODES, EMPTY_FILTERS, "provider"), [
    { value: "codex", count: 3 },
    { value: "claude", count: 1 },
  ]);
});

test("the group table keeps dino and no-dino as different tags in different groups", () => {
  assert.deepEqual(classifyTag("dino", TASKS), {
    kind: "group",
    group: "model",
  });
  assert.deepEqual(classifyTag("no-dino", TASKS), { kind: "other" });
  const candidates = tagCandidates(NODES, EMPTY_FILTERS, TASKS);
  const dino = candidates.find((c) => c.tag === "dino")!;
  const noDino = candidates.find((c) => c.tag === "no-dino")!;
  assert.equal(dino.count, 1);
  assert.equal(noDino.count, 1);
  const sections = groupTagCandidates(candidates);
  const sectionOf = (tag: string) =>
    sections.find((s) => s.items.some((c) => c.tag === tag))?.id;
  assert.equal(sectionOf("dino"), "model");
  assert.equal(sectionOf("no-dino"), "other");
  // Separator variants are listed individually; the table never aliases them.
  assert.deepEqual(classifyTag("meiji_4cam", TASKS), {
    kind: "group",
    group: "data",
  });
  assert.deepEqual(classifyTag("meiji-4cam", TASKS), {
    kind: "group",
    group: "data",
  });
});

test("task names and Issue references are linked tags; the table cannot be ambiguous", () => {
  assert.deepEqual(classifyTag("alpha", TASKS), {
    kind: "task",
    task: "alpha",
  });
  // Task names take precedence over the table.
  assert.deepEqual(classifyTag("dino", new Set(["dino"])), {
    kind: "task",
    task: "dino",
  });
  assert.deepEqual(classifyTag("issue1044", TASKS), {
    kind: "issue",
    issue: "1044",
  });
  assert.deepEqual(classifyTag("issue-0983", TASKS), {
    kind: "issue",
    issue: "983",
  });
  assert.deepEqual(classifyTag("i2520", TASKS), {
    kind: "issue",
    issue: "2520",
  });
  assert.deepEqual(classifyTag("pr-1041", TASKS), { kind: "other" });
  assert.deepEqual(classifyTag("issue", TASKS), { kind: "other" });
  assert.throws(
    () =>
      buildTagGroupIndex([
        { id: "model", label: "", description: "", tags: ["a"] },
        { id: "data", label: "", description: "", tags: ["a"] },
      ]),
    /both model and data/,
  );
  assert.throws(
    () =>
      buildTagGroupIndex([
        { id: "model", label: "", description: "", tags: ["i12"] },
      ]),
    /Issue reference/,
  );
  // The shipped table indexes without error and lists each tag once.
  const index = buildTagGroupIndex(TAG_GROUPS);
  assert.equal(index.size, TAG_GROUPS.flatMap((g) => g.tags).length);
});

test("grouped view follows table order, puts other last and leaves linked tags out", () => {
  const candidates = tagCandidates(
    [
      node({
        task: "alpha",
        tags: ["alpha", "issue7", "cpu", "seed42", "dino", "zzz"],
      }),
      node({ task: "alpha", tags: ["cpu", "zzz"] }),
    ],
    EMPTY_FILTERS,
    TASKS,
  );
  const sections = groupTagCandidates(candidates);
  assert.deepEqual(
    sections.map((s) => s.id),
    ["model", "training", "runtime", "other"],
  );
  assert.ok(sections.every((s) => s.items.length > 0));
  const shown = sections.flatMap((s) => s.items.map((c) => c.tag));
  assert.ok(!shown.includes("alpha") && !shown.includes("issue7"));
});

test("initial slices keep the top candidates and the selected tag reachable", () => {
  const items: TagCandidate[] = Array.from({ length: 15 }, (_, i) => ({
    tag: `t${String(i).padStart(2, "0")}`,
    count: 15 - i,
    kind: { kind: "other" },
  }));
  const top = visibleTagCandidates(items, {
    limit: 10,
    expanded: false,
    selected: "",
  });
  assert.deepEqual(
    top.shown.map((c) => c.tag),
    items.slice(0, 10).map((c) => c.tag),
  );
  assert.equal(top.hidden, 5);
  const pinned = visibleTagCandidates(items, {
    limit: 10,
    expanded: false,
    selected: "t12",
  });
  assert.equal(pinned.shown.length, 11);
  assert.equal(pinned.shown.at(-1)!.tag, "t12");
  assert.equal(pinned.hidden, 4);
  const all = visibleTagCandidates(items, {
    limit: 10,
    expanded: true,
    selected: "",
  });
  assert.equal(all.shown.length, 15);
  assert.equal(all.hidden, 0);
});

test("name search ignores case and treats -, _ and spaces alike without merging tags", () => {
  assert.ok(tagMatches("meiji_4cam", "Meiji 4CAM"));
  assert.ok(tagMatches("meiji-4cam", "meiji_4"));
  assert.ok(tagMatches("no-dino", "dino"));
  assert.ok(!tagMatches("dino", "dinov"));
  assert.ok(tagMatches("anything", "  "));
});

test("linked tags route to the task or Issue condition", () => {
  const [task, issue, unknownIssue] = tagCandidates(
    [node({ task: "alpha", tags: ["alpha", "issue2", "issue99"] })],
    EMPTY_FILTERS,
    TASKS,
  ).sort((a, b) => a.tag.localeCompare(b.tag));
  const known = { tasks: TASKS, issues: new Set(["1", "2"]) };
  assert.deepEqual(
    linkedCondition(filtersWith({ tag: "alpha" }), task, known),
    filtersWith({ task: "alpha" }),
  );
  assert.deepEqual(
    linkedCondition(filtersWith({ tag: "x" }), issue, known),
    filtersWith({ tag: "x", issue: "2" }),
  );
  assert.equal(linkedCondition(EMPTY_FILTERS, unknownIssue, known), null);
  assert.equal(
    linkedCondition(
      EMPTY_FILTERS,
      { tag: "x", count: 1, kind: { kind: "other" } },
      known,
    ),
    null,
  );
  // A task listed in the sidebar (e.g. from Papers) but without nodes gets no route.
  assert.equal(
    linkedCondition(EMPTY_FILTERS, task, {
      tasks: new Set(),
      issues: known.issues,
    }),
    null,
  );
});

test("listed hyphenated task tags route to their task and stay raw tags", () => {
  const tasks = new Set(["court_detection", "alpha"]);
  const nodes = [
    node({
      task: "court_detection",
      tags: ["court-detection", "court_detection"],
    }),
    node({
      task: "alpha",
      tags: ["court-detection", "ball-detection", "alpha-detection"],
    }),
  ];
  assert.deepEqual(classifyTag("court-detection", tasks), {
    kind: "task",
    task: "court_detection",
  });
  // Listed aliases are classified even when the task has no loaded node.
  assert.deepEqual(classifyTag("ball-detection", tasks), {
    kind: "task",
    task: "ball_detection",
  });
  // Nothing is inferred: an unlisted look-alike stays an ordinary tag.
  assert.deepEqual(classifyTag("alpha-detection", tasks), { kind: "other" });

  const candidates = tagCandidates(nodes, EMPTY_FILTERS, tasks);
  const byTag = new Map(candidates.map((c) => [c.tag, c]));
  // The alias and the exact task-name tag remain separate raw tags with their own counts.
  assert.equal(byTag.get("court-detection")!.count, 2);
  assert.equal(byTag.get("court_detection")!.count, 1);
  assert.equal(
    filterNodes(nodes, filtersWith({ tag: "court-detection" })).length,
    2,
  );
  const shown = groupTagCandidates(candidates).flatMap((s) =>
    s.items.map((c) => c.tag),
  );
  assert.ok(
    !shown.includes("court-detection") && !shown.includes("ball-detection"),
  );
  assert.ok(shown.includes("alpha-detection"));

  const known = {
    tasks: new Set(nodes.map((n) => n.task)),
    issues: new Set<string>(),
  };
  assert.deepEqual(
    linkedCondition(
      filtersWith({ tag: "court-detection" }),
      byTag.get("court-detection")!,
      known,
    ),
    filtersWith({ task: "court_detection" }),
  );
  assert.equal(
    linkedCondition(EMPTY_FILTERS, byTag.get("ball-detection")!, known),
    null,
  );
});

test("the task alias table cannot route a tag two ways or to a non-task", () => {
  const groups = buildTagGroupIndex(TAG_GROUPS);
  const shipped = buildTaskTagAliasIndex(TASK_TAG_ALIASES, groups);
  assert.equal(shipped.size, TASK_TAG_ALIASES.length);
  for (const [tag, task] of shipped) {
    assert.notEqual(tag, task);
    assert.ok(!groups.has(tag));
  }
  assert.throws(
    () => buildTaskTagAliasIndex([["dino", "alpha"]], groups),
    /both model and the task aliases/,
  );
  assert.throws(
    () => buildTaskTagAliasIndex([["i12", "alpha"]], groups),
    /Issue reference/,
  );
  assert.throws(
    () => buildTaskTagAliasIndex([["a-b", "Not-A-Task"]], groups),
    /not a task name/,
  );
  assert.throws(
    () => buildTaskTagAliasIndex([["alpha", "alpha"]], groups),
    /the task name itself/,
  );
  assert.throws(
    () =>
      buildTaskTagAliasIndex(
        [
          ["a-b", "alpha"],
          ["a-b", "beta"],
        ],
        groups,
      ),
    /listed twice/,
  );
});

// Values arriving from URLs or frontmatter that name Object.prototype members.
const PROTOTYPE_NAMES = [
  "__proto__",
  "constructor",
  "toString",
  "hasOwnProperty",
];

test("prototype member names are plain values in labels, tag classes and orders", () => {
  for (const name of PROTOTYPE_NAMES) {
    assert.equal(statusLabel(name), name);
    assert.deepEqual(classifyTag(name, TASKS), { kind: "other" });
    assert.deepEqual(classifyTag(name, new Set([name])), {
      kind: "task",
      task: name,
    });
  }
  assert.deepEqual(orderStatuses(["toString", "done", ...PROTOTYPE_NAMES]), [
    "done",
    "__proto__",
    "constructor",
    "hasOwnProperty",
    "toString",
  ]);
  // Numbers first (newest first), then hand-written non-numbers verbatim.
  assert.deepEqual(
    ["constructor", "12", "__proto__", "9", "1044"].sort(compareIssueNumbers),
    ["1044", "12", "9", "__proto__", "constructor"],
  );
  // Tables may list such names without them leaking into other lookups.
  const groups = buildTagGroupIndex([
    { id: "model", label: "", description: "", tags: ["constructor"] },
  ]);
  assert.equal(groups.get("constructor"), "model");
  assert.equal(groups.get("toString"), undefined);
  const aliases = buildTaskTagAliasIndex([["__proto__", "alpha"]], groups);
  assert.equal(aliases.get("__proto__"), "alpha");
  assert.equal(aliases.get("hasOwnProperty"), undefined);
});

test("prototype member names are counted and filtered like any other value", () => {
  const nodes = [
    node({
      task: "alpha",
      tags: ["__proto__", "constructor"],
      status: "__proto__",
      provider: "toString",
    }),
    node({
      task: "alpha",
      tags: ["constructor", "hasOwnProperty"],
      status: "done",
      provider: "constructor",
    }),
  ];
  assert.deepEqual(
    tagCandidates(nodes, EMPTY_FILTERS, TASKS).map((c) => [
      c.tag,
      c.count,
      c.kind.kind,
    ]),
    [
      ["constructor", 2, "other"],
      ["__proto__", 1, "other"],
      ["hasOwnProperty", 1, "other"],
    ],
  );
  assert.deepEqual(facetCounts(nodes, EMPTY_FILTERS, "status"), [
    { value: "__proto__", count: 1 },
    { value: "done", count: 1 },
  ]);
  assert.deepEqual(facetCounts(nodes, EMPTY_FILTERS, "provider"), [
    { value: "constructor", count: 1 },
    { value: "toString", count: 1 },
  ]);
  assert.equal(
    filterNodes(nodes, filtersWith({ status: "__proto__", tag: "constructor" }))
      .length,
    1,
  );
  // Values no node carries (as from a hand-edited URL) match nothing.
  const fromUrl = filtersWith({
    task: "__proto__",
    status: "constructor",
    provider: "hasOwnProperty",
    tag: "toString",
    issue: "constructor",
    paper: "__proto__",
  });
  assert.equal(filterNodes(nodes, fromUrl).length, 0);
  assert.equal(selectedTagState(nodes, "toString", 0), "unknown");
  for (const key of ["status", "provider", "issue", "paper"] as const)
    assert.deepEqual(facetCounts(nodes, fromUrl, key), []);
  const conflicting = filtersWith({
    status: "__proto__",
    tag: "hasOwnProperty",
  });
  assert.deepEqual(relaxedCounts(nodes, conflicting), [
    { key: "status", count: 1 },
    { key: "tag", count: 1 },
  ]);
  const candidate = tagCandidates(nodes, conflicting, TASKS)[0];
  assert.equal(
    linkedCondition(conflicting, candidate, {
      tasks: TASKS,
      issues: new Set(),
    }),
    null,
  );
});

test("a selected tag reports whether it is unknown or empty under the other conditions", () => {
  assert.equal(selectedTagState(NODES, "", 0), "none");
  assert.equal(selectedTagState(NODES, "missing", 0), "unknown");
  const filters = filtersWith({ task: "alpha", tag: "z" });
  assert.equal(
    selectedTagState(NODES, "z", filterNodes(NODES, filters).length),
    "empty",
  );
  assert.equal(
    selectedTagState(
      NODES,
      "z",
      filterNodes(NODES, filtersWith({ tag: "z" })).length,
    ),
    "ok",
  );
});

test("relaxed counts show the result of dropping each active condition alone", () => {
  const filters = filtersWith({ task: "alpha", tag: "z", order: "oldest" });
  assert.deepEqual(activeFilterKeys(filters), ["task", "tag"]);
  assert.deepEqual(relaxedCounts(NODES, filters), [
    { key: "task", count: 1 },
    { key: "tag", count: 4 },
  ]);
});

test("labels keep raw values reachable and order statuses and Issues predictably", () => {
  assert.equal(statusLabel("done"), "完了");
  assert.equal(statusLabel("unexpected"), "unexpected");
  assert.deepEqual(
    orderStatuses(["zzz", "planned", "done", "failed", "done"]),
    ["done", "failed", "planned", "zzz"],
  );
  assert.deepEqual(["9", "1044", "983"].sort(compareIssueNumbers), [
    "1044",
    "983",
    "9",
  ]);
});

test("real library: every candidate count equals the result of selecting it", async () => {
  // Property check on live data; no library size or tag count is fixed here.
  const graph = await getGraph();
  const tasks = new Set(graph.nodes.map((n) => n.task));
  const byTask = new Map<string, number>();
  for (const n of graph.nodes)
    byTask.set(n.task, (byTask.get(n.task) ?? 0) + 1);
  const largest = [...byTask].sort((a, b) => b[1] - a[1])[0][0];
  for (const filters of [EMPTY_FILTERS, filtersWith({ task: largest })]) {
    const candidates = tagCandidates(graph.nodes, filters, tasks);
    assert.ok(candidates.length > 0);
    for (const c of candidates.slice(0, 40))
      assert.equal(
        c.count,
        filterNodes(graph.nodes, { ...filters, tag: c.tag }).length,
      );
    const base = filterNodes(graph.nodes, filters);
    assert.ok(
      candidates.every((c) => base.some((n) => n.tags.includes(c.tag))),
    );
  }
});
