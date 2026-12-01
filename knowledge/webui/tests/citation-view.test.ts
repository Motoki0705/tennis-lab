import assert from "node:assert/strict";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { loadCitations } from "../src/lib/citation-library";
import {
  CITATION_ROLES,
  DECISION_LABELS,
  IDENTIFICATION_LABELS,
  TEXT_LABELS,
} from "../src/lib/citation-types";
import type {
  CitationPaper,
  CitationReference,
  CitationRole,
  CitationSearch,
} from "../src/lib/citation-types";
import {
  citationRelations,
  searchReferences,
  type CitationRelation,
} from "../src/lib/citations";
import {
  citationIssueRows,
  citationMapStatus,
  citationMapView,
  groupCitationIssues,
  INITIAL_MAP_SCOPE,
  MAP_FULL_NODE_LIMIT,
  MAP_NEIGHBOR_STEP,
  relationTargetId,
  revealMore,
  roleRelationCounts,
  type CitationMapScope,
  type CitationMapView,
} from "../src/lib/citation-view";

const fixture = await loadCitations(
  fileURLToPath(
    new URL("../../../tests/fixtures/knowledge/citation_map/", import.meta.url),
  ),
);
// The repository's real searches: properties only, never their counts (#2540).
const real = await loadCitations(
  fileURLToPath(new URL("../../citation_map/", import.meta.url)),
);
const roleFilters: (CitationRole | "")[] = ["", ...CITATION_ROLES];

/* ---------- synthetic large search ---------- */

function paper(id: string, title = id): CitationPaper {
  return { id, title, references: [] } as unknown as CitationPaper;
}
function relation(
  source: CitationPaper,
  target: CitationPaper | null,
  roles: CitationRole[],
  ref: string,
): CitationRelation {
  return {
    id: `${source.id}->${target?.id ?? `?${ref}`}`,
    source,
    target,
    roles,
    references: [
      { ref_id: ref, citation: `citation ${ref}` } as CitationReference,
    ],
  };
}
const pad = (n: number) => String(n).padStart(2, "0");
const R = paper("R", "Root");
const H1 = paper("H1", "Hub one");
const H2 = paper("H2", "Hub two");
const leaves = Array.from({ length: 20 }, (_, i) =>
  paper(`L${pad(i + 1)}`, `Leaf ${pad(i + 1)}`),
);
const leaf = (n: number) => leaves[n - 1];
/**
 * R cites H1/H2 (expanded hubs) and L01-L20: L01-L05 in the searched role
 * (comparison), the rest as related work, plus two unidentified references.
 * H1 cites L06-L15, H2 cites L05 and L16-L20, so L05 converges from two sources.
 */
const synthetic: CitationRelation[] = [
  relation(R, H1, ["comparison"], "r1"),
  relation(R, H2, ["related"], "r2"),
  ...leaves.map((l, i) =>
    relation(R, l, i < 5 ? ["comparison"] : ["related"], `r${i + 3}`),
  ),
  relation(R, null, ["comparison"], "r90"),
  relation(R, null, [], "r91"),
  ...leaves
    .slice(5, 15)
    .map((l, i) => relation(H1, l, ["foundation"], `h1-${i}`)),
  relation(H2, leaf(5), ["comparison"], "h2-5"),
  ...leaves.slice(15).map((l, i) => relation(H2, l, ["component"], `h2-${i}`)),
];
const syntheticSearch: Pick<
  CitationSearch,
  "root_id" | "roles" | "generations"
> = {
  root_id: "R",
  roles: ["comparison"],
  generations: [
    { depth: 0, paper_ids: ["R"], expanded_ids: ["R"] },
    { depth: 1, paper_ids: ["H1", "H2"], expanded_ids: ["H1", "H2"] },
  ],
};

function drawnIncident(view: CitationMapView, id: string): string[] {
  return view.relations
    .filter((r) => r.source.id === id || relationTargetId(r) === id)
    .map((r) => (r.source.id === id ? relationTargetId(r) : r.source.id));
}

/** Structural invariants every view must satisfy. */
function assertConsistent(
  view: CitationMapView,
  relations: CitationRelation[],
  rootId: string,
) {
  const ids = new Set(relations.map((r) => r.id));
  const drawn = new Set(view.relations.map((r) => r.id));
  for (const rel of view.relations) assert.ok(ids.has(rel.id));
  // Drawn relations keep input order.
  assert.deepEqual(
    view.relations.map((r) => r.id),
    relations.filter((r) => drawn.has(r.id)).map((r) => r.id),
  );
  assert.equal(view.nodeIds[0], rootId);
  assert.equal(new Set(view.nodeIds).size, view.nodeIds.length);
  for (const rel of view.relations) {
    assert.ok(view.nodeIds.includes(rel.source.id));
    assert.ok(view.nodeIds.includes(relationTargetId(rel)));
  }
  for (const id of view.nodeIds) {
    const incident = relations.filter(
      (r) => r.source.id === id || relationTargetId(r) === id,
    );
    assert.equal(view.degree[id], incident.length, `degree of ${id}`);
    assert.equal(
      view.hidden[id],
      incident.filter((r) => !drawn.has(r.id)).length,
      `hidden of ${id}`,
    );
  }
  assert.equal(view.total.relations, relations.length);
  assert.equal(
    view.total.nodes,
    new Set([
      rootId,
      ...relations.flatMap((r) => [r.source.id, relationTargetId(r)]),
    ]).size,
  );
  // `full` is decided by what is drawn, however it was reached.
  assert.equal(view.full, view.relations.length === relations.length);
  // Nodes split into identified papers (root included) and unidentified
  // references, each of which is its own node.
  assert.equal(
    view.total.papers,
    new Set([
      rootId,
      ...relations.flatMap((r) => [
        r.source.id,
        ...(r.target ? [r.target.id] : []),
      ]),
    ]).size,
  );
  assert.equal(
    view.total.unresolved,
    relations.filter((r) => !r.target).length,
  );
  assert.equal(view.total.papers + view.total.unresolved, view.total.nodes);
  assert.equal(
    view.drawnNodes.unresolved,
    view.relations.filter((r) => !r.target).length,
  );
  assert.equal(
    view.drawnNodes.papers + view.drawnNodes.unresolved,
    view.nodeIds.length,
  );
  assert.deepEqual(
    view.sources.map((s) => s.id),
    [...new Set(relations.map((r) => r.source.id))],
  );
  for (const s of view.sources) {
    assert.equal(
      s.relations,
      relations.filter((r) => r.source.id === s.id).length,
    );
    assert.equal(s.drawn, view.nodeIds.includes(s.id));
  }
  for (const relId of view.path) assert.ok(drawn.has(relId), "path is drawn");
}

/**
 * Reveal step by step, as the "+n" and source buttons do, until nothing is
 * hidden. Until then the scope bar offers every relation; once everything is
 * drawn it says so, without "show all" having been pressed.
 */
function revealEverything(
  relations: CitationRelation[],
  search: Pick<CitationSearch, "root_id" | "roles" | "generations">,
): { view: CitationMapView; scope: CitationMapScope; steps: number } {
  let scope: CitationMapScope = INITIAL_MAP_SCOPE;
  let view = citationMapView(relations, search, "", scope);
  let steps = 0;
  for (;;) {
    assertConsistent(view, relations, search.root_id);
    const node = view.nodeIds.find((id) => view.hidden[id] > 0);
    const source = view.sources.find((s) => !s.drawn);
    const status = citationMapStatus(view, scope);
    if (!node && !source) {
      assert.equal(view.full, true);
      assert.equal(scope.all, false, "reached without show all");
      assert.deepEqual(status, {
        state: "all",
        label: "全関係を表示中",
        offerAll: false,
        offerReset: steps > 0,
      });
      return { view, scope, steps };
    }
    assert.equal(view.full, false);
    assert.deepEqual(status, {
      state: "partial",
      label: "探索の骨格と周辺を表示中",
      offerAll: true,
      offerReset: steps > 0,
    });
    const before = view.relations.length;
    scope = node
      ? revealMore(relations, search, "", scope, node)
      : {
          ...scope,
          revealed: { ...scope.revealed, [source!.id]: MAP_NEIGHBOR_STEP },
        };
    view = citationMapView(relations, search, "", scope);
    steps++;
    assert.ok(
      view.relations.length > before,
      "every step draws a new relation",
    );
  }
}

test("small role filters are drawn completely", () => {
  for (const search of fixture.searches)
    for (const role of roleFilters) {
      const relations = citationRelations(
        searchReferences(fixture, search),
        role,
      );
      const view = citationMapView(relations, search, "", INITIAL_MAP_SCOPE);
      assertConsistent(view, relations, search.root_id);
      assert.equal(
        view.large,
        false,
        `${search.id}/${role} is a small fixture`,
      );
      assert.equal(view.full, true);
      assert.deepEqual(view.relations, relations);
      for (const id of view.nodeIds) assert.equal(view.hidden[id], 0);
      assert.deepEqual(citationMapStatus(view, INITIAL_MAP_SCOPE), {
        state: "small",
        label: "すべての関係を表示中",
        offerAll: false,
        offerReset: false,
      });
    }
});

test("a large search starts from the skeleton and the root's priority relations", () => {
  const view = citationMapView(
    synthetic,
    syntheticSearch,
    "",
    INITIAL_MAP_SCOPE,
  );
  assertConsistent(view, synthetic, "R");
  assert.equal(view.large, true);
  assert.equal(view.full, false);
  assert.deepEqual(citationMapStatus(view, INITIAL_MAP_SCOPE), {
    state: "partial",
    label: "探索の骨格と周辺を表示中",
    offerAll: true,
    offerReset: false,
  });
  // Expanded hubs, then the searched role, convergence (L05 has two sources)
  // first, then title order; unidentified references come last.
  assert.deepEqual(
    drawnIncident(view, "R").sort(),
    ["H1", "H2", "L01", "L02", "L03", "L05"].sort(),
  );
  assert.equal(
    view.hidden.R,
    synthetic.filter((r) => r.source.id === "R").length - MAP_NEIGHBOR_STEP,
  );
  // Skeleton (root and both hubs) plus one step of the root.
  assert.ok(view.nodeIds.length <= MAP_FULL_NODE_LIMIT + MAP_NEIGHBOR_STEP);
  assert.ok(view.relations.length < synthetic.length);
});

test("unidentified references rank after identified ones of equal priority", () => {
  const top = (n: number) =>
    drawnIncident(
      citationMapView(synthetic, syntheticSearch, "", {
        all: false,
        revealed: { R: n },
      }),
      "R",
    );
  // H1, H2, L05, L01-L04 are identified comparison targets; the unidentified
  // comparison reference r90 is next, before any related-work leaf.
  assert.deepEqual(top(7).sort(), [
    "H1",
    "H2",
    "L01",
    "L02",
    "L03",
    "L04",
    "L05",
  ]);
  const eight = top(8);
  assert.ok(eight.includes("unresolved:R->?r90"));
  assert.ok(!eight.includes("unresolved:R->?r91"));
  assert.ok(!eight.some((id) => /^L(0[6-9]|1|20)/.test(id)));
});

test("the skeleton stays within the node cap", () => {
  const generations = [
    { depth: 0, paper_ids: ["R"], expanded_ids: ["R"] },
    {
      depth: 1,
      paper_ids: ["H1", "H2", ...leaves.map((l) => l.id)],
      expanded_ids: ["H1", "H2"],
    },
  ];
  const search = { ...syntheticSearch, generations };
  for (const cap of [2, 3, 8]) {
    const view = citationMapView(synthetic, search, "", INITIAL_MAP_SCOPE, {
      fullNodes: cap,
      step: 0,
    });
    assertConsistent(view, synthetic, "R");
    assert.ok(view.nodeIds.length <= cap, `cap ${cap}`);
    assert.ok(view.relations.length > 0);
  }
});

test("selecting a hidden paper draws it, its neighbours and a path from the root", () => {
  const initial = citationMapView(
    synthetic,
    syntheticSearch,
    "",
    INITIAL_MAP_SCOPE,
  );
  assert.ok(!initial.nodeIds.includes("L12"));
  const view = citationMapView(
    synthetic,
    syntheticSearch,
    "L12",
    INITIAL_MAP_SCOPE,
  );
  assertConsistent(view, synthetic, "R");
  assert.ok(view.nodeIds.includes("L12"));
  // Shortest path R -> L12 is the direct citation.
  assert.deepEqual(view.path, ["R->L12"]);
  assert.deepEqual(drawnIncident(view, "L12").sort(), ["H1", "R"]);
  // Everything drawn before is still drawn.
  for (const rel of initial.relations)
    assert.ok(view.relations.some((r) => r.id === rel.id));
  // A two-step path is a chain from the root.
  const viaHub = synthetic.filter((r) => r.id !== "R->L12");
  const chain = citationMapView(
    viaHub,
    syntheticSearch,
    "L12",
    INITIAL_MAP_SCOPE,
  );
  assert.deepEqual(chain.path, ["R->H1", "H1->L12"]);
});

test("a selection outside the role filter is not drawn", () => {
  const view = citationMapView(
    synthetic,
    syntheticSearch,
    "elsewhere",
    INITIAL_MAP_SCOPE,
  );
  assert.ok(!view.nodeIds.includes("elsewhere"));
  assert.deepEqual(view.path, []);
  assert.deepEqual(
    view,
    citationMapView(synthetic, syntheticSearch, "", INITIAL_MAP_SCOPE),
  );
});

test("show all draws every relation; revealing step by step reaches all of them", () => {
  const all = citationMapView(synthetic, syntheticSearch, "", {
    all: true,
    revealed: {},
  });
  assertConsistent(all, synthetic, "R");
  assert.equal(all.full, true);
  assert.deepEqual(all.relations, synthetic);
  assert.deepEqual(citationMapStatus(all, { all: true, revealed: {} }), {
    state: "all",
    label: "全関係を表示中",
    offerAll: false,
    offerReset: true,
  });
  // Step by step, the bar reports every relation once the last one is drawn
  // (checked inside revealEverything at each step).
  const { view, scope, steps } = revealEverything(synthetic, syntheticSearch);
  assert.equal(view.relations.length, synthetic.length);
  assert.ok(steps > 1);
  assert.equal(citationMapStatus(view, scope).state, "all");
  assert.equal(citationMapStatus(view, scope).offerAll, false);
});

test("revealMore draws exactly one more step of the node's own relations", () => {
  const view = citationMapView(
    synthetic,
    syntheticSearch,
    "",
    INITIAL_MAP_SCOPE,
  );
  const scope = revealMore(
    synthetic,
    syntheticSearch,
    "",
    INITIAL_MAP_SCOPE,
    "R",
  );
  const next = citationMapView(synthetic, syntheticSearch, "", scope);
  assert.equal(next.hidden.R, view.hidden.R - MAP_NEIGHBOR_STEP);
  // Only the root's relations were added.
  assert.equal(
    next.relations.length,
    view.relations.length + MAP_NEIGHBOR_STEP,
  );
  // The skeleton may hold a low-priority relation already; the step still adds
  // exactly `step` new ones of the node.
  const skeleton = {
    ...syntheticSearch,
    generations: [
      ...syntheticSearch.generations,
      { depth: 2, paper_ids: ["L20"], expanded_ids: [] },
    ],
  };
  const withLeaf = citationMapView(synthetic, skeleton, "", INITIAL_MAP_SCOPE);
  assert.ok(drawnIncident(withLeaf, "R").includes("L20"));
  for (const step of [1, 2, 6]) {
    const more = citationMapView(
      synthetic,
      skeleton,
      "",
      revealMore(synthetic, skeleton, "", INITIAL_MAP_SCOPE, "R", step),
    );
    assert.equal(more.hidden.R, withLeaf.hidden.R - step, `step ${step}`);
  }
  // Fewer hidden than a step: all of them.
  const l05 = citationMapView(
    synthetic,
    syntheticSearch,
    "",
    INITIAL_MAP_SCOPE,
  );
  assert.equal(l05.hidden.L05, 1);
  const done = citationMapView(
    synthetic,
    syntheticSearch,
    "",
    revealMore(synthetic, syntheticSearch, "", INITIAL_MAP_SCOPE, "L05"),
  );
  assert.equal(done.hidden.L05, 0);
  assert.throws(() =>
    revealMore(synthetic, syntheticSearch, "", INITIAL_MAP_SCOPE, "L19"),
  );
  assert.deepEqual(INITIAL_MAP_SCOPE, { all: false, revealed: {} });
});

test("map views do not mutate their inputs", () => {
  const snapshot = JSON.stringify(synthetic);
  const search = JSON.stringify(syntheticSearch);
  const scope: CitationMapScope = { all: false, revealed: { H1: 3 } };
  citationMapView(synthetic, syntheticSearch, "L18", scope);
  revealMore(synthetic, syntheticSearch, "L18", scope, "H2");
  assert.equal(JSON.stringify(synthetic), snapshot);
  assert.equal(JSON.stringify(syntheticSearch), search);
  assert.deepEqual(scope, { all: false, revealed: { H1: 3 } });
});

test("real searches: large filters start smaller and every relation stays reachable", () => {
  assert.ok(real.searches.length > 0);
  for (const search of real.searches) {
    const rows = searchReferences(real, search);
    for (const role of roleFilters) {
      const relations = citationRelations(rows, role);
      const view = citationMapView(relations, search, "", INITIAL_MAP_SCOPE);
      assertConsistent(view, relations, search.root_id);
      assert.equal(view.large, view.total.nodes > MAP_FULL_NODE_LIMIT);
      if (!view.large) continue;
      assert.ok(view.nodeIds.length <= MAP_FULL_NODE_LIMIT + MAP_NEIGHBOR_STEP);
      assert.ok(view.relations.length < relations.length);
      const all = citationMapView(relations, search, "", {
        all: true,
        revealed: {},
      });
      assert.deepEqual(all.relations, relations);
      assert.equal(
        revealEverything(relations, search).view.relations.length,
        relations.length,
      );
    }
  }
});

test("role relation counts match the relations drawn for each filter", () => {
  for (const library of [fixture, real])
    for (const search of library.searches) {
      const rows = searchReferences(library, search);
      assert.deepEqual(
        roleRelationCounts(rows),
        roleFilters.map((role) => ({
          role,
          relations: citationRelations(rows, role).length,
        })),
      );
    }
});

test("issue rows and groups partition the recorded issues exactly once", () => {
  for (const library of [fixture, real])
    for (const search of library.searches) {
      const rows = citationIssueRows(library, search);
      const keys = search.issues.map((i) => `${i.paper_id}/${i.ref_id}`);
      assert.deepEqual(
        rows.map((r) => r.key),
        keys,
      );
      for (const by of ["source", "kind"] as const) {
        const groups = groupCitationIssues(rows, search, by);
        assert.deepEqual(
          groups.flatMap((g) => g.rows.map((r) => r.key)).sort(),
          [...keys].sort(),
          `${search.id} by ${by}`,
        );
        assert.equal(new Set(groups.map((g) => g.id)).size, groups.length);
        for (const g of groups) {
          assert.ok(g.rows.length > 0);
          assert.equal(
            g.breakdown.reduce((n, [, c]) => n + c, 0),
            g.rows.length,
          );
          for (const row of g.rows)
            assert.equal(by === "source" ? row.source.id : row.kind, g.id);
        }
        if (by === "kind")
          for (let i = 1; i < groups.length; i++)
            assert.ok(groups[i - 1].rows.length >= groups[i].rows.length);
      }
    }
});

test("issue rows carry the reference states of the fixture", () => {
  const search = fixture.searches.find(
    (s) => s.id === "search-fixture-mixed-depth2",
  )!;
  const rows = citationIssueRows(fixture, search);
  assert.deepEqual(
    rows.map((r) => [r.source.id, r.reference?.ref_id ?? null, r.problems]),
    [
      [
        "cite-78f78b45b14c940f",
        "ref-4",
        [IDENTIFICATION_LABELS.unresolved, DECISION_LABELS.unclassifiable],
      ],
      ["cite-78f78b45b14c940f", "ref-5", [DECISION_LABELS.unclassifiable]],
      ["cite-9278de4b09038c2d", null, [TEXT_LABELS.failed]],
    ],
  );
  // Source groups follow the expansion order; kinds are distinct here.
  const bySource = groupCitationIssues(rows, search, "source");
  assert.deepEqual(
    bySource.map((g) => [g.id, g.rows.length]),
    [
      ["cite-78f78b45b14c940f", 2],
      ["cite-9278de4b09038c2d", 1],
    ],
  );
  assert.equal(groupCitationIssues(rows, search, "kind").length, 3);
});

test("inconsistent issues fail loudly", () => {
  const search = fixture.searches.find(
    (s) => s.id === "search-fixture-mixed-depth2",
  )!;
  const root = search.issues[0].paper_id;
  for (const issues of [
    [{ paper_id: "cite-missing", ref_id: "ref-1" }],
    [{ paper_id: root, ref_id: "ref-missing" }],
    [{ paper_id: root, ref_id: null }],
  ])
    assert.throws(() => citationIssueRows(fixture, { ...search, issues }));
  const resolved = fixture.papers
    .find((p) => p.id === root)!
    .references.find(
      (r) =>
        r.identification_status === "resolved" &&
        r.decision_status === "classified",
    )!;
  assert.throws(() =>
    citationIssueRows(fixture, {
      ...search,
      issues: [{ paper_id: root, ref_id: resolved.ref_id }],
    }),
  );
});
