import assert from "node:assert/strict";
import test from "node:test";
import { EMPTY_FILTERS } from "../src/lib/explorer";
import { inAppLink, parseLocation, serializeLocation } from "../src/lib/url-state";

test("a location survives serialize and parse unchanged", () => {
  const location = parseLocation(
    "?task=plcs&query=accad&paperFilter=paper-2024-gvhmr&order=oldest&view=timeline&node=run-x&page=3",
  );
  assert.deepEqual(location.filters, {
    ...EMPTY_FILTERS,
    task: "plcs",
    query: "accad",
    paper: "paper-2024-gvhmr",
    order: "oldest",
  });
  assert.equal(location.node, "run-x");
  assert.equal(location.page, 2);
  const search = serializeLocation(location);
  assert.equal(search, "?task=plcs&query=accad&paperFilter=paper-2024-gvhmr&order=oldest&view=timeline&node=run-x&page=3");
  assert.deepEqual(parseLocation(search), location);
});

test("the canonical query omits defaults and view-specific state of other views", () => {
  const base = parseLocation("");
  assert.equal(serializeLocation(base), "?view=timeline");
  // The open paper belongs to the Papers view, the page to the experiment list.
  assert.equal(serializeLocation({ ...base, view: "graph", paper: "paper-a", page: 4 }), "?view=graph");
  assert.equal(serializeLocation({ ...base, view: "papers", paper: "paper-a" }), "?view=papers&paper=paper-a");
  assert.equal(serializeLocation({ ...base, citationView: "ranking" }), "?view=timeline&citationView=ranking");
});

test("views fall back to what the query names, and bad pages read as the first", () => {
  assert.equal(parseLocation("?citationSearch=search-a").view, "citations");
  assert.equal(parseLocation("?paper=paper-a").view, "papers");
  assert.equal(parseLocation("?view=nonsense").view, "timeline");
  assert.equal(parseLocation("?view=summary&paper=paper-a").view, "summary");
  for (const page of ["0", "1", "-2", "1.5", "x"]) assert.equal(parseLocation(`?page=${page}`).page, 0);
});

test("only same-origin library links to one node or one paper open in place", () => {
  const origin = "http://127.0.0.1:3000";
  assert.deepEqual(inAppLink("/?node=run-a", origin), { node: "run-a" });
  assert.deepEqual(inAppLink("http://127.0.0.1:3000/?paper=paper-a", origin), { paper: "paper-a" });
  assert.equal(inAppLink("https://github.com/x/?node=run-a", origin), null);
  assert.equal(inAppLink("/api/curves/run-a", origin), null);
  assert.equal(inAppLink("/?node=run-a&paper=paper-a", origin), null);
  assert.equal(inAppLink("/?view=papers", origin), null);
  assert.equal(inAppLink("#sec-1", origin), null);
});
