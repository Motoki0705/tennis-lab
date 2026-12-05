import assert from "node:assert/strict";
import test from "node:test";

import { assertRuntimeMatchesBuild, parseDataSourceKind } from "../src/lib/data/source-kind";

test("only demo and api are accepted as data sources", () => {
  assert.equal(parseDataSourceKind("demo"), "demo");
  assert.equal(parseDataSourceKind("api"), "api");
  for (const bad of [undefined, "", "Demo", "mock", " demo"]) {
    assert.throws(() => parseDataSourceKind(bad), /TENNIS_WEB_DATA_SOURCE/);
  }
});

test("the server source must equal the build source", () => {
  assert.equal(assertRuntimeMatchesBuild("demo", "demo"), "demo");
  assert.throws(() => assertRuntimeMatchesBuild("api", "demo"), /build used "demo"/);
  assert.throws(() => assertRuntimeMatchesBuild("demo", ""), /unset value/);
  assert.throws(() => assertRuntimeMatchesBuild(undefined, "demo"), /got unset/);
});
