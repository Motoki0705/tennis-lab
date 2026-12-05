import assert from "node:assert/strict";
import test from "node:test";

import { assertAuthModeMatchesBuild, assertRuntimeMatchesBuild, parseAuthMode, parseDataSourceKind } from "../src/lib/data/source-kind";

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

test("anonymous access requires an explicit demo build and runtime setting", () => {
  assert.equal(parseAuthMode("open-demo", "demo"), "open-demo");
  assert.equal(parseAuthMode("required", "demo"), "required");
  assert.equal(parseAuthMode("required", "api"), "required");
  assert.throws(() => parseAuthMode("open-demo", "api"), /TENNIS_WEB_AUTH_MODE/);
  assert.throws(() => parseAuthMode(undefined, "demo"), /TENNIS_WEB_AUTH_MODE/);
  assert.throws(() => assertAuthModeMatchesBuild("required", "open-demo", "demo"), /build used "open-demo"/);
});
