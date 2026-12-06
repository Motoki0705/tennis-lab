import assert from "node:assert/strict";
import test from "node:test";

import { shotResultLabel } from "../src/lib/format";

test("an unknown landing call is never labelled as in", () => {
  const base = { x: 0, y: 5, source: "estimated" as const, practicalCall: "in" as const, practicalSources: [] };
  assert.equal(shotResultLabel({ netFault: false, landing: { ...base, call: "unknown" } }).text, "判定不明");
  assert.equal(shotResultLabel({ netFault: false, landing: { ...base, call: "in" } }).text, "イン");
  assert.deepEqual(shotResultLabel({ netFault: false, landing: { ...base, call: "out" } }), { text: "アウト", error: true });
  assert.equal(shotResultLabel({ netFault: false, landing: null }).text, "着地不明");
  assert.deepEqual(shotResultLabel({ netFault: true, landing: null }), { text: "ネット", error: true });
});
