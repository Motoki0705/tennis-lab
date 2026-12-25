import assert from "node:assert/strict";
import test from "node:test";

import { apiMetricId, metricPresentation } from "../src/lib/contract/statistics-copy";
import { landingCall } from "../src/lib/analysis/placement";
import { type CountedResult, shotResultLabel } from "../src/lib/format";

test("metric copy distinguishes count from rate and supports scoped API IDs", () => {
  assert.equal(metricPresentation("serve.ace_count").label, "サービスエース数");
  assert.equal(metricPresentation("serve.ace_rate").label, "サービスエース率");
  assert.deepEqual(metricPresentation("serve.ace_rate:match"), metricPresentation("serve.ace_rate"));
  assert.deepEqual(metricPresentation("points_won_rate"), metricPresentation("point.win_rate"));
  assert.equal(metricPresentation("future.metric").label, "未登録の指標");
});

test("a demo metric reads the API metric it stands for", () => {
  assert.equal(apiMetricId("first_serve_in_rate"), "serve.first_in_rate");
  assert.equal(apiMetricId("serve.first_in_rate"), "serve.first_in_rate");
});

test("a shot's result is the one the sections count, and is never called in where the landing is not", () => {
  const words = (counted: CountedResult | null, shot: Parameters<typeof shotResultLabel>[1]) => shotResultLabel(counted, shot);
  assert.equal(words(null, { netFault: false, call: "in" }), "結果不明");
  assert.equal(words("legal", { netFault: false, call: "in" }), "イン");
  assert.equal(words("legal", { netFault: false, call: "unknown" }), "成功", "it was played on, but nobody can call its landing");
  assert.equal(words("legal", { netFault: null, call: null }), "成功", "a ball taken in the air never landed");
  assert.equal(words("out_long", { netFault: false, call: "out" }), "バックアウト");
  assert.equal(words("net_error", { netFault: true, call: null }), "ネット");
  assert.equal(words("in", { netFault: false, call: "in" }), "イン");
  assert.deepEqual([words("fault", { netFault: false, call: "out" }), words("fault", { netFault: true, call: null })], ["フォルト", "ネット"]);
});

test("a landing is called as the ball is counted: an out is out, and a serve is judged by its box", () => {
  assert.deepEqual((["in", "out", "unknown"] as const).map((call) => landingCall("rally", call, null)), ["in", "out", "unknown"]);
  assert.equal(landingCall("rally", "unknown", "out_long"), "out");
  assert.equal(landingCall("return", "unknown", "legal"), "unknown", "it may have been met in the air");
  // Inside the lines of the court, but not in the box.
  assert.equal(landingCall("serve", "in", "fault"), "out");
  assert.deepEqual([landingCall("serve", "unknown", "in"), landingCall("serve", "out", null), landingCall("serve", "in", "let")], ["in", "unknown", "unknown"]);
});
