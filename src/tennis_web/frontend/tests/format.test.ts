import assert from "node:assert/strict";
import test from "node:test";

import { apiMetricId, metricPresentation } from "../src/lib/contract/statistics-copy";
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

test("a shot's result is the one the sections count, and an unknown one is never called in", () => {
  const landing = { x: 0, y: 5, source: "observed" as const, call: "unknown" as const, practicalCall: "in" as const, practicalSources: [] };
  const words = (counted: CountedResult | null, shot: Parameters<typeof shotResultLabel>[1]) => shotResultLabel(counted, shot);
  assert.equal(words(null, { netFault: false, landing }), "結果不明");
  assert.equal(words("legal", { netFault: false, landing }), "イン");
  assert.equal(words("legal", { netFault: null, landing: null }), "成功", "a ball taken in the air never landed");
  assert.equal(words("out_long", { netFault: false, landing }), "バックアウト");
  assert.equal(words("net_error", { netFault: true, landing: null }), "ネット");
  assert.equal(words("in", { netFault: false, landing: null }), "イン");
  assert.deepEqual([words("fault", { netFault: false, landing }), words("fault", { netFault: true, landing: null })], ["フォルト", "ネット"]);
});
