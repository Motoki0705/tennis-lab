import assert from "node:assert/strict";
import test from "node:test";

import { metricPresentation, reasonLabels } from "../src/lib/contract/statistics-copy";
import copy from "../src/lib/contract/statistics-ja.json";
import { shotResultLabel } from "../src/lib/format";

test("metric copy distinguishes count from rate and supports scoped API IDs", () => {
  assert.equal(metricPresentation("serve.ace_count").label, "サービスエース数");
  assert.equal(metricPresentation("serve.ace_rate").label, "サービスエース率");
  assert.deepEqual(metricPresentation("serve.ace_rate:match"), metricPresentation("serve.ace_rate"));
  assert.deepEqual(metricPresentation("points_won_rate"), metricPresentation("point.win_rate"));
  assert.equal(metricPresentation("future.metric").label, "未登録の指標");
});

test("combined holds and exclusions show distinct Japanese reasons without leaking unknown codes", () => {
  assert.deepEqual(reasonLabels("error_assessment_undetermined, point_won, error_assessment_undetermined"), [
    "相手に追い込まれたミスか判定できなかった",
    "得点したポイントは対象外",
  ]);
  assert.deepEqual(reasonLabels("unrecognized_reason, constructor, ,"), ["理由の詳細を表示できません。"]);
  assert.deepEqual(reasonLabels(""), ["理由の詳細を表示できません。"]);
});

test("estimate rules and tables have Japanese explanations, including reviewed endings and positioning", () => {
  for (const [code, label] of Object.entries({ ...copy.estimateRules, ...copy.estimateTables })) {
    assert.match(label, /[ぁ-んァ-ン一-龯]/, code);
  }
  assert.match(copy.estimateRules.sequence_cause_agrees_with_review, /人の確認結果と一致/);
  assert.match(copy.estimateRules.last_adopted_in_point_event, /終了時点/);
  assert.match(copy.estimateRules.zone_from_valid_window_frames, /前後の有効な選手位置/);
  assert.match(copy.estimateRules.nearest_complete_pair_interval_in_clip, /4人のペア/);
});

test("an unknown landing call is never labelled as in", () => {
  const base = { x: 0, y: 5, source: "estimated" as const, practicalCall: "in" as const, practicalSources: [] };
  assert.equal(shotResultLabel({ netFault: false, landing: { ...base, call: "unknown" } }).text, "判定不明");
  assert.equal(shotResultLabel({ netFault: false, landing: { ...base, call: "in" } }).text, "イン");
  assert.deepEqual(shotResultLabel({ netFault: false, landing: { ...base, call: "out" } }), { text: "アウト", error: true });
  assert.equal(shotResultLabel({ netFault: false, landing: null }).text, "着地不明");
  assert.deepEqual(shotResultLabel({ netFault: true, landing: null }), { text: "ネット", error: true });
});
