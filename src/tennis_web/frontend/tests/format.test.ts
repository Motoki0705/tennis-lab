import assert from "node:assert/strict";
import test from "node:test";

import { apiMetricId, metricPresentation, reasonLabel } from "../src/lib/contract/statistics-copy";
import copy from "../src/lib/contract/statistics-ja.json";
import { pointCall, shotResultLabel } from "../src/lib/format";

test("metric copy distinguishes count from rate and supports scoped API IDs", () => {
  assert.equal(metricPresentation("serve.ace_count").label, "サービスエース数");
  assert.equal(metricPresentation("serve.ace_rate").label, "サービスエース率");
  assert.deepEqual(metricPresentation("serve.ace_rate:match"), metricPresentation("serve.ace_rate"));
  assert.deepEqual(metricPresentation("points_won_rate"), metricPresentation("point.win_rate"));
  assert.equal(metricPresentation("future.metric").label, "未登録の指標");
});

test("unknown reason codes are never shown as they are", () => {
  assert.equal(reasonLabel("point_won"), "得点したポイントは対象外");
  assert.equal(reasonLabel("unrecognized_reason"), "理由の詳細を表示できません。");
});

test("a demo metric reads the API metric it stands for", () => {
  assert.equal(apiMetricId("first_serve_in_rate"), "serve.first_in_rate");
  assert.equal(apiMetricId("serve.first_in_rate"), "serve.first_in_rate");
});

test("estimate rules and tables have Japanese explanations, including reviewed endings and positioning", () => {
  for (const [code, label] of Object.entries({ ...copy.estimateRules, ...copy.estimateTables })) {
    assert.match(label, /[ぁ-んァ-ン一-龯]/, code);
  }
  assert.match(copy.estimateRules.sequence_cause_agrees_with_review, /人の確認結果と一致/);
  assert.match(copy.estimateRules.last_adopted_in_point_event, /終了時点/);
  // A single valid frame on one side of the event can supply the zone.
  const window = copy.estimateRules.zone_from_valid_window_frames;
  assert.match(window, /誤差範囲内.*エリアが一つ.*1コマ/);
  assert.doesNotMatch(window, /前後/);
  // The label can be an AI draft and a net stop has no landing call.
  const terminal = copy.estimateRules.terminal_result_matches_sequence_cause;
  assert.match(terminal, /ネット停止.*終了ラベル.*試合系列の終了原因/);
  assert.doesNotMatch(terminal, /着地判定と|確認記録|人の確認/);
  assert.match(copy.reasons.terminal_gt_source_not_selected, /終了ラベルの出所/);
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

test("deuce and advantage start at 3-3 in a regular game and at 6-6 in the final game", () => {
  const call = (A: number, B: number, finalGame: boolean | undefined, server: "A" | "B" | null = "A") =>
    pointCall({ games: { A: 0, B: 0 }, points: { A, B } }, server, finalGame);
  assert.deepEqual([call(0, 0, false), call(2, 3, false), call(3, 3, false)], ["0-0", "2-3", "デュース"]);
  assert.deepEqual([call(4, 3, false), call(3, 4, false), call(3, 4, false, null)],
    ["アドバンテージサーバー", "アドバンテージレシーバー", "アドバンテージB"]);
  // The final game of a real match: these were called デュース and アドバンテージ.
  assert.deepEqual([[3, 3], [3, 4], [3, 6], [4, 6], [5, 6]].map(([a, b]) => call(a, b, true)), ["3-3", "3-4", "3-6", "4-6", "5-6"]);
  assert.deepEqual([call(6, 6, true), call(7, 6, true), call(6, 7, true)], ["デュース", "アドバンテージサーバー", "アドバンテージレシーバー"]);
  assert.equal(call(3, 3, undefined), "3-3");
});
