---
id: run-i2939-meiji-analytics-comparison
type: run
task: tennis_scene
sequence: 135
recorded_at: '2026-11-30'
title: Meiji v5 の3モードと入力置き換えによる統計比較
issue: 2939
provider: codex
date: '2026-11-30'
status: done
summary_impact: none
config:
  release: meiji_4cam/multiview-v5
  manifest_sha256: 50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7
  splits: {train: 47, val: 11, test: 11}
  boundaries: [oracle_clip, observed]
  auto_score_estimator: analytics.auto_score.v4
  terminal_gt_min_confidence: high
  statistics_version: analytics_statistics.v10
metrics:
  metric_definitions: 31
  clips: 69
  common_cells: 1318
  gt_hybrid_only_cells: 40
  auto_only_cells: 80
  test_shot_f1: 0.831858407079646
  test_hitter_gt_events_correct: 49
  test_hitter_rule_events_correct: 45
  test_winner_team_correct: 2
  test_post_score_singleton_correct: 4
  test_post_score_contains_reference: 11
  observed_post_score_contains_reference: 4
  observed_post_score_singleton_correct: 1
  observed_interrupted_points: 64
  substitutions_gt_to_auto: 5
  substitutions_auto_to_gt: 5
  release_root_replay_byte_equal: true
repro:
  commit: d2e01cb1036484319c0a4f8775c8134cac5c3bb1
  command: bash "$record_dir/repro.sh"
artifacts:
  run_dir: knowledge/runs/run-i2939-meiji-analytics-comparison
  readme: knowledge/runs/run-i2939-meiji-analytics-comparison/README.md
  metrics: knowledge/runs/run-i2939-meiji-analytics-comparison/metrics.json
parents:
- run-i2934-meiji-v5-outcome-gt-line-calls
- run-i2935-v5-analytics-modes
- run-i2937-auto-point-rule-stream
- run-i2938-auto-score-ledger
tags: [meiji_4cam, multiview_v5, analytics, point_outcome]
---

## 考察

固定 v5 の69クリップで GT・Hybrid・Auto の31指標を集計した。共通1,318セルのうちAutoの56件は参考推定、72件は上下限、1,190件は算出不可だった。GT・Hybrid固有40セルとAuto固有80セルは打点高のbinの違いによる。Aの得点率は確認済みの32/69に対し、Autoは独立分母0で `[0, 1]`。固定testで打球47/51、打者45/51、勝者2/11が一致した。oracle の候補スコアは正解を11/11点で含み、単一候補の正解は4/11点だった。observed では `clip_004` で停止し64点が中断した。得点後の候補は4/69点で正解を含んだ。

入力を順に交換すると、イベントとポイント結果のステップで最も多くのセルが変わった。Autoのイベントを注釈に戻して状態機械を再実行すると、解決済み勝者チームは29点から36点に増えた。スコアだけを P0 に替えると確認済み勝者から69点の前後スコアを一意に再計算できた。候補方式の機会は結果依存のため、勝率セルは独立分母を持たない。

固定試合での比較は、研究サマリーの「3Dイベントと採点」と「V4打者・V5帰属」の判断を維持する。分割していない映像と v6 の実測は後続段階に残る。 [比較表・入力・再現](../../runs/run-i2939-meiji-analytics-comparison/README.md)
