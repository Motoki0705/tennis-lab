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
  release_ball_3d: triangulated_annotated_2d
  match_format: doubles
  boundaries: [oracle_clip, observed]
  auto_score_estimator: analytics.auto_score.v4
  terminal_gt_min_confidence: high
  statistics_version: analytics_statistics.v10
  unsegmented_pilot:
    interval_sec: [150, 450]
    reference_splits: {train: 10, val: 1, test: 1}
    evidence_commit: 0a54edc99d8217956fe4f798e89474a60f1b6c41
metrics:
  metric_definitions: 31
  clips: 69
  common_cells: 1318
  gt_hybrid_only_cells: 40
  auto_only_cells: 80
  test_shot_f1: 0.831858407079646
  test_hitter_gt_events_correct: 49
  test_hitter_rule_events_correct: 45
  test_hitter_substitution_matched_shots: 47
  outcome_gt_cells: 716
  outcome_gt_cell_case_routes: 6536
  outcome_gt_cell_case_routes_with_draft_ids: 2049
  test_winner_team_correct: 2
  test_post_score_singleton_correct: 4
  test_post_score_contains_reference: 11
  observed_post_score_contains_reference: 4
  observed_post_score_singleton_correct: 1
  observed_interrupted_points: 64
  observed_points_matched_by_frame: 69
  substitutions_gt_to_auto: 5
  substitutions_auto_to_gt: 5
  release_root_replay_byte_equal: true
  pilot_reference_points: 12
  pilot_detector_ball_valid_frames: 4445
  pilot_detector_frames: 13862
  pilot_detector_matched_points: 8
  pilot_detector_winner_team_correct: 0
  pilot_swapped_ball_matched_points: 12
  pilot_swapped_ball_winner_team_correct: 8
repro:
  commit: 933ffe19f7c7a6e334e295c796959c95b40d9428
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
- run-i2961-unsegmented-auto-pilot
- run-i2961-window-auto-input-diagnosis
tags: [meiji_4cam, multiview_v5, analytics, point_outcome]
---

## 考察

固定 v5 の69クリップで GT・Hybrid・Auto の31指標を集計した。ここでの Auto は注釈2Dを三角測量したボール3Dから V3 rule stream を作り、状態機械と `auto_link` を使った。共通1,318セルのうちAutoの56件は参考推定、72件は上下限、1,190件は算出不可だった。GT・Hybrid固有40セルとAuto固有80セルは打点高のbinの違いによる。Aの得点率は確認済みの32/69に対し、Autoは独立分母0で `[0, 1]`。固定testで打球47/51、打者45/51、勝者2/11が一致した。oracle の候補スコアは正解を11/11点で含み、単一候補の正解は4/11点だった。observed では `clip_004` で停止し64点が中断した。得点後の候補は4/69点で正解を含んだ。

入力を順に交換すると、イベントとポイント結果のステップで最も多くのセルが変わった。Autoのイベントを注釈に戻して状態機械を再実行すると、解決済み勝者チームは29点から36点に増えた。スコアだけを P0 に替えると確認済み勝者から69点の前後スコアを一意に再計算できた。候補方式の機会は結果依存のため、勝率セルは独立分母を持たない。

固定 test で打者だけを交換できた共通打球は47本。GT基準で視覚からルールへ交換すると `player_04` の打球数は8→7、Auto基準でルールから視覚へ戻すと8→10だった。両方向でペアの打球数は変わらなかった。セルごとの採用出典と下書き単位IDを、確定経路ごとに保存した。 [打者の交換と出典](../../runs/run-i2939-meiji-analytics-comparison/README.md)

分割していない映像の150〜450秒では、ラベルなしの検出窓でボール3Dが4,445/13,862フレーム有効だった。対応した点は8/12、開始サーブ・終了原因・得点チームの正解は0件。同じ窓のボールに v5 の座標とmaskを移すと、順に12/12、12/12、7/10、8/12だった。両条件のフレーム時刻差は最大8.010 msで、交換は既知のクリップ範囲で軌道を区切る効果を含む。 [試験区間の評価](../../runs/run-i2961-unsegmented-auto-pilot/README.md) · [ボール交換の記録](../../runs/run-i2961-window-auto-input-diagnosis/README.md)

固定 v5 と試験区間の評価は、研究サマリーの「3Dイベントと採点」と「V4打者・V5帰属」の判断を維持する。全長評価は #2992、v6 の比較は #2882 の公開後に扱う。 [比較表・入力・再現](../../runs/run-i2939-meiji-analytics-comparison/README.md)
