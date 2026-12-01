---
id: run-i2753-point-outcome-score-eval
type: run
task: tennis_scene
sequence: 118
recorded_at: '2026-11-29'
title: 明治4カメラV4のポイント終了推定と採点連鎖を評価
issue: 2753
provider: codex
date: '2026-11-29'
status: done
summary_impact: updated
config:
  benchmark: meiji_4cam/multiview-v4
  estimator: point-outcome-v2/s4_geometry.v2
  revised_estimator: point-outcome-v3/s4_geometry.v2
  terminal_gt_sha256: 6e95776e4fb5aefbc3faa105898d2a65d32497842e59e87beb099c15d8abca02
metrics:
  total_points: 69
  test_points: 11
  test_oracle_v4_winner_decided: 10
  test_auto_events_winner_decided: 2
  test_oracle_v4_cause_macro_f1: 0.8333333333333333
  test_auto_events_cause_macro_f1: 0.125
  oracle_v4_winner_false_decisions: 0
  auto_events_winner_false_decisions: 0
  a_p0_exact_after_points: 69
  b_oracle_v4_p2_exact_after_points: 49
  b_auto_events_p2_exact_after_points: 34
  v3_test_oracle_v4_winner_decided: 6
  v3_test_auto_events_winner_decided: 2
  v3_oracle_v4_cause_false_decisions: 0
  v3_auto_events_cause_false_decisions: 1
  v3_b_oracle_v4_p2_exact_after_points: 40
  v3_b_auto_events_p2_exact_after_points: 32
repro:
  commit: cbecbdb13657d136b1ab2e87ba4c1129b31281c3
  command: >-
    .venv/bin/python -m src.tennis_scene.analytics.point_outcome evaluate
    --benchmark data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v4
    --projects data/tennis_multiview/processed/meiji_4cam/projects.json
    --scope full --mode both
    --terminal-gt data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v1.json
    --rows-csv outputs/point-outcome/final-v2/full.csv > outputs/point-outcome/final-v2/full.json
artifacts:
  run_dir: knowledge/runs/run-i2753-point-outcome-score-eval
  metrics: knowledge/runs/run-i2753-point-outcome-score-eval/metrics.md
  errors: knowledge/runs/run-i2753-point-outcome-score-eval/errors.md
  input_hashes: knowledge/runs/run-i2753-point-outcome-score-eval/input-hashes.csv
  reviewed_v3: knowledge/runs/run-i2753-point-outcome-score-eval/v3
parents:
- run-i2753-terminal-cause-gt
---

固定testで、勝者側を判定できたのはoracle_v4 10/11点、自動イベント2/11点。判定した勝者は両方ともすべて正解だった。手動勝者の採点は全69点で一致した。推定勝者では初期アンカーだけだと1点反映した後に停止し、停止直後に手動アンカーを使うとoracle_v4 49点、自動イベント34点まで得点後が一致した。

3Dイベント比較の判断に、ポイント単位のcoverageと採点連鎖の基準を追加した。評価は1試合で、原因GTの69点中68点はAI由来。VLM・学習モデル・音声は比較していない。 [実行条件・分析・全指標](../../runs/run-i2753-point-outcome-score-eval/README.md)

正式レビュー後の規則v3（固定HEAD `01adc6b235d74eda47f7242a6bd5d948dcd75fb3`）では、testの判定がoracle_v4 6/11、自動2/11。全体の原因誤確定は1→0件、2→1件に減少し、勝者coverageも低下した。v2のtestは初見、v3はその結果が判明した後の再評価である。 [v3の固定条件とv2比較](../../runs/run-i2753-point-outcome-score-eval/README.md#正式レビュー後の規則v3)
