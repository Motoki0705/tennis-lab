---
id: run-i3353-match-sequence
type: run
task: tennis_scene
sequence: 183
recorded_at: '2026-12-03'
title: 明治 V6 の試合全体の系列推定方式の比較
issue: 3353
provider: codex
date: '2026-12-03'
status: done
summary_impact: updated
config:
  dataset: meiji_4cam/multiview-v6
  condition: detailed_annotations
  competition_rules: jsta-2021.v1
  boundaries: observed
  opening: unknown
  identity: match_default
  split_clips: {train: 47, val: 11, test: 11}
  player_weight: 0.5
  repair_weight: 2.0
  device: cpu
metrics:
  c15:
    score_after: {included: 11, unique_correct: 1, wrong: 0, reference: 69}
    winner_end: {correct: 36, decided: 36, reference: 69}
    stop: clip_011
  connected_dp:
    score_after: {included: 69, unique_correct: 5, wrong: 0, reference: 69}
    winner_end: {correct: 46, decided: 46, reference: 69}
    game_end: {matched: 8, predicted: 8, reference: 9}
    median_ratio_to_rules_only: 0.007017543859649123
    complete_truth_path: true
    stops: 0
    peak_rss_kib: 1520472
    wall_seconds: 27.420370370993624
  val_new_correct_winner_ends: 1
  val_median_ratio_to_rules_only: 0.00808080808080808
  test_new_correct_winner_ends: 1
  test_evaluations: 2
  adoption: declined
  human_decision: adopted_as_exception
  human_decision_based_on: initial_evaluation
artifacts:
  run_dir: knowledge/runs/run-i3353-match-sequence
  report: knowledge/runs/run-i3353-match-sequence/README.md
  metrics: knowledge/runs/run-i3353-match-sequence/review/metrics.json
  by_clip: knowledge/runs/run-i3353-match-sequence/review/points.csv
repro:
  commit: 78d885b9c7b4e7dddd285b1484d1919fca21004d
  command: bash knowledge/runs/run-i3353-match-sequence/repro.sh final outputs/match-sequence/final-review-repro outputs/match-sequence/input
parents:
- run-meiji-v6-annotated-sequence
- run-meiji-v6-player-observations
relations: []
papers: []
tags:
- meiji_4cam
- multiview_v6
- analytics
- score
---

## 考察 / Findings

正式レビュー後に開発評価と設定の固定をやり直し、2回目の test を採点した。修正後の全試合 DP は C15 が `clip_011` で停止した後もスコア候補をつなぎ、全69点の正しい得点遷移を同じ経路に残した。得点後の確定正解は1件から5件、勝者エンドの確定正解は36件から46件に増え、誤確定は0件だった。val の新規確定は1件で、事前基準2件に届かず採用見送りとなった。2回目の固定 test は11点中の包含を1点から11点に改善し、局所勝者1件を回復した。2026-12-03 の例外採用は初回の全体結果と val の小標本に基づく人間の判断。適用範囲は公開クリップ列の連続性を前提とする明治の同一試合。 [新旧比較・採否・再現手順](../../runs/run-i3353-match-sequence/README.md)
