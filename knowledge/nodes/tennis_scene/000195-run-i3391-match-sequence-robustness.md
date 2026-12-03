---
id: run-i3391-match-sequence-robustness
type: run
task: tennis_scene
sequence: 195
recorded_at: '2026-12-03'
title: 明治 V6 の全試合 DP の耐性
issue: 3391
provider: codex
date: '2026-12-03'
status: done
summary_impact: none
config:
  dataset: meiji_4cam/multiview-v6
  competition_rules: jsta-2021.v1
  identity: match_default
  opening: unknown
  boundaries: observed
  split_clips: {train: 47, val: 11, test: 11}
  perturbation_axes: 13
  levels: 2
  seeds: [42, 43, 44]
  conditions_per_batch: 85
  device: cpu
metrics:
  stable_pass_levels: {development: 17, test: 17, reference: 26}
  test_unperturbed:
    c15: {winner_end_correct: 7, score_after_included: 1, correct_transition_included: 1, reference: 11}
    connected_dp: {winner_end_correct: 8, score_after_included: 11, correct_transition_included: 11, reference: 11}
  test_strong_winner_flip:
    connected_dp_correct_winner_end_range: [4, 6]
    connected_dp_correct_transition_inclusion_range: [7, 9]
    test_reference: 11
  final_evaluations: 1
  wall_seconds: 5101.373639
  cpu_seconds: 5013.560710
  peak_rss_kib: 1585696
artifacts:
  run_dir: knowledge/runs/run-i3391-match-sequence-robustness
  report: knowledge/runs/run-i3391-match-sequence-robustness/README.md
  development: knowledge/runs/run-i3391-match-sequence-robustness/development.csv
  final: knowledge/runs/run-i3391-match-sequence-robustness/final.csv
  final_facts: knowledge/runs/run-i3391-match-sequence-robustness/facts/final/overall.csv
  final_merge_deltas: knowledge/runs/run-i3391-match-sequence-robustness/facts/final/boundary-merge-vs-gap.csv
  final_receipt: knowledge/runs/run-i3391-match-sequence-robustness/receipts/final.json
  prediction_comparison: knowledge/runs/run-i3391-match-sequence-robustness/receipts/c20-review-predictions.json
repro:
  commit: 1c02e98b15bf02ebdb4d49bc37b54430264aaa74
  command: .venv/bin/python -B knowledge/runs/run-i3391-match-sequence-robustness/run.py batch --scope final --players outputs/i3391-input/match-default.json --output outputs/i3391-final
parents:
- run-i3353-match-sequence
- run-meiji-v6-player-observations
- run-i3033-auto-ball-degradation
relations: []
papers: []
tags:
- meiji_4cam
- multiview_v6
- analytics
- score
---

## 考察 / Findings

明治 V6 の同一試合で、事前基準を3 seed すべてで満たしたのは開発・固定後の test とも26水準中17水準だった。強いクリップ欠測とサーブ試行欠落でも全試合 DP は全69点の正解経路を保持した。サーブ試行欠落では残存サーブの開始時刻、勝者観測の反転では勝者エンド、A/B の反転ではゲーム数・境界に誤確定が出た。保持した候補と各項目の確定は運用時に個別に評価する必要がある。C18 の採用構成と C19 の制約の判断を維持し、故障条件をこの記録に残す。 [既存方式との比較と代表例](../../runs/run-i3391-match-sequence-robustness/README.md)
