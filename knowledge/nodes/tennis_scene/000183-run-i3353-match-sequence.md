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
  repair_weight: 1.0
  device: cpu
metrics:
  c15:
    score_after: {included: 11, unique_correct: 1, wrong: 0, reference: 69}
    winner_end: {correct: 36, decided: 36, reference: 69}
    stop: clip_011
  connected_dp:
    score_after: {included: 69, unique_correct: 5, wrong: 0, reference: 69}
    winner_end: {correct: 46, decided: 46, reference: 69}
    complete_truth_path: true
    stops: 0
    peak_rss_kib: 1242432
    wall_seconds: 16.025621234992286
  val_new_correct_winner_ends: 1
  val_median_ratio_to_rules_only: 0.00808080808080808
  test_new_correct_winner_ends: 1
  adoption: declined
  human_decision: adopted_as_exception
artifacts:
  run_dir: knowledge/runs/run-i3353-match-sequence
  report: knowledge/runs/run-i3353-match-sequence/README.md
  metrics: knowledge/runs/run-i3353-match-sequence/metrics.json
  by_clip: knowledge/runs/run-i3353-match-sequence/points.csv
repro:
  commit: a74bd093bae2980abc16b16004182471d16d1ea2
  command: bash knowledge/runs/run-i3353-match-sequence/repro.sh final outputs/match-sequence/final-scored outputs/match-sequence/input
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

全試合 DP は C15 が `clip_011` で停止した後もスコア候補をつなぎ、全69点の正しい得点遷移を同じ経路に残した。得点後の単一解の正解は1件から5件、勝者エンドの正しい確定は36件から46件に増え、誤確定は0件だった。val で後続観測が回復した局所勝者は1件で、事前基準2件に届かず採用見送りとなった。全体の結果と val の小標本を理由に、人間がこの方式を後続工程の本命として例外的に採用した。同じ手法の固定 test は11点中の包含を1点から11点に改善し、局所勝者1件を回復した。適用範囲は公開クリップ列の連続性を前提とする明治の同一試合。 [6条件の評価・採否・再現手順](../../runs/run-i3353-match-sequence/README.md)
