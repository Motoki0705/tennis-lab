---
id: run-i2938-auto-score-ledger
type: run
task: tennis_scene
sequence: 126
recorded_at: '2026-11-30'
title: Meiji v5 の C3 保存ポイント列から Auto スコアを復元
issue: 2938
provider: codex
date: '2026-11-30'
status: done
summary_impact: none
config:
  dataset: meiji_4cam
  video: video_000
  manifest_sha256: 50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7
  split_counts: {train: 47, val: 11, test: 11}
  oracle_clip_boundaries: true
  score_policy: P0
  score_observation_policy: service
  max_states_per_point: 1024
  device: cpu
metrics:
  single_chain_before: {exact: 1, reference: 69}
  single_chain_after: {exact: 1, reference: 69}
  single_chain_stops: 1
  single_chain_held_after_stop: 67
  candidates_before: {exact_singleton: 27, truth_in_candidates: 69, reference: 69}
  candidates_after: {exact_singleton: 26, truth_in_candidates: 69, reference: 69}
  candidate_games_before: {singleton: 56, correct_singletons: 56, reference: 69}
  candidate_games_after: {singleton: 55, correct_singletons: 55, reference: 69}
  candidate_stops: 0
  score_rate_cells: {exact: 0, reference: 0, bounds: 18, unavailable: 6}
  c3_reviewed_statistics: {exact: 0, reference: 56, bounds: 54, unavailable: 1576}
  c4_statistics: {exact: 0, reference: 56, bounds: 72, unavailable: 1558}
  shared_cells: 1686
artifacts:
  run_dir: knowledge/runs/run-i2938-auto-score-ledger
  report: knowledge/runs/run-i2938-auto-score-ledger/README.md
  metrics: knowledge/runs/run-i2938-auto-score-ledger/score-candidates.json
  single_chain_metrics: knowledge/runs/run-i2938-auto-score-ledger/metrics.json
repro:
  commit: fc952d77ac672e3f9c6b487a7e4b1c9edf71371c
  branch: codex/parent-2748-issue-2938-primary
  command: 'OWNER="$owner" LINKS="$links" C3_AUTO_REPORT="$c3_report" OUT="$out" bash "$RUN_DIR/repro-candidates.sh"'
parents:
  - run-i2935-v5-analytics-modes
  - run-i2937-auto-point-rule-stream
relations: []
papers: []
tags: [meiji_4cam, analytics, score]
---

## 考察 / Findings

最初の未確定勝者で止まる方式では前後カウントとも1/69が一致した。候補を持ち越し、S3 で一意なサーブチームと照合すると、全69点で真のカウントを候補に保持した。得点後が1通りだった26点と、得点後のゲーム数が1通りだった55点はすべて一致した。test 観測を伏せた train/val では、エンドの観測を足しても包含率や候補数に差がなかった。 [入力、split 別結果と比較](../../runs/run-i2938-auto-score-ledger/README.md)

C3 正式レビュー後の集計と比べ、結果依存の機会を独立分母から外し、ゲーム・スコア系の18セルを算出不可から `[0, 1]` に更新した。今回の実測は oracle 分割された1試合で、識別やイベント推定の採用構成に関する判断を維持する。誤った観測による候補消失の頻度は未計測。
