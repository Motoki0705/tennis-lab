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
  candidate_bounds_cells: 18
  shared_cells: 1686
artifacts:
  run_dir: knowledge/runs/run-i2938-auto-score-ledger
  report: knowledge/runs/run-i2938-auto-score-ledger/README.md
  metrics: knowledge/runs/run-i2938-auto-score-ledger/score-candidates.json
  single_chain_metrics: knowledge/runs/run-i2938-auto-score-ledger/metrics.json
repro:
  commit: 7535f4fd10677c020787ab534b13564b84f6fc97
  branch: codex/parent-2748-issue-2938-primary
  command: 'OWNER="$owner" LINKS="$links" SINGLE_SCORE_REPORT="$single_report" OUT="$out" bash "$RUN_DIR/repro-candidates.sh"'
parents:
  - run-i2935-v5-analytics-modes
relations: []
papers: []
tags: [meiji_4cam, analytics, score]
---

## 考察 / Findings

最初の未確定勝者で止まる方式では前後カウントとも1/69が一致した。候補を持ち越し、S3 で一意なサーブチームと照合すると、全69点で真のカウントを候補に保持した。得点後が1通りだった26点と、得点後のゲーム数が1通りだった55点はすべて一致し、18セルに根拠付き上下限を出せた。絞り込みにエンドの観測も使う比較では、test 観測を伏せた train/val で包含率と候補数に差がなかった。 [入力、split 別結果と比較](../../runs/run-i2938-auto-score-ledger/README.md)

候補集合は未確定の勝者を含む映像からスコア範囲を得られる。今回の実測は oracle 分割された1試合で、識別やイベント推定の採用構成に関する判断を維持する。誤った観測による候補消失の頻度は未計測。
