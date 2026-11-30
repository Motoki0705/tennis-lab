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
  score_estimator_version: analytics.auto_score.v3
  score_observation_policy: service
  max_states_per_point: 1024
  device: cpu
metrics:
  single_chain_before: {exact: 1, reference: 69}
  single_chain_after: {exact: 1, reference: 69}
  single_chain_stops: 1
  single_chain_held_after_stop: 67
  candidates_before: {exact_singleton: 2, truth_in_candidates: 4, reference: 69}
  candidates_after: {exact_singleton: 1, truth_in_candidates: 4, reference: 69}
  candidate_games_before: {singleton: 4, correct_singletons: 4, reference: 69}
  candidate_games_after: {singleton: 4, correct_singletons: 4, reference: 69}
  candidate_stops: 1
  score_chain_interrupted: 64
  stop_clip: video_000/clip_004
  stop_reason: contact_side_unknown
  score_rate_cells: {exact: 0, reference: 0, bounds: 0, unavailable: 24}
  c3_reviewed_statistics: {exact: 0, reference: 56, bounds: 54, unavailable: 1576}
  c4_statistics: {exact: 0, reference: 56, bounds: 54, unavailable: 1576}
  shared_cells: 1686
artifacts:
  run_dir: knowledge/runs/run-i2938-auto-score-ledger
  report: knowledge/runs/run-i2938-auto-score-ledger/README.md
  metrics: knowledge/runs/run-i2938-auto-score-ledger/score-candidates.json
  single_chain_metrics: knowledge/runs/run-i2938-auto-score-ledger/metrics.json
repro:
  commit: c0f4cc0b65e33a75515b741785ca601ff64d80a3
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

ポイントの成立やサーブを確立できない区間で停止する規則を追加した。最初の停止は test の `clip_004` の `contact_side_unknown` で、後続64点を中断した。確認済みスコアは停止前の4点すべてで候補に残った。1通りで一致したスコアは前2点・後1点、ゲーム数は前後各4点だった。test の観測を伏せた train/val の比較では、サーブチームのみとエンド併用が得点後包含7/58、単一一致5/58で同点だった。 [入力、split 別結果と比較](../../runs/run-i2938-auto-score-ledger/README.md)

試験版で上下限が付いた18セルを含め、ゲーム・スコア系24セルはすべて算出不可だった。停止前に指標を成立させる機会が観測できなかったため。今回の実測は oracle 分割された1試合であり、識別やイベント推定の採用構成に関する判断を維持する。
