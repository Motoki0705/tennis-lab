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
  boundaries: [oracle_clip, observed]
  score_policy: P0
  score_estimator_version: analytics.auto_score.v4
  score_observation_policy: service
  max_states_per_point: 1024
  device: cpu
metrics:
  single_chain_before: {exact: 1, reference: 69}
  single_chain_after: {exact: 1, reference: 69}
  single_chain_stops: 1
  single_chain_held_after_stop: 67
  oracle:
    candidates_before: {exact_singleton: 27, truth_in_candidates: 69, reference: 69}
    candidates_after: {exact_singleton: 26, truth_in_candidates: 69, reference: 69}
    candidate_games_before: {singleton: 56, correct_singletons: 56, reference: 69}
    candidate_games_after: {singleton: 55, correct_singletons: 55, reference: 69}
    candidate_stops: 0
    score_chain_interrupted: 0
    score_rate_cells: {exact: 0, reference: 0, bounds: 18, unavailable: 6}
    c4_statistics: {exact: 0, reference: 56, bounds: 72, unavailable: 1558}
  observed:
    candidates_before: {exact_singleton: 2, truth_in_candidates: 4, reference: 69}
    candidates_after: {exact_singleton: 1, truth_in_candidates: 4, reference: 69}
    candidate_games_before: {singleton: 4, correct_singletons: 4, reference: 69}
    candidate_games_after: {singleton: 4, correct_singletons: 4, reference: 69}
    candidate_stops: 1
    score_chain_interrupted: 64
    stop_clip: video_000/clip_004
    stop_reason: contact_side_unknown
    score_rate_cells: {exact: 0, reference: 0, bounds: 0, unavailable: 24}
    c4_statistics: {exact: 0, reference: 56, bounds: 54, unavailable: 1576}
  c3_reviewed_statistics_per_boundary: {exact: 0, reference: 56, bounds: 54, unavailable: 1576}
  shared_cells: 1686
artifacts:
  run_dir: knowledge/runs/run-i2938-auto-score-ledger
  report: knowledge/runs/run-i2938-auto-score-ledger/README.md
  metrics: knowledge/runs/run-i2938-auto-score-ledger/score-candidates.json
  observed_metrics: knowledge/runs/run-i2938-auto-score-ledger/score-candidates-observed.json
  single_chain_metrics: knowledge/runs/run-i2938-auto-score-ledger/metrics.json
repro:
  commit: 8952f4e5b270d7bede82a4b59b8ff4823ea6d8f9
  branch: codex/parent-2748-issue-2938-primary
  command: 'OWNER="$owner" LINKS="$links" BOUNDARIES="$boundaries" C3_AUTO_REPORT="$c3_report" OUT="$out" bash "$RUN_DIR/repro-candidates.sh"'
parents:
  - run-i2935-v5-analytics-modes
  - run-i2937-auto-point-rule-stream
relations: []
papers: []
tags: [meiji_4cam, analytics, score]
---

## 考察 / Findings

oracle 境界は1クリップ1点を入力として、保留点を両方の勝者に分岐させた。69点すべてが確認済みスコアを候補に含み、得点後のスコアが1通りで一致したのは26点、ゲーム数は55点。停止は0回だった。observed 境界では test の `clip_004` で `contact_side_unknown` により停止し、後続64点を中断した。確認済みスコアは停止前の4点すべてで候補に残った。 [入力、split 別結果と比較](../../runs/run-i2938-auto-score-ledger/README.md)

ゲーム・スコア系24セルのうち oracle は18セルで上下限、6セルで算出不可。observed は停止前にゲーム終了や対象機会がなく、24セルが算出不可だった。今回の実測は切り出し済みの1試合であり、識別やイベント推定の採用構成に関する判断を維持する。
