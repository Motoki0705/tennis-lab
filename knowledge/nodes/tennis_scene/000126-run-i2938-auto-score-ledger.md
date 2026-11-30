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
  device: cpu
metrics:
  before_counts: {exact: 1, decided: 1, reference: 69}
  after_counts: {exact: 1, decided: 1, reference: 69}
  after_games: {exact: 1, decided: 1, reference: 69}
  after_sets: {exact: 0, decided: 0, reference: 0}
  before_including_stop_candidate: {exact: 2, decided: 2, reference: 69}
  stops: 1
  held_after_stop: 67
  c3_to_c4_shared_cells: 1686
  c3_to_c4_changed_value_or_state: 0
artifacts:
  run_dir: knowledge/runs/run-i2938-auto-score-ledger
  report: knowledge/runs/run-i2938-auto-score-ledger/README.md
  metrics: knowledge/runs/run-i2938-auto-score-ledger/metrics.json
repro:
  commit: eda332d56fcd0e3b2084e4afb8bea7613283b014
  branch: codex/parent-2748-issue-2938-primary
  command: 'OWNER="$owner" LINKS="$links" C3_AUTO_REPORT="$c3_metrics" OUT="$out" bash "$RUN_DIR/repro.sh"'
parents:
  - run-i2935-v5-analytics-modes
relations: []
papers: []
tags: [meiji_4cam, analytics, score]
---

## 考察 / Findings

C3 の保存ポイントを試合設定の初期カウントから順に適用した。最初の1点は前後カウントとも確定値と一致し、2点目の `clip_001` は決着打を特定できずに停止した。停止後の67点はスコアを保留した。全体の前後完全一致率は各1/69で、ゲームとスコアの24セルは算出不可だった。評価は oracle のクリップ境界を使った。 [入力・split 別の一致率・セル照合](../../runs/run-i2938-auto-score-ledger/README.md)

スコア復元は勝者側の確定に依存する。今回の結果は既存の勝者判定カバレッジの課題を支持し、シーン再構成とイベント推定の採用構成に関する判断を維持する。
