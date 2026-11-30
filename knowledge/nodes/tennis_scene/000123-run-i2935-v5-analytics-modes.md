---
id: run-i2935-v5-analytics-modes
type: run
task: tennis_scene
sequence: 123
recorded_at: '2026-11-30'
title: multiview-v5 で GT と Auto の統計経路を検証
issue: 2935
provider: codex
date: '2026-11-30'
status: done
summary_impact: none
config:
  dataset: meiji_4cam
  video: video_000
  manifest_sha256: 50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7
  split_counts: {train: 47, val: 11, test: 11}
  auto_oracle_clip_boundaries: true
  auto_first_server: A
  auto_team_a_court_side: 1
  auto_events: v3-rule
  outcome_gt_sha256: 6e95776e4fb5aefbc3faa105898d2a65d32497842e59e87beb099c15d8abca02
  outcome_gt_min_confidence: high
  auto_link_preset: match_default
  device: cpu
metrics:
  gt_exact_cells: 356
  gt_bounds_cells: 454
  gt_unavailable_cells: 548
  gt_adopted_annotations_in_coverage_gaps: {certain: 3, uncertain: 1}
  gt_player_attribution: {resolved: 321, candidate: 330}
  auto_reference_cells: 8
  auto_unavailable_cells: 1252
  auto_rule_coverage: {partial_clips: 69, covered_frames: 45814, total_frames: 46228}
  auto_player_attribution: {resolved: 361, candidate: 425}
  auto_accepted_links: 276
  gt_shot_attribution_by_team: {A: 141, B: 161, unresolved: 28}
  auto_shot_attribution_by_team: {A: 157, B: 181, unresolved: 87}
  shared_court_side_labels: {agreement: 84680, compared: 84680, clips: 69}
artifacts:
  run_dir: knowledge/runs/run-i2935-v5-analytics-modes
  report: knowledge/runs/run-i2935-v5-analytics-modes/README.md
  metrics: knowledge/runs/run-i2935-v5-analytics-modes/metrics.json
repro:
  commit: e39462cad1e1963f5b18a526d4e0061ab7167ac5
  branch: codex/parent-2748-issue-2935-primary
  command: 'bash "$RUN_DIR/repro.sh" "$DATA_ROOT" "$TRACKING_ROOT" "$OUTPUT_DIR" "$OWNER_TEAM_ID"'
parents:
  - run-i2775-player-identity-cache-regression
relations: []
papers: []
tags: [meiji_4cam, analytics, auto_link]
---

## 考察 / Findings

同じ固定69クリップをGTとAutoでDBへ構築し、同じ統計エンジンで集計した。Auto の連結は276行を受理し、425件の打球候補のうち361件で選手、338件でペアとA/Bを帰属できた。Auto の参考推定は8セルで、ポイントとサーブ試行は推定器接続待ちとして保留した。GT の上下限は454セルで、結果依存の除外を含めると指標が取り得る範囲を示す。

これは共通経路の動作確認で、イベント・帰属の精度や採用構成の判断には使わない。今後の採用判断には、C5で同じ固定入力による精度評価が必要になる。Auto は oracle 分割を利用した。A/B初期側、データ来歴、全セルの内訳は [実行記録](../../runs/run-i2935-v5-analytics-modes/README.md) に記した。
