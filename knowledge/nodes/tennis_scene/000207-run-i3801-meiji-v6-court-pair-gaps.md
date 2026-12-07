---
id: run-i3801-meiji-v6-court-pair-gaps
type: run
task: tennis_scene
sequence: 207
recorded_at: '2026-12-08'
title: 明治 V6 ダブルスのペア割当で短い欠落を接続
issue: 3801
provider: codex
date: '2026-12-08'
status: done
config:
  dataset: meiji_4cam/video_000
  modes:
  - reviewed_sequence
  - auto
  identity_condition: match_default
  scored_splits:
  - train
  - val
  max_gap_seconds: 0.25
  player_speed_m_per_s: 12.0
  assignment_version: s3_court_pairs.v2
metrics:
  bridged_gaps:
    train: 34
    val: 8
    test: 6
  bridged_frames: 220
  held_rows:
    before: 165
    after: 93
  held_frames:
    before: 788
    after: 568
  prior_gt_assignments_retained:
    train: 164
    val: 38
  bridged_side_frames:
    train:
      assigned: 302
      with_gt_ids: 296
      correct: 296
    val:
      assigned: 62
      with_gt_ids: 62
      correct: 62
artifacts:
  run_dir: knowledge/runs/run-i3801-meiji-v6-court-pair-gaps
  report: knowledge/runs/run-i3801-meiji-v6-court-pair-gaps/README.md
  comparison: knowledge/runs/run-i3801-meiji-v6-court-pair-gaps/comparison.json
  assignment_counts: knowledge/runs/run-i3801-meiji-v6-court-pair-gaps/assignment-counts.csv
  facts: knowledge/runs/run-i3801-meiji-v6-court-pair-gaps/fact-diff.csv
  statistics_values: knowledge/runs/run-i3801-meiji-v6-court-pair-gaps/changed-cell-values.csv
  checksums: knowledge/runs/run-i3801-meiji-v6-court-pair-gaps/SHA256SUMS.txt
parents:
- run-i3718-meiji-v6-fact-hold-audit
- run-i3737-meiji-v6-fact-hold-policy
- run-i3754-meiji-v6-ledger-qa
relations: []
papers: []
tags:
- meiji_4cam
- analytics
- fact-ledger
summary_impact: none
repro:
  commit: bc2f9a963cbc9d4105fd1b72c1d0849660a25f39
  command: bash "$RUN_DIR/repro.sh"
---

## 考察 / Findings

明治V6のreviewed_sequenceとAutoの両方で、保留165行から93行に減った。48箇所220フレームを接続し、既存割当202件と新たに参照を持つ358側フレームはGT IDと全件一致した。追加したA/Bと打者の帰属は台帳と統計に届いた。固定した1試合の計測で、標準のシーン再構成構成や学習モデルの採否は維持する。 [比較表と再現](../../runs/run-i3801-meiji-v6-court-pair-gaps/README.md)
