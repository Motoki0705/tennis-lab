---
id: run-i3737-meiji-v6-fact-hold-policy
type: run
task: tennis_scene
sequence: 205
recorded_at: '2026-12-07'
title: 明治 V6 事実台帳の保留採否
issue: 3737
provider: codex
date: '2026-12-07'
status: done
config:
  dataset: meiji_4cam/video_000
  modes:
  - reviewed_sequence
  - auto
  scored_splits:
  - train
  - val
  split_counts:
    train: 47
    val: 11
    test: 11
  thresholds:
    min_comparisons: 10
    reject_below_accuracy: 0.7
    relax_min_accuracy: 0.9
metrics:
  comparison_by_mode:
    reviewed_sequence:
      train:
        strict:
          adopted: 2780
          evaluated: 768
          wrong: 2
        teacher:
          adopted: 2780
          evaluated: 768
          wrong: 2
        practical:
          adopted: 2802
          evaluated: 784
          wrong: 4
      val:
        strict:
          adopted: 699
          evaluated: 245
          wrong: 0
        teacher:
          adopted: 699
          evaluated: 245
          wrong: 0
        practical:
          adopted: 713
          evaluated: 255
          wrong: 2
    auto:
      train:
        strict:
          adopted: 1845
          evaluated: 787
          wrong: 5
        teacher:
          adopted: 2368
          evaluated: 1141
          wrong: 9
        practical:
          adopted: 2371
          evaluated: 1143
          wrong: 10
      val:
        strict:
          adopted: 494
          evaluated: 246
          wrong: 1
        teacher:
          adopted: 647
          evaluated: 341
          wrong: 2
        practical:
          adopted: 647
          evaluated: 341
          wrong: 2
  new_predictions_train_val: 224
  identical_statistics_cells: 10060
artifacts:
  run_dir: knowledge/runs/run-i3737-meiji-v6-fact-hold-policy
  report: knowledge/runs/run-i3737-meiji-v6-fact-hold-policy/README.md
  receipts: knowledge/runs/run-i3737-meiji-v6-fact-hold-policy/receipts.json
  issue_records: knowledge/runs/run-i3737-meiji-v6-fact-hold-policy/issue-3694-records.csv
  reviewed_sequence_policy: knowledge/runs/run-i3737-meiji-v6-fact-hold-policy/reviewed_sequence-policy.json
  auto_policy: knowledge/runs/run-i3737-meiji-v6-fact-hold-policy/auto-policy.json
parents:
- run-i3718-meiji-v6-fact-hold-audit
relations: []
papers: []
tags:
- meiji_4cam
- analytics
- fact-ledger
summary_impact: none
repro:
  commit: 86cc41d50eb81e4f878df614036f61a74b5d2e06
  command: bash "$RUN_DIR/repro.sh"
---

## 考察 / Findings

train の保留予測を出典別に評価し、採否方針を固定した。レビュー済み構成で A/B の予測を212行追加し、train 164件・val 38件の参照は V4 サーブを共有する。同一出典のため、A/B 方針は保留になった。

両構成の確定記録は先行台帳と一致し、統計の全10,060セルはバイト一致した。test は件数のみとした。閾値は人間の確認待ちなので、標準 pipeline と統計・QA の採用判断を維持する。 [採否・比較・再現手順](../../runs/run-i3737-meiji-v6-fact-hold-policy/README.md)
