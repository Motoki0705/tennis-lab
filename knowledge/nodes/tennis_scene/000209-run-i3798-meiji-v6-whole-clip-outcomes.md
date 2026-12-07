---
id: run-i3798-meiji-v6-whole-clip-outcomes
type: run
task: tennis_scene
sequence: 209
recorded_at: '2026-12-08'
title: 明治 V6 のクリップ全体を使う得点判定
issue: 3798
provider: codex
date: '2026-12-08'
status: done
config:
  dataset: meiji_4cam/video_000
  boundary_rule: bounded_single_point
  input_modes: [reviewed_sequence, annotated_sequence, auto]
  scored_splits: [train, val]
  test_count_only: 11
metrics:
  reviewed_sequence_and_annotated_sequence:
    local_winners_before: {train: 26, val: 3, test: 7}
    local_winners_after: {train: 37, val: 7, test: 8}
    new_independent_winners_correct: {train: 11, val: 4}
    previous_winners_changed: 0
  auto:
    local_winners_before: {train: 24, val: 6, test: 4}
    local_winners_after: {train: 25, val: 6, test: 5}
    new_independent_winners_correct: {train: 1, val: 0}
    previous_winners_changed: 0
  changed_strict_values_or_intervals:
    reviewed_sequence: 32
    annotated_sequence: 20
    auto: 5
artifacts:
  run_dir: knowledge/runs/run-i3798-meiji-v6-whole-clip-outcomes
  report: knowledge/runs/run-i3798-meiji-v6-whole-clip-outcomes/README.md
  comparison: knowledge/runs/run-i3798-meiji-v6-whole-clip-outcomes/acceptance.json
  receipts: knowledge/runs/run-i3798-meiji-v6-whole-clip-outcomes/receipts.json
  checksums: knowledge/runs/run-i3798-meiji-v6-whole-clip-outcomes/SHA256SUMS.txt
parents:
- run-i3718-meiji-v6-fact-hold-audit
- run-i3737-meiji-v6-fact-hold-policy
- run-i3754-meiji-v6-ledger-qa
relations: []
papers: []
tags:
- meiji_4cam
- analytics
- point-outcome
summary_impact: none
repro:
  commit: fcf2c0d4590659ee74b2a642206c72ff2a1abb13
  command: bash "$RUN_DIR/repro.sh"
---

## 考察 / Findings

既知の1点区間で再サーブとラリー終端を使うと、レビュー済みと注釈ありのクリップ内勝者は train・val 合計で29/58から44/58、Auto は30/58から31/58になった。追加の15点と1点はそれぞれ独立参照と一致し、既存確定の勝者は全点で一致した。保留に残ったライン際のサーブには、名目の着弾余白とイン・フォールト両方の帰結を記録した。

この比較は研究サマリーの `bounded_single_point` の採用を前提とする1試合の実装検証で、既定構成や採用判断の変更は含めない。 [点別の照合・台帳・厳格統計・QA](../../runs/run-i3798-meiji-v6-whole-clip-outcomes/README.md)
