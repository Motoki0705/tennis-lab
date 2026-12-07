---
id: run-i3808-meiji-v6-remeasurement
type: run
task: tennis_scene
sequence: 216
recorded_at: '2026-12-08'
title: 着弾を共有する明治 V6 の全段再計測
issue: 3808
provider: codex
status: done
summary_impact: none
config:
  dataset: meiji_4cam/video_000
  manifest_sha256: 24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
  configurations: [reviewed_sequence, annotated_sequence, auto]
  scored_splits: [train, val]
metrics:
  local_winners_train_val:
    reviewed_sequence: {before: 29, after: 39}
    annotated_sequence: {before: 29, after: 39}
    auto: {before: 30, after: 30}
  series_winners_train_val:
    reviewed_sequence: {before: 39, after: 49}
    annotated_sequence: {before: 39, after: 49}
    auto: {before: 36, after: 35}
  confirmed_mismatches_train_val:
    reviewed_sequence: {before: 2, after: 3}
    annotated_sequence: {before: 2, after: 3}
    auto: {before: 6, after: 6}
  qa_train_val:
    reviewed_sequence: {before: 1892, after: 1893}
    annotated_sequence: {before: 1895, after: 1893}
    auto: {before: 1043, after: 1027}
  fixed_line_reference: {population: 173, confirmed_before: 162, confirmed_after: 161, wrong_after: 0}
artifacts:
  run_dir: knowledge/runs/run-i3808-meiji-v6-remeasurement
  report: knowledge/runs/run-i3808-meiji-v6-remeasurement/README.md
  receipts: knowledge/runs/run-i3808-meiji-v6-remeasurement/measured/receipts.json
repro:
  commit: 5521b96c8a2a838f25a2d9a83a57890be0fb61db
  command: 'bash "$RUN_DIR/repro.sh"'
parents:
- run-i3718-meiji-v6-fact-hold-audit
- run-i3737-meiji-v6-fact-hold-policy
- run-i3754-meiji-v6-ledger-qa
- run-i3752-meiji-v6-statistics-readings
- run-i3773-meiji-v6-fact-hold-origins
relations: []
papers: []
tags: []
---

## 考察 / Findings

注釈付き2構成でクリップ内の勝者と試合系列の勝者がそれぞれ10点増えた。Auto のクリップ内確定は同じ30点で、val の2点が保留へ移った。着弾監査で同じ1事実が注釈付き2構成に新出し、教師 QA にも1問ずつ入った。採用判断は親の一度限りの test 照合と `clip_026` の映像確認に委ねる。 [再計測の条件と結果](../../runs/run-i3808-meiji-v6-remeasurement/README.md)
