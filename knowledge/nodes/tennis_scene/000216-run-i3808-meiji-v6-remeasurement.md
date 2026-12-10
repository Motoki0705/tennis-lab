---
id: run-i3808-meiji-v6-remeasurement
type: run
task: tennis_scene
sequence: 216
recorded_at: '2026-12-08'
title: main の点判定による明治 V6 の全段再計測
issue: 3808
provider: codex
status: done
summary_impact: none
config:
  dataset: meiji_4cam/video_000
  manifest_sha256: 24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
  configurations: [reviewed_sequence, annotated_sequence, auto]
  scored_splits: [train, val]
  point_landing_rule: timing_window_and_flight_bounds
metrics:
  local_winner:
    reviewed_sequence: {before: 29, after: 43, wrong_after: 0}
    annotated_sequence: {before: 29, after: 43, wrong_after: 0}
    auto: {before: 30, after: 31, wrong_after: 0}
  series_winner:
    reviewed_sequence: {before: 39, after: 50}
    annotated_sequence: {before: 39, after: 50}
    auto: {before: 36, after: 36}
  confirmed_reference_mismatches:
    reviewed_sequence: {before: 2, after: 3}
    annotated_sequence: {before: 2, after: 3}
    auto: {before: 6, after: 6}
  fixed_line_reference: {population: 173, confirmed_before: 162, confirmed_after: 161, wrong_after: 0}
artifacts:
  run_dir: knowledge/runs/run-i3808-meiji-v6-remeasurement
  report: knowledge/runs/run-i3808-meiji-v6-remeasurement/README.md
  receipts: knowledge/runs/run-i3808-meiji-v6-remeasurement/measured/receipts.json
  fitted_landing_receipts: knowledge/runs/run-i3808-meiji-v6-remeasurement/measured/fitted-point-landings/receipts.json
repro:
  commit: 248b8de0c2ee88146e278577cd62e27fc0b24c86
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

train・val の再計測で、クリップ内勝者の確定はレビュー済みと注釈のみの構成で29点から43点、Auto で30点から31点になった。照合した勝者の誤りは0件。親の参照と点ごとの結果が一致した。注釈付き2構成ではサーブ着弾の参照不一致が1件ずつ増えた。親の test 照合に先立つ開発データの計測で、標準のチェックポイントは更新していない。 [再計測の条件と結果](../../runs/run-i3808-meiji-v6-remeasurement/README.md)
