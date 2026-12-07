---
id: run-i3718-meiji-v6-fact-hold-audit
type: run
task: tennis_scene
sequence: 204
recorded_at: '2026-12-07'
title: 明治 V6 事実台帳の保留監査
issue: 3718
provider: codex
date: '2026-12-07'
status: done
summary_impact: none
config:
  dataset: meiji_4cam/video_000
  manifest_sha256: 24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
  modes: [reviewed_sequence, auto]
  scored_splits: [train, val]
  split_counts: {train: 47, val: 11, test: 11}
metrics:
  reviewed_held_prediction_correct: {train: 42, val: 24}
  reviewed_held_prediction_compared: {train: 72, val: 33}
  reviewed_confirmed_wrong: {train: 2, val: 0}
  auto_held_prediction_correct: {train: 371, val: 100}
  auto_held_prediction_compared: {train: 441, val: 112}
  auto_confirmed_wrong: {train: 5, val: 1}
  reviewed_scene_records: 1174
  auto_scene_records: 2342
artifacts:
  run_dir: knowledge/runs/run-i3718-meiji-v6-fact-hold-audit
  report: knowledge/runs/run-i3718-meiji-v6-fact-hold-audit/README.md
  receipts: knowledge/runs/run-i3718-meiji-v6-fact-hold-audit/receipts.json
  reviewed_groups: knowledge/runs/run-i3718-meiji-v6-fact-hold-audit/reviewed_sequence-groups.csv
  auto_groups: knowledge/runs/run-i3718-meiji-v6-fact-hold-audit/auto-groups.csv
  review_diff: knowledge/runs/run-i3718-meiji-v6-fact-hold-audit/review-diff.csv
repro:
  commit: 4e6a44f47f61bf3091850b4957ad5866a8abe776
  command: 'bash "$RUN_DIR/repro.sh"'
parents:
- run-i3276-meiji-v6-analytics
- run-i3494-terminal-cause-gt-v2
relations: []
papers: []
tags:
- meiji_4cam
- analytics
- fact-ledger
---

## 考察 / Findings

台帳の保留予測を独立参照で照合した。レビュー済み構成の正解は train 42/72・val 24/33、Auto は train 371/441・val 100/112。Auto では参照と対応できた接触種の一致が多い一方、得点前後のスコア予測は train で6/32と3/31だった。レビュー済み構成の経路選択は、先行台帳で統計ランタイムが必要だった99記録に予測を補った。

正式レビュー後、両構成の参照区分と QA 除外条件を再集計した。参照を確認して値を確定できなかった記録が参照未確定に移り、比較可能数と正誤は前後で一致した。両構成の要確認場面を台帳IDで書き出した。test は件数のみとし、train の `clip_006` の争いがある参照は採点から保留した。標準 pipeline と既存統計の採用判断は維持する。保留基準の判断には場面の確認と、理由単位の比較可能数を使う。 [条件・集計・再現手順](../../runs/run-i3718-meiji-v6-fact-hold-audit/README.md)
