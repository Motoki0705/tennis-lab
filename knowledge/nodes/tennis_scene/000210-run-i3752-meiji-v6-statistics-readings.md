---
id: run-i3752-meiji-v6-statistics-readings
type: run
task: tennis_scene
sequence: 210
recorded_at: '2026-12-07'
title: 明治 V6 の台帳読み出しによる統計比較
issue: 3752
provider: codex
date: '2026-12-07'
status: done
summary_impact: updated
config:
  dataset: meiji_4cam/video_000
  manifest_sha256: 24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
  modes: [reviewed_sequence, annotated_sequence, auto]
  scored_splits: [train, val]
  statistics_version: analytics_statistics.v19
  practical_version: ledger_practical.v2
metrics:
  strict_equal_cells: {reviewed_sequence: 3412, annotated_sequence: 3304, auto: 3344}
  practical_value_changed: {reviewed_sequence: 656, annotated_sequence: 413, auto: 9}
  practical_value_missing: {reviewed_sequence: 0, annotated_sequence: 8, auto: 18}
  practical_value_gained: {reviewed_sequence: 31, annotated_sequence: 650, auto: 1039}
  point_rates_with_intervals: {reviewed_sequence: 294, annotated_sequence: 296, auto: 304}
artifacts:
  run_dir: knowledge/runs/run-i3752-meiji-v6-statistics-readings
  report: knowledge/runs/run-i3752-meiji-v6-statistics-readings/README.md
  receipts: knowledge/runs/run-i3752-meiji-v6-statistics-readings/receipts.json
  comparison: knowledge/runs/run-i3752-meiji-v6-statistics-readings/summary.json
repro:
  commit: 8b525692c65b1ea6876b38386db9062ef0e0cfa3
  command: 'bash "$RUN_DIR/repro.sh"'
parents:
- run-i3718-meiji-v6-fact-hold-audit
- run-i3737-meiji-v6-fact-hold-policy
relations: []
papers: []
tags:
- meiji_4cam
- analytics
- fact-ledger
---

## 考察 / Findings

明治 V6 の3構成で、台帳から生成した厳格統計の全10,060セルが保存済みの基準とバイト一致した。採否を変える再集計で、実用値が消えた26セルのうちAuto の18セルでは `reject` 群を採用すると値が復帰した。採否の操作で旧値に近づく群を確認できなかった136セルは、実際の分子・分母の差とサンプルごとの旧・新の採否理由を記録した。残る消失8セルは annotated_sequence のゲーム・得点機会の分母が消失した。採用した実用分子・分母に加え、主要な率894セルに区間と未確定の点数を保存した。先行研究の統計方針の課題に対し、台帳から一貫して値と区間を書き出せることを確認した。標準パイプラインの全試合 DP の採用根拠は先行研究にある。 [比較方法・差分・再現手順](../../runs/run-i3752-meiji-v6-statistics-readings/README.md)
