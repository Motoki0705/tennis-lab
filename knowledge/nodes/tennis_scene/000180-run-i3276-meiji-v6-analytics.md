---
id: run-i3276-meiji-v6-analytics
type: run
task: tennis_scene
sequence: 180
recorded_at: '2026-12-03'
title: 明治 multiview-v6 の3モード統計・配布用 GT DB と V5 比較
issue: 3276
provider: codex
date: '2026-12-03'
status: done
summary_impact: none
config:
  dataset: meiji_4cam/video_000
  scene_release: multiview-v6
  manifest_sha256: 24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
  modes: [gt, hybrid, auto]
  split_counts: {train: 47, val: 11, test: 11}
  postgres: '17.12'
metrics:
  common_statistic_cells: 1318
  placed_rows_without_gt_id: 1970
  v6_reference_hash_repeats: 2
  restored_demo_statistic_rows: 4938
  c8_max_with_geometry: {exact: 292, reference: 567, bounds: 383, unavailable: 404}
artifacts:
  run_dir: knowledge/runs/run-i3276-meiji-v6-analytics
  report: knowledge/runs/run-i3276-meiji-v6-analytics/README.md
  reference_hashes: knowledge/runs/run-i3276-meiji-v6-analytics/v6-reference-sha256.txt
  comparison: knowledge/runs/run-i3276-meiji-v6-analytics/v5-v6-by-metric.csv
  demo_receipt: knowledge/runs/run-i3276-meiji-v6-analytics/demo-publication.json
repro:
  commit: 51467682f4edd61ab80d9d207a96a1d33f86b660
  command: 'bash "$RUN_DIR/repro.sh" v6'
parents:
- run-i2939-meiji-analytics-comparison
- run-i3002-meiji-gt-demo-db
relations: []
papers: []
tags:
- meiji_4cam
- analytics
- postgres
---

## 考察 / Findings

全69クリップを C5 の31指標と入力方針で抽出し直した。V6 では GT と Hybrid の算出可能セルが3モード共通集合で440→442に増えた。Auto の独立分母が得られるセルは56のまま、第2サーブ時得点率2セルに上下限が加わった。GT の未解決 ID は理由付きで保持し、選手・ペア別の集計から除いた。

V6 の無介入参照は独立した空 DB から2回生成し、3ファイルの SHA-256 が一致した。C8 のデモ用 SQL は4,938行の統計を全列復元でき、既存の非公開データセットのデモ版 `v4/` に配置した。統計の運用上の許容値は未決定。標準 pipeline の構成と品質評価の判断は既存根拠に従う。 [実行条件・差表・代表事例](../../runs/run-i3276-meiji-v6-analytics/README.md)
