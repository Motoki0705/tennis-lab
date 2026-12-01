---
id: run-i3002-meiji-gt-demo-db
type: run
task: tennis_scene
sequence: 150
recorded_at: '2026-11-30'
title: Meiji v5 のデモ用 GT 統計 PostgreSQL ダンプの生成と復元
issue: 3002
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
  mode: gt
  min_confidence: [high, low]
  maximum_reference_below_high: true
  outcome_gt_sha256: 6e95776e4fb5aefbc3faa105898d2a65d32497842e59e87beb099c15d8abca02
  postgres: '17.12'
  alembic: '0008'
  device: cpu
  dump_path: outputs/c8-gt-max-demo-db/v1/meiji_4cam_video_000_gt.sql
  dump_sha256: a3369fc774e3aeb62fb21d3cb852b4712d515deb855e8f0228f67ec95bedf97d
  v2:
    geometry_line_call_reference: true
    implementation_head: 256f03598d50f820917fb6268cbbb038792851b8
    dump_path: outputs/c8-gt-max-demo-db/v2/meiji_4cam_video_000_gt.sql
    dump_sha256: ed2f05e939b0e44a25f9984f3c9f250185a2086f111b3e98f9f7512bbbe57047
  v3:
    geometry_line_call_reference: true
    implementation_head: 415cde01d89c306202d0f640df4d3499626ca02c
    dump_path: outputs/c8-gt-max-demo-db/v3/meiji_4cam_video_000_gt.sql
    dump_sha256: 42ec05737a4908e57df8f7dfcb31f9f7c4e7988ba641b0ff47b724aea95a1fac
metrics:
  high: {exact: 428, reference: 284, bounds: 505, unavailable: 429}
  maximum: {exact: 321, reference: 395, bounds: 507, unavailable: 423}
  terminal_cause_points: {high: 58, maximum: 62, total: 69}
  rally_contact_points: {high: 32, maximum: 34, total: 69}
  geometry_reference_cells_per_generation: 284
  dump_bytes: 15940593
  restored_and_compared_cells: 3292
  maximum_v2: {exact: 321, reference: 553, bounds: 349, unavailable: 423}
  v2_bounds_to_reference: 158
  v2_geometry_vs_gt: {agreement: 86, disagreement: 1}
  v2_dump_bytes: 20821991
  v2_restored_and_compared_cells: 4938
  maximum_v3: {exact: 321, reference: 535, bounds: 383, unavailable: 407}
  v3_cells_affected_by_missing_landings: 98
  v3_reference_to_bounds: 18
  v3_unavailable_to_bounds: 16
  v3_geometry_vs_gt: {agreement: 86, disagreement: 1, label_conflict: 0}
  v3_dump_bytes: 20863083
  v3_restored_and_compared_cells: 4938
artifacts:
  run_dir: knowledge/runs/run-i3002-meiji-gt-demo-db
  report: knowledge/runs/run-i3002-meiji-gt-demo-db/README.md
  metrics: knowledge/runs/run-i3002-meiji-gt-demo-db/metrics.json
  metrics_v2: knowledge/runs/run-i3002-meiji-gt-demo-db/metrics-v2.json
  metrics_v3: knowledge/runs/run-i3002-meiji-gt-demo-db/metrics-v3.json
repro:
  commit: 0235d47cabbe043bdea9f9d4b024af6cb7b143aa
  branch: codex/parent-2748-issue-3002-primary
  command: 'bash "$RUN_DIR/repro.sh"'
parents:
  - run-i2935-v5-analytics-modes
  - run-i2934-meiji-v5-outcome-gt-line-calls
relations: []
papers: []
tags: [meiji_4cam, analytics, postgres]
---

## 考察 / Findings

確認済みスコアと v5 の注釈を使って GT の2世代を同じ試合に保存し、PostgreSQL 17 の空の DB へ復元した。3,292セルの統計 CSV がバイト一致した。中・低確信を許可すると6セルが空欄から参考推定または上下限になり、107セルは確定から参考推定に移った。S4 の参考値は284セルで読み出せた。

強制・非強制を分類する注釈、点の終端と打球の連続性、ダブルスでのレシーブ担当などが残る。デモ向けの可用性を比較したため、標準 pipeline の構成・精度に関する summary の判断を据え置く。 [指標別比較、空欄の理由、再現手順](../../runs/run-i3002-meiji-gt-demo-db/README.md)

v2 は明示した S4 の採用方針で158セルを上下限から参考推定へ移した。GT と S4 の比較では86件が一致し、低確信ラベルの1件でイン／アウトが異なった。採用した S4 行の出典を保存し、空の DB から読み戻した。 [v2 の3世代比較と実行結果](../../runs/run-i3002-meiji-gt-demo-db/README.md#v2-の率に-s4-の判定を使う)

v3 は結果依存の着地欠測を幾何ありの98セルの上下限に反映した。参考推定18セルと算出不可16セルが上下限へ移った。high と幾何なしの生成 JSON は v2 とバイト一致した。S4 と Outcome GT の比較は一致86、不一致1、ラベルの食い違い0。空の PostgreSQL 17 に復元して統計 CSV の全4,938行・全列のバイト一致を確認した。 [v3 の指標別件数と実行証拠](../../runs/run-i3002-meiji-gt-demo-db/README.md#v3-の結果依存の欠測と出典)
