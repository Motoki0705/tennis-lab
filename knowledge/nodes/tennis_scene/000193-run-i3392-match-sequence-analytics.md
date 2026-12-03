---
id: run-i3392-match-sequence-analytics
type: run
task: tennis_scene
sequence: 193
recorded_at: '2026-12-03'
title: 明治 V6 の全試合 DP の DB 統合と統計監査
issue: 3392
provider: codex
date: '2026-12-03'
status: done
summary_impact: none
config:
  dataset: meiji_4cam/multiview-v6
  mode: annotated_sequence
  identity: match_default
  boundaries: observed
  opening: unknown
  estimator: connected_dp
  rules: jsta-2021.v1
  postgres: '17.12'
  schema: '0009'
metrics:
  clips: 69
  projection_rows: 71
  common_points: 69
  common_serve_attempts: 93
  candidate_options: 522
  supported_transitions: 364
  db_audit_mismatches: 0
  test_scoring_runs: 1
  c18_stable_report_matches: true
  c14_report_matches_after_upgrade: true
  c5: {definitions: 31, cells: 1358}
  c8: {definitions: 32, cells: 1646}
  wall_seconds: {build: 371.12, regenerate_statistics: 9.61, audit: 62.23, legacy: 68.84}
  database_bytes: 24737459
artifacts:
  run_dir: knowledge/runs/run-i3392-match-sequence-analytics
  report: knowledge/runs/run-i3392-match-sequence-analytics/README.md
  audit: knowledge/runs/run-i3392-match-sequence-analytics/db-audit.json
  comparison: knowledge/runs/run-i3392-match-sequence-analytics/comparison/summary.json
  evidence: knowledge/runs/run-i3392-match-sequence-analytics/representative-evidence.json
  receipts: knowledge/runs/run-i3392-match-sequence-analytics/receipts.json
repro:
  commit: 16e5cedb688dd844f7dae5f1f1e9e3eacd3f36f3
  command: bash knowledge/runs/run-i3392-match-sequence-analytics/repro.sh build
parents:
- run-i3353-match-sequence
- run-i3276-meiji-v6-analytics
relations: []
papers: []
tags:
- meiji_4cam
- multiview_v6
- analytics
- score
---

## 考察 / Findings

固定 C18 の全69クリップから復元した確定値・候補と PostgreSQL の照合で差分0件。対応が保留の2行も専用表に残り、勝率の分母から除外した根拠まで照会できた。C14 の旧スコープからは `0009` 適用後も固定 SHA-256 の比較結果を得た。C18 の例外採用を DB と統計で再現する統合作業であり、標準推定方式の採否を再評価する材料は追加していない。 [差の表、照合結果、再現手順](../../runs/run-i3392-match-sequence-analytics/README.md)
