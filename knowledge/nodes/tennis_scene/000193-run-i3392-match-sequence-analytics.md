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
  common_event_references_checked: 138
  transition_rejections_checked: 364
  db_audit_mismatches: 0
  test_scoring_runs: 1
  c18_stable_report_matches: true
  c14_report_matches_after_upgrade: true
  c5: {definitions: 31, cells: 1358}
  c8: {definitions: 32, cells: 1646}
  wall_seconds: {build: 398.23, statistics_within_build: 15.88, audit: 64.08, legacy: 69.45}
  database_bytes: 22017715
artifacts:
  run_dir: knowledge/runs/run-i3392-match-sequence-analytics
  report: knowledge/runs/run-i3392-match-sequence-analytics/README.md
  audit: knowledge/runs/run-i3392-match-sequence-analytics/db-audit.json
  comparison: knowledge/runs/run-i3392-match-sequence-analytics/comparison/summary.json
  evidence: knowledge/runs/run-i3392-match-sequence-analytics/representative-evidence.json
  population_audit: knowledge/runs/run-i3392-match-sequence-analytics/population-audit.json
  receipts: knowledge/runs/run-i3392-match-sequence-analytics/receipts.json
repro:
  commit: 9537a2bd305de33c376a87856226ca3510cadcfc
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

固定 C18 の全69クリップから復元した確定値・候補と PostgreSQL の照合で差分0件。共通点から終端参照を削る結合テストは欠落を検出した。対応が保留の2行は未返球得点などの未判定と根拠照会にも残った。C14 の旧スコープからは `0009` 適用後も固定 SHA-256 の比較結果を得た。明治 V6 の例外採用済み条件を DB と統計で再現した。 [差の表、照合結果、再現手順](../../runs/run-i3392-match-sequence-analytics/README.md)
